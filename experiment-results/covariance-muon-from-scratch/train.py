"""
train_gpt_simple.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import argparse
import json
import math
import hashlib
import re
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NCCL_ALGO", "Ring")
os.environ.setdefault("NCCL_PROTO", "Simple")
import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024, skip=0):
    files = sorted(args.data.glob(filename_pattern))
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    for file in file_iter:
        header = torch.from_file(str(file), False, 256, dtype=torch.int32)
        batches = (int(header[2]) - 2) // batch_size
        if skip < batches:
            tokens, pos = _load_data_shard(file), skip * batch_size
            break
        skip -= batches
    else:
        raise RuntimeError("Out of data at requested loader position")
    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + dist.get_rank() * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device="cuda", dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device="cuda", dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


########################################
#             Architecture             #
########################################

collect = False
probe = False
probes = {}

@torch.no_grad()
def collect_covariance(weight, x):
    # Eight ranks, one equal-sized microbatch each: the floor uses the GLOBAL
    # mean output energy, and the reduced second moment includes every token.
    x = x.detach().flatten(0, -2).float()
    y2 = F.linear(x, weight.float()).square().sum(-1)
    mean_y2 = y2.mean()
    dist.all_reduce(mean_y2, op=dist.ReduceOp.AVG)
    floor = (mean_y2 * args.floor_relative).clamp_min(args.floor_absolute)
    den = y2.clamp_min(floor)
    z = x * den.rsqrt().unsqueeze(-1)
    sigma = z.T @ z / x.shape[0]
    stats = torch.stack([mean_y2, floor, (y2 < floor).float().mean(), y2.min(), y2.max()])
    # One rank owns the optimizer state for each matrix, as in the baseline.
    dist.reduce(sigma, dst=weight.owner, op=dist.ReduceOp.SUM)
    dist.all_reduce(stats[2], op=dist.ReduceOp.AVG)
    dist.all_reduce(stats[3], op=dist.ReduceOp.MIN)
    dist.all_reduce(stats[4], op=dist.ReduceOp.MAX)
    if dist.get_rank() == weight.owner:
        weight.current_cov = sigma / dist.get_world_size()
        weight.cov_stats = stats

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), weight=self.gains.type_as(x))

class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        y = F.linear(x, self.weight.type_as(x), self.bias.type_as(x))
        if collect and hasattr(self.weight, "owner"):
            collect_covariance(self.weight, x)
        if probe and hasattr(self.weight, "owner") and self.weight.owner == dist.get_rank():
            probes[self.weight.label] = (x.detach().float().flatten(0, -2),
                                         y.detach().float().flatten(0, -2))
        return y

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        # Covariance hooks have finished; this no-grad measurement needs no logits.
        if collect:
            return x
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


########################################
#              Optimizer               #
########################################

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

def inverse_root(cov, relative_damping):
    cov = (cov + cov.T) * 0.5
    values, vectors = torch.linalg.eigh(cov)
    damping = (relative_damping * cov.trace() / cov.shape[0]).clamp_min(1e-12)
    # Negative eigenvalues from roundoff are clipped; damping stays in the
    # original covariance units. There is NO trace normalization of the metric.
    root = (vectors * (values.clamp_min(0) + damping).rsqrt()) @ vectors.T
    return root, values, damping


@torch.compile
def covariance_update(grad, momentum, preconditioner, mu=0.95):
    momentum.lerp_(grad, 1 - mu)
    direction = grad.lerp(momentum, mu)
    whitened = direction @ preconditioner
    polar = zeropower_via_newtonschulz5(whitened).float()
    polar_norm = polar.norm()
    unit_polar = polar / polar_norm.clamp_min(1e-30)
    # Normalize BEFORE the outer inverse root. No rectangular shape multiplier.
    return unit_polar @ preconditioner, polar_norm, unit_polar.norm()


class CovarianceMuon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.0275):
        super().__init__(sorted(params, key=lambda p: p.size(), reverse=True),
                         dict(lr=lr, weight_decay=0.05, mu=0.95))

    @torch.no_grad()
    def step(self):
        rank, world = dist.get_rank(), dist.get_world_size()
        self.rows = []
        for group in self.param_groups:
            params = group['params']
            assert len(params) % world == 0
            for offset in range(0, len(params), world):
                p = params[offset + rank]
                state = self.state[p]
                before = p.clone() if self.refresh else None
                if self.refresh:
                    current = p.current_cov
                    if 'covariance' not in state:
                        state['covariance'] = current.clone()
                    else:
                        state['covariance'].lerp_(current, 1 - args.cov_ema)
                    preconditioner, eig, damping = inverse_root(state['covariance'], args.damping)
                    state['preconditioner'] = preconditioner
                    if not torch.isfinite(preconditioner).all():
                        raise FloatingPointError('Nonfinite inverse root: ' + p.label)
                raw_gradient_norm = p.grad.norm() / batch_size if self.refresh else None
                update, polar_norm, unit_polar_norm = covariance_update(p.grad, state['momentum'], state['preconditioner'], group['mu'])
                if not torch.isfinite(update).all():
                    raise FloatingPointError('Nonfinite update: ' + p.label)
                p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(update, alpha=-group['lr'])
                if self.refresh:
                    delta = p - before
                    relative_squared = ((delta @ current) * delta).sum().clamp_min(0)
                    optimizer_delta = -group['lr'] * update
                    optimizer_relative_squared = ((optimizer_delta @ current) * optimizer_delta).sum().clamp_min(0)
                    row = dict(name=p.label, shape=list(p.shape),
                        eigen_min=eig[0].item(), eigen_max=eig[-1].item(),
                        eigen_quantiles=torch.quantile(eig, eig.new_tensor([0., .01, .1, .5, .9, .99, 1.])).tolist(),
                        covariance_trace=state['covariance'].trace().item(), damping=damping.item(),
                        damped_condition=((eig[-1].clamp_min(0)+damping)/(eig[0].clamp_min(0)+damping)).item(),
                        clipped_negative_eigenvalues=int((eig < 0).sum()),
                        max_inverse_root=(eig[0].clamp_min(0)+damping).rsqrt().item(),
                        shape_multiplier=1.0, effective_eta=group['lr'],
                        polar_frobenius_norm=polar_norm.item(), unit_polar_frobenius_norm=unit_polar_norm.item(),
                        optimizer_relative_feature_to_eta=optimizer_relative_squared.sqrt().item()/group['lr'],
                        output_energy_mean=p.cov_stats[0].item(), output_floor=p.cov_stats[1].item(),
                        floored_fraction=p.cov_stats[2].item(), output_energy_min=p.cov_stats[3].item(),
                        output_energy_max=p.cov_stats[4].item(), raw_gradient_norm=raw_gradient_norm.item(),
                        weight_pre=before.norm().item(), weight_post=p.norm().item(),
                        optimizer_update_norm=optimizer_delta.norm().item(), actual_update_norm=delta.norm().item(),
                        relative_feature_rms=relative_squared.sqrt().item(),
                        optimizer_relative_feature_rms=optimizer_relative_squared.sqrt().item())
                    # Independent direct probe of actual finite parameter displacement.
                    px, py = old_probes[p.label]
                    fixed_y = F.linear(px, before)
                    fixed_dy = F.linear(px, delta)
                    row['fixed_probe_relative_rms'] = (fixed_dy.square().sum(-1) /
                        fixed_y.square().sum(-1).clamp_min(p.cov_stats[1])).mean().sqrt().item()
                    row['fixed_probe_absolute_rms'] = fixed_dy.square().sum(-1).mean().sqrt().item()
                    self.rows.append(row)
                    del p.current_cov
                dist.all_gather(params[offset:offset+world], p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--stop', type=int, default=3250)
    parser.add_argument('--peak-lr', type=float, default=.0275)
    parser.add_argument('--damping', type=float, default=.01)
    parser.add_argument('--cov-ema', type=float, default=.95)
    parser.add_argument('--refresh-every', type=int, default=25)
    parser.add_argument('--floor-relative', type=float, default=1e-6)
    parser.add_argument('--floor-absolute', type=float, default=1e-12)
    parser.add_argument('--max-seconds', type=float, default=float('inf'))
    parser.add_argument('--no-early-stop', action='store_true', default=True)
    parser.add_argument('--expected-start-loss', type=float)
    args = parser.parse_args()
    assert args.stop <= 3250 and args.refresh_every > 0 and 0 <= args.cov_ema < 1
    assert args.damping > 0 and args.floor_absolute > 0 and args.floor_relative >= 0
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group(backend='nccl', device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 8, 'Eight-rank checkpoint; preserve rank mapping and one microbatch per rank'
    batch_size, val_tokens, mbs = 524288, 10485760, 64
    baseline = {int(s):float(v) for s,v in re.findall(r'^step:(\d+)/3250 val_loss:(\S+)',
                                                    args.baseline.read_text(), re.M)}
    model = GPT(50304, 12, 768).cuda()
    if args.resume is None:
        # Exact seed-zero baseline initialization, including zero projections.
        for name, p in model.named_parameters():
            w = p.data
            if name.endswith('weight'):
                if 'proj' in name:
                    w.zero_()
                elif 'embed' in name:
                    w.normal_()
                else:
                    w.normal_(std=0.33**0.5 / w.size(-1)**0.5)
            elif name.endswith('bias'):
                w.zero_()
            elif name.endswith('gains'):
                w.normal_(mean=1, std=0)
            else:
                raise ValueError('Uninitialized parameter: '+name)
        if rank == 0:
            initial = {n: dict(shape=list(p.shape), dtype=str(p.dtype), norm=p.float().norm().item(),
                sha256=hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())
                for n,p in model.named_parameters()}
            (args.output/'initial-weights.json').write_text(json.dumps(initial,indent=2))
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=.7),
                       dict(params=[model.proj.weight], lr=.004),
                       dict(params=[p for p in model.parameters() if p.ndim < 2], lr=.015)],
                      betas=(.8,.95), eps=1e-10, weight_decay=.001, fused=True)
    optimizer2 = CovarianceMuon([p for p in model.blocks.parameters() if p.ndim == 2], args.peak_lr)
    names = {id(p):n for n,p in model.named_parameters()}
    for i,p in enumerate(optimizer2.param_groups[0]['params']):
        p.owner, p.label = i % world, names[id(p)]
    manifest = [(f.name, f.stat().st_size) for f in sorted(args.data.glob('fineweb_train_*.bin'))]
    source_hash = hashlib.sha256(code.encode()).hexdigest()
    config = dict(seed=0, peak_lr=args.peak_lr, batch=batch_size, world=world, files=manifest,
                  trainer_sha256=source_hash, damping=args.damping, cov_ema=args.cov_ema,
                  refresh_every=args.refresh_every, floor_relative=args.floor_relative,
                  floor_absolute=args.floor_absolute, switch=0, normalization='polar_frobenius_before_outer_inverse_root')
    old = None
    if args.resume is None:
        start = 0
        for opt in (optimizer1,optimizer2):
            for group in opt.param_groups:
                group['initial_lr'] = group['lr']
        for p in optimizer2.param_groups[0]['params']:
            if p.owner == rank:
                optimizer2.state[p]['momentum'] = torch.zeros_like(p)
    else:
        if not (args.resume/'READY').exists():
            raise ValueError('Incomplete checkpoint')
        saved = torch.load(args.resume/'common.pt',map_location='cpu',weights_only=True)
        old = saved['config']
        assert saved['mode'] == 'covariance_normalized_from_scratch'
        assert old == config, ('Resume configuration mismatch',old,config)
        start = saved['step']
        model.load_state_dict(saved['model'])
        optimizer1.load_state_dict(saved['adam'])
        del saved
        shard = torch.load(args.resume/f'rank{rank}.pt',map_location='cpu',weights_only=True)
        optimizer2.load_state_dict(shard['muon'])
        torch.set_rng_state(shard['cpu_rng'])
        torch.cuda.set_rng_state(shard['gpu_rng'],device)
        del shard
    assert 0 <= start < args.stop
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    # The first trained batch is obtained with the source loader's exact shard
    # boundary/skip convention, not a naive global-token offset.
    train_loader = distributed_data_generator('fineweb_train_*.bin', batch_size, skip=start)
    val_inputs,val_targets = next(distributed_data_generator('fineweb_val_*.bin', val_tokens))
    model.compile(dynamic=False)
    if rank == 0:
        (args.output/'source.py').write_text(code)
        (args.output/'config.json').write_text(json.dumps(dict(config=config, parent=str(args.resume),
            source_parent=old, runtime=dict(torch=torch.__version__, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), python=sys.version)), indent=2))
        print(json.dumps(dict(event='loaded',step=start,world=world,source_hash=source_hash)),flush=True)
    dist.barrier()
    wall_start = time.perf_counter()
    training_seconds = 0.
    steps_timing = []
    stop_reason = 'complete'
    val_loss = None
    for step in range(start, args.stop+1):
        budget_flag = torch.tensor(time.perf_counter()-wall_start > args.max_seconds, device=device, dtype=torch.int)
        dist.all_reduce(budget_flag, op=dist.ReduceOp.MAX)
        budget_stop = bool(budget_flag.item())
        if step in (start,args.stop) or step % (125 if step < 2925 else 25) == 0 or budget_stop:
            model.eval()
            loss_sum = torch.zeros((),device=device)
            with torch.no_grad():
                for i in range(len(val_inputs)//mbs):
                    loss_sum += model(val_inputs[i*mbs:(i+1)*mbs],val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(loss_sum)
            val_loss = (loss_sum/val_tokens).item()
            if not math.isfinite(val_loss):
                raise FloatingPointError('Nonfinite validation loss')
            if step == start and args.expected_start_loss is not None:
                assert abs(val_loss-args.expected_start_loss) < 1e-6, ('Resume validation mismatch',val_loss,args.expected_start_loss)
            if step == 0:
                assert abs(val_loss-10.825837135314941) < 1e-6, ('Initial loss mismatch',val_loss)
            gap = val_loss-baseline[step] if step in baseline else None
            if rank == 0:
                row = dict(event='validation',step=step,val_loss=val_loss,baseline=baseline.get(step),
                    gap=gap,training_seconds=training_seconds,wall_seconds=time.perf_counter()-wall_start)
                with (args.output/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
            if not args.no_early_stop and step >= 1250 and gap is not None and gap > .004:
                stop_reason = 'validation_gap_gt_0.004'
            model.train()
        if budget_stop:
            stop_reason = 'compute_budget_time_limit'
        ending = step == args.stop or stop_reason != 'complete'
        if ending or (step > start and step % 500 == 0):
            checkpoint = args.checkpoints/f'step-{step}'
            if rank == 0:
                # Keep measured results even if checkpoint I/O subsequently fails.
                (args.output/'result.json').write_text(json.dumps(dict(step=step,start=start,
                    val_loss=val_loss,baseline=baseline.get(step),gap=val_loss-baseline[step] if step in baseline else None,
                    stop_reason=stop_reason,training_seconds=training_seconds,wall_seconds=time.perf_counter()-wall_start,
                    checkpoint=str(checkpoint),checkpoint_complete=False,source_hash=source_hash),indent=2))
                checkpoint.mkdir(parents=True,exist_ok=False)
            dist.barrier()
            if rank == 0:
                torch.save(dict(model=model.state_dict(),adam=optimizer1.state_dict(),config=config,
                    step=step,mode='covariance_normalized_from_scratch'),checkpoint/'common.pt')
            torch.save(dict(muon=optimizer2.state_dict(),cpu_rng=torch.get_rng_state(),
                            gpu_rng=torch.cuda.get_rng_state(device)),checkpoint/f'rank{rank}.pt')
            dist.barrier()
            if rank == 0:
                (checkpoint/'READY').touch()
                (args.output/'result.json').write_text(json.dumps(dict(step=step,start=start,
                    val_loss=val_loss,baseline=baseline.get(step),gap=val_loss-baseline[step] if step in baseline else None,
                    stop_reason=stop_reason,training_seconds=training_seconds,wall_seconds=time.perf_counter()-wall_start,
                    checkpoint=str(checkpoint),checkpoint_complete=True,ok=True,source_hash=source_hash),indent=2))
            dist.barrier()
            if ending:
                break
        inputs,targets = next(train_loader)
        assert len(inputs) == mbs
        refresh = step % args.refresh_every == 0
        optimizer2.refresh = refresh
        if refresh:
            # Same 1024 positions on each owning rank before and after ALL
            # parameter updates. This measures changing upstream activations too.
            probe = True
            probes = {}
            with torch.no_grad(): model.forward(inputs[:1],targets[:1])
            old_probes = probes
            probes = {}
            probe = False
        dist.barrier()
        tick = time.perf_counter()
        collect = refresh
        # Collectives stay out of CUDA graphs. A no-grad eager refresh avoids
        # retaining the large eager cross-entropy graph, which exceeded 80 GB.
        # The full original batch still supplies both covariance and gradients.
        if refresh:
            with torch.no_grad():
                model.forward(inputs,targets)
        collect = False
        loss = model(inputs,targets)
        loss.backward()
        for name,p in model.named_parameters():
            assert p.grad is not None,name
            dist.all_reduce(p.grad,op=dist.ReduceOp.SUM)
        train_loss = loss.detach().clone()
        dist.all_reduce(train_loss)
        train_loss = (train_loss/batch_size).item()
        eta = min(1.,(1-step/3250)/.7)
        for opt in (optimizer1,optimizer2):
            for group in opt.param_groups:
                group['lr'] = group['initial_lr'] * eta
        optimizer1.step()
        optimizer2.step()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        core_seconds = time.perf_counter()-tick
        training_seconds += core_seconds
        if refresh:
            probe = True
            probes = {}
            with torch.no_grad(): model.forward(inputs[:1],targets[:1])
            probe = False
            for row in optimizer2.rows:
                _,previous = old_probes[row['name']]
                _,current = probes[row['name']]
                denom = previous.square().sum(-1).clamp_min(row['output_floor'])
                dy2 = (current-previous).square().sum(-1)
                row['network_probe_relative_rms'] = (dy2/denom).mean().sqrt().item()
                row['network_probe_absolute_rms'] = dy2.mean().sqrt().item()
                row['probe_tokens'] = len(previous)
                row['probe_rank'] = rank
            gathered = [None]*world if rank==0 else None
            dist.gather_object(optimizer2.rows,gathered,dst=0)
            if rank==0:
                with (args.output/'geometry.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=step+1,matrices=[r for part in gathered for r in part]),allow_nan=False)+'\n')
            old_probes = {}
            probes = {}
        torch.cuda.synchronize()
        total_seconds = time.perf_counter()-tick
        if rank==0:
            row = dict(event='train',step=step+1,train_loss=train_loss,lr=optimizer2.param_groups[0]['lr'],
                       refresh=refresh,core_seconds=core_seconds,total_seconds=total_seconds)
            with (args.output/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    dist.destroy_process_group()
