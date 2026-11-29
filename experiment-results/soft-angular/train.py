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

def inverse_metric(cov, relative_damping):
    cov = (cov + cov.T) * 0.5
    values, vectors = torch.linalg.eigh(cov)
    damping = (relative_damping * cov.trace() / cov.shape[0]).clamp_min(1e-12)
    inverse = (vectors * (values.clamp_min(0) + damping).reciprocal()) @ vectors.T
    return inverse, values, damping


def angle_statistics(y, dy):
    # atan2 is accurate for small rotations; the parallel component is signed.
    y2 = y.square().sum(-1)
    valid = y2 > 1e-20
    parallel = (dy * y).sum(-1) / y2.clamp_min(1e-20)
    tangent = dy - parallel.unsqueeze(-1) * y
    tangent_relative = tangent.norm(dim=-1) / y2.clamp_min(1e-20).sqrt()
    actual = torch.atan2(tangent_relative, 1 + parallel)
    return actual[valid], tangent_relative[valid]


class SoftAngular(torch.optim.Optimizer):
    def __init__(self, params, lr=0.0275):
        super().__init__(sorted(params, key=lambda p: p.size(), reverse=True),
                         dict(lr=lr, weight_decay=0.05, mu=0.95))

    @torch.no_grad()
    def step(self):
        rank, world = dist.get_rank(), dist.get_world_size()
        self.rows = []
        prepared = []
        group = self.param_groups[0]
        params = group['params']
        eta = group['lr'] / args.peak_lr
        first = 'lambda_base' not in group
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
                inverse, eig, damping = inverse_metric(state['covariance'], args.damping)
                state['inverse'] = inverse
                if not torch.isfinite(inverse).all():
                    raise FloatingPointError('Nonfinite inverse metric: ' + p.label)
            g = p.grad / batch_size
            # Preserve the parent's SUM-loss momentum representation exactly.
            state['momentum'].lerp_(p.grad, 1 - group['mu'])
            blend_sum = p.grad.lerp(state['momentum'], group['mu'])
            m = blend_sum / batch_size
            direction = m @ state['inverse']
            if not torch.isfinite(direction).all():
                raise FloatingPointError('Nonfinite soft direction: ' + p.label)
            item = dict(p=p, state=state, before=before, g=g, m=m, direction=direction, offset=offset)
            if self.refresh:
                item.update(current=current, eig=eig, damping=damping)
                px, _ = old_probes[p.label]
                y = F.linear(px, before)
                dy_unit = -F.linear(px, direction)
                item.update(y=y, dy_unit=dy_unit)
            if first:
                q = zeropower_via_newtonschulz5(blend_sum.clone())
                q *= max(1, p.shape[0] / p.shape[1]) ** .5
                # Match the baseline's actual finite feature angle, including decay.
                baseline_after = p.clone().mul_(1 - group['lr'] * group['weight_decay'])
                baseline_after.add_(q, alpha=-group['lr'])
                a, pred = angle_statistics(y, F.linear(px, baseline_after - p))
                item.update(target_squared=a.square().sum(), angle_count=a.numel())
            prepared.append(item)

        if first:
            target = torch.zeros(2, dtype=torch.float64, device=params[0].device)
            local_pred = torch.zeros((), dtype=torch.float64, device=params[0].device)
            for item in prepared:
                target += target.new_tensor([item['target_squared'].item(), item['angle_count']])
                _, predicted = angle_statistics(item['y'], item['dy_unit'])
                local_pred += predicted.double().square().sum()
            dist.all_reduce(target)
            dist.all_reduce(local_pred)
            if target[0] <= 0 or local_pred <= 0:
                raise RuntimeError('Initial angular calibration is undefined')
            target_rms = (target[0] / target[1]).sqrt().item()
            guess = (target[0] / local_pred).sqrt().item()
            # Only scalar arrays are needed for the repeated finite-angle solves.
            for item in prepared:
                y, dy = item['y'].double(), item['dy_unit'].double()
                y2 = y.square().sum(-1)
                a = (y * dy).sum(-1) / y2.clamp_min(1e-20)
                b = (dy - a[:, None] * y).norm(dim=-1) / y2.clamp_min(1e-20).sqrt()
                item['calibration_ab'] = (a[y2 > 1e-20], b[y2 > 1e-20])
            lo, hi = 0., guess * 2
            for attempt in range(20):
                value = torch.zeros((), dtype=torch.float64, device=params[0].device)
                for item in prepared:
                    a, b = item['calibration_ab']
                    value += torch.atan2(hi * b, 1 - group['lr'] * group['weight_decay'] + hi * a).square().sum()
                dist.all_reduce(value)
                if value >= target[0]:
                    break
                hi *= 2
            else:
                raise RuntimeError('Cannot bracket initial angular calibration')
            for _ in range(36):
                mid = (lo + hi) / 2
                value.zero_()
                for item in prepared:
                    a, b = item['calibration_ab']
                    value += torch.atan2(mid * b, 1 - group['lr'] * group['weight_decay'] + mid * a).square().sum()
                dist.all_reduce(value)
                if value < target[0]: lo = mid
                else: hi = mid
            group['lambda_base'] = ((lo + hi) / 2) / eta
            group['calibration_target_rms'] = target_rms
            if rank == 0:
                record = dict(event='calibration',step=self.update_step,lambda_base=group['lambda_base'],
                    target_rms_angle=target_rms,probe_tokens_per_matrix=1024,matrices=len(params),
                    method='one global lambda; finite fixed-input RMS angle; first continuation update only',
                    lr_multiplier=args.lr_multiplier)
                (args.output/'calibration.json').write_text(json.dumps(record,indent=2))
                print(json.dumps(record),flush=True)

        lam = group['lambda_base'] * eta * args.lr_multiplier
        for item in prepared:
            p, state, before = item['p'], item['state'], item['before']
            direction, g, m = item['direction'], item['g'], item['m']
            p.mul_(1 - group['lr'] * group['weight_decay'])
            p.add_(direction, alpha=-lam)
            if not torch.isfinite(p).all():
                raise FloatingPointError('Nonfinite weights: ' + p.label)
            if self.refresh:
                current,eig,damping = item['current'],item['eig'],item['damping']
                delta = p - before
                opt_delta = -lam * direction
                px,_ = old_probes[p.label]
                y = item['y']
                actual,predicted = angle_statistics(y,F.linear(px,delta))
                opt_actual,opt_pred = angle_statistics(y,F.linear(px,opt_delta))
                reference2 = ((delta @ current) * delta).sum().clamp_min(0)
                dual2 = (m * direction).sum().clamp_min(0)
                raw_dual2 = (g * (g @ state['inverse'])).sum().clamp_min(0)
                radial = (delta * before).sum() / before.norm()
                row = dict(name=p.label,shape=list(p.shape),lambda_t=lam,lambda_base=group['lambda_base'],
                    lr=group['lr'],raw_gradient_norm=g.norm().item(),momentum_norm=(state['momentum']/batch_size).norm().item(),
                    nesterov_norm=m.norm().item(),gradient_momentum_cosine=F.cosine_similarity(g.flatten(),m.flatten(),dim=0).item(),
                    angular_dual_norm_input_damped=dual2.sqrt().item(),raw_angular_dual_norm_input_damped=raw_dual2.sqrt().item(),
                    damped_metric_predicted_norm=lam*dual2.sqrt().item(),
                    actual_rms_feature_angle=actual.square().mean().sqrt().item(),max_feature_angle=actual.max().item(),
                    predicted_local_rms_feature_angle=predicted.square().mean().sqrt().item(),
                    optimizer_actual_rms_feature_angle=opt_actual.square().mean().sqrt().item(),
                    optimizer_predicted_local_rms_feature_angle=opt_pred.square().mean().sqrt().item(),
                    relative_feature_rms_full_batch=reference2.sqrt().item(),
                    weight_pre=before.norm().item(),weight_post=p.norm().item(),update_frobenius=delta.norm().item(),
                    optimizer_update_frobenius=opt_delta.norm().item(),radial_update_signed=radial.item(),
                    radial_update_fraction=(radial.abs()/delta.norm().clamp_min(1e-30)).item(),
                    weight_spectral=torch.linalg.svdvals(before,driver='gesvd')[0].item(),
                    update_spectral=torch.linalg.svdvals(delta,driver='gesvd')[0].item(),
                    spectral_method='exact CUDA gesvd',eigen_min=eig[0].item(),eigen_max=eig[-1].item(),
                    eigen_quantiles=torch.quantile(eig,eig.new_tensor([0.,.01,.1,.5,.9,.99,1.])).tolist(),
                    covariance_trace=state['covariance'].trace().item(),damping=damping.item(),
                    damped_condition=((eig[-1].clamp_min(0)+damping)/(eig[0].clamp_min(0)+damping)).item(),
                    clipped_negative_eigenvalues=int((eig<0).sum()),output_energy_mean=p.cov_stats[0].item(),
                    output_floor=p.cov_stats[1].item(),floored_fraction=p.cov_stats[2].item(),
                    angle_probe_tokens=actual.numel(),nonfinite=False)
                self.rows.append(row)
                del p.current_cov
            dist.all_gather(params[item['offset']:item['offset']+world],p)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--stop', type=int, default=3250)
    parser.add_argument('--lr-multiplier', type=float, default=1.0)
    parser.add_argument('--peak-lr', type=float, default=.0275)
    parser.add_argument('--damping', type=float, default=.01)
    parser.add_argument('--cov-ema', type=float, default=.95)
    parser.add_argument('--refresh-every', type=int, default=25)
    parser.add_argument('--floor-relative', type=float, default=1e-6)
    parser.add_argument('--floor-absolute', type=float, default=1e-12)
    parser.add_argument('--max-seconds', type=float, default=7200)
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
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=.7),
                       dict(params=[model.proj.weight], lr=.004),
                       dict(params=[p for p in model.parameters() if p.ndim < 2], lr=.015)],
                      betas=(.8,.95), eps=1e-10, weight_decay=.001, fused=True)
    optimizer2 = SoftAngular([p for p in model.blocks.parameters() if p.ndim == 2], args.peak_lr)
    names = {id(p):n for n,p in model.named_parameters()}
    for i,p in enumerate(optimizer2.param_groups[0]['params']):
        p.owner, p.label = i % world, names[id(p)]
    manifest = [(f.name, f.stat().st_size) for f in sorted(args.data.glob('fineweb_train_*.bin'))]
    source_hash = hashlib.sha256(code.encode()).hexdigest()
    config = dict(seed=0, peak_lr=args.peak_lr, batch=batch_size, world=world, files=manifest,
                  trainer_sha256=source_hash, damping=args.damping, cov_ema=args.cov_ema,
                  refresh_every=args.refresh_every, floor_relative=args.floor_relative,
                  floor_absolute=args.floor_absolute, switch=975,lr_multiplier=args.lr_multiplier,
                  optimizer='original_soft_input_only',calibration='once_global_finite_angle_at_976',
                  metric='EMA data-averaged input-only, refresh every 25; not full projected H',
                  stopping='Full step 3250; no validation-gap rejection and no sweep')
    if not (args.resume/'READY').exists():
        raise ValueError('Incomplete checkpoint')
    saved = torch.load(args.resume/'common.pt', map_location='cpu', weights_only=True)
    old = saved['config']
    start = saved['step']
    original = old['trainer_sha256'] == 'a6715cd56fbdd8619f8f5f68d4a402f4ff85ce2d42214fc917adc7e9fa81febd'
    if original:
        assert start == 975 and saved['mode'] == 'adaptive'
    else:
        assert old['trainer_sha256'] == source_hash and saved['mode'] == 'soft_angular'
        for key in ('damping','cov_ema','refresh_every','floor_relative','floor_absolute','lr_multiplier'):
            assert old[key] == config[key], key
    for key in ('seed','peak_lr','batch','world','switch'):
        assert old[key] == config[key], (key,old[key],config[key])
    assert manifest[:len(old['files'])] == old['files']
    assert 975 <= start < args.stop
    model.load_state_dict(saved['model'])
    optimizer1.load_state_dict(saved['adam'])
    del saved
    shard = torch.load(args.resume/f'rank{rank}.pt', map_location='cpu', weights_only=True)
    optimizer2.load_state_dict(shard['muon'])
    torch.set_rng_state(shard['cpu_rng'])
    torch.cuda.set_rng_state(shard['gpu_rng'], device)
    del shard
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
    stop_reason = 'completed'
    val_loss = None
    for step in range(start, args.stop+1):
        budget_flag = torch.tensor(time.perf_counter()-wall_start > args.max_seconds, device=device, dtype=torch.int)
        dist.all_reduce(budget_flag, op=dist.ReduceOp.MAX)
        budget_stop = bool(budget_flag.item())
        if step in (start,args.stop) or step % 125 == 0 or budget_stop:
            model.eval()
            loss_sum = torch.zeros((),device=device)
            with torch.no_grad():
                for i in range(len(val_inputs)//mbs):
                    loss_sum += model(val_inputs[i*mbs:(i+1)*mbs],val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(loss_sum)
            val_loss = (loss_sum/val_tokens).item()
            if not math.isfinite(val_loss):
                raise FloatingPointError('Nonfinite validation loss')
            gap = val_loss-baseline[step] if step in baseline else None
            if rank == 0:
                row = dict(event='validation',step=step,val_loss=val_loss,baseline=baseline.get(step),
                    gap=gap,training_seconds=training_seconds,wall_seconds=time.perf_counter()-wall_start)
                with (args.output/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
            model.train()
        if budget_stop:
            stop_reason = 'compute_budget_time_limit'
        if step == args.stop or stop_reason != 'completed':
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
                    step=step,mode='soft_angular'),checkpoint/'common.pt')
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
            break
        inputs,targets = next(train_loader)
        assert len(inputs) == mbs
        refresh = (step-975) % args.refresh_every == 0
        optimizer2.refresh = refresh
        optimizer2.update_step = step+1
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
        if not math.isfinite(train_loss):
            raise FloatingPointError('Nonfinite training loss')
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
                       refresh=refresh,core_seconds=core_seconds,total_seconds=total_seconds,
                       tokens_per_update=batch_size,tokens_per_second=batch_size/total_seconds,
                       wall_seconds=time.perf_counter()-wall_start,
                       lambda_t=optimizer2.param_groups[0]['lambda_base']*eta*args.lr_multiplier,
                       cuda_memory_allocated=torch.cuda.memory_allocated(),
                       cuda_memory_peak=torch.cuda.max_memory_allocated(),nonfinite=False)
            with (args.output/'metrics.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    dist.destroy_process_group()
