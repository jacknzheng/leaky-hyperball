"""
train_gpt_simple.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.
"""

import os
import sys
with open(__file__) as f:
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
    # sampled mean output energy; the second moment includes every selected token.
    x = x.detach().flatten(0, -2).float()
    y2 = F.linear(x, weight.float()).square().sum(-1)
    mean_y2 = y2.mean()
    dist.all_reduce(mean_y2, op=dist.ReduceOp.AVG)
    floor = (mean_y2 * args.floor_relative).clamp_min(args.floor_absolute)
    # 'weighted' divides each token by its squared output norm (relative output
    # change); 'plain' is the ordinary input second moment (absolute change).
    z = x * y2.clamp_min(floor).rsqrt().unsqueeze(-1) if args.weighting == 'weighted' else x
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
        if collect or probe:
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

def inverse_root(cov, relative_damping):
    cov = (cov + cov.T) * 0.5
    values, vectors = torch.linalg.eigh(cov)
    damping = (relative_damping * cov.trace() / cov.shape[0]).clamp_min(1e-12)
    # Negative eigenvalues from roundoff are clipped; damping stays in the
    # original covariance units. There is NO trace normalization of the metric.
    root = (vectors * (values.clamp_min(0) + damping).rsqrt()) @ vectors.T
    return root, values, damping


@torch.compile
def covariance_update(grad, momentum, preconditioner, covariance, mu=0.95):
    momentum.lerp_(grad, 1 - mu)
    direction = grad.lerp(momentum, mu)
    # Muon's own step Q (as in the 3.2747 MuonH control) sets the size; the
    # whitened direction polar(M P) P is rescaled to Q's size measured on the
    # data, sqrt(tr(U Sigma U^T)). With P = c I this returns Q exactly.
    muon = zeropower_via_newtonschulz5(direction).float() * max(1, grad.size(-2) / grad.size(-1))**0.5
    whitened = zeropower_via_newtonschulz5(direction @ preconditioner).float() @ preconditioner
    muon_size = ((muon @ covariance) * muon).sum().clamp_min(0).sqrt()
    whitened_size = ((whitened @ covariance) * whitened).sum().clamp_min(0).sqrt()
    scale = muon_size / torch.where(whitened_size > 0, whitened_size, torch.ones_like(whitened_size))
    return whitened * scale, muon_size, scale


from diagnostics import NORM_FIELDS, update_geometry, feature_geometry


class CadenceMuon(torch.optim.Optimizer):
    def __init__(self, params, lr):
        super().__init__(sorted(params, key=lambda p: p.size(), reverse=True),
                         dict(lr=lr, weight_decay=0., mu=.95))

    @torch.no_grad()
    def step(self):
        rank, world = dist.get_rank(), dist.get_world_size()
        self.norm_rows, self.feature_rows, self.spectrum_rows = [], [], []
        self.inverse_events = []
        valid = torch.ones((), device=device, dtype=torch.bool)
        for group in self.param_groups:
            params = group['params']
            assert len(params) % world == 0
            for offset in range(0, len(params), world):
                p = params[offset + rank]
                state = self.state[p]
                before = p.clone()
                gradient_norm = p.grad.norm() / batch_size
                spectrum = dict(name=p.label, step=self.completed_step)
                if self.refresh:
                    current = p.current_cov
                    if 'covariance' not in state:
                        state['covariance'] = current.clone()
                    else:
                        state['covariance'].lerp_(current, 1 - args.cov_ema)
                    event_start = torch.cuda.Event(enable_timing=True)
                    event_end = torch.cuda.Event(enable_timing=True)
                    event_start.record()
                    root, eig, damping = inverse_root(state['covariance'], args.damping if self.completed_step > args.switch_step else 1e6)
                    event_end.record()
                    self.inverse_events.append((event_start, event_end))
                    state['preconditioner'] = root
                    self.last_refresh = self.completed_step
                    valid.logical_and_(torch.isfinite(root).all())
                    spectrum.update(ema_eigenvalues=eig.detach(), damping=damping.detach(),
                                    ema_trace=state['covariance'].trace().detach())
                if 'fixed_radius' not in state:
                    state['fixed_radius'] = before.norm()
                radius = state['fixed_radius']
                direction, muon_size, scale = covariance_update(
                    p.grad, state['momentum'], state['preconditioner'], state['covariance'], group['mu'])
                optimizer_delta = direction * (-group['lr'] * args.step_ratio)
                p.add_(optimizer_delta)
                p.mul_(radius / p.norm())
                valid.logical_and_(torch.isclose(p.norm(), radius, rtol=3e-6, atol=0))
                valid.logical_and_(torch.isfinite(scale) & torch.isfinite(muon_size))
                if self.collected:
                    spectrum.update(muon_feature_size=muon_size.detach(), matched_scale=scale.detach())
                norms = update_geometry(before, p, optimizer_delta, gradient_norm)
                self.norm_rows.append(norms)
                valid.logical_and_(torch.isfinite(norms).all() & (norms[0] > 0) & (norms[1] > 0))
                if self.collected:
                    stats = p.cov_stats
                    spectrum.update(floor_statistics=stats.detach(),
                        covariance_age=self.completed_step-self.last_refresh)
                    delta = p - before
                    spectrum['training_batch_actual_feature_rms'] = (
                        ((delta @ p.current_cov) * delta).sum().clamp_min(0).sqrt()).detach()
                    spectrum['training_batch_optimizer_feature_rms'] = (
                        ((optimizer_delta @ p.current_cov) * optimizer_delta).sum().clamp_min(0).sqrt()).detach()
                if self.measure:
                    # Additional spectra are diagnostics only: never update the EMA here.
                    diag_start = torch.cuda.Event(enable_timing=True)
                    diag_end = torch.cuda.Event(enable_timing=True)
                    diag_start.record()
                    spectrum['current_eigenvalues'] = torch.linalg.eigvalsh(
                        (p.current_cov + p.current_cov.T) * .5).detach()
                    if not self.refresh:
                        spectrum['ema_eigenvalues'] = torch.linalg.eigvalsh(
                            (state['covariance'] + state['covariance'].T) * .5).detach()
                        spectrum['damping'] = (args.damping * state['covariance'].trace() / p.shape[1]).clamp_min(1e-12).detach()
                        spectrum['ema_trace'] = state['covariance'].trace().detach()
                    diag_end.record()
                    self.diagnostic_events.append((diag_start, diag_end))
                    px, _ = old_probes[p.label]
                    fixed_before = F.linear(px, before)
                    fixed_after = F.linear(px, p)
                    self.feature_rows.append(dict(name=p.label,
                        fixed_input=feature_geometry(fixed_before, fixed_after,
                                                     args.floor_relative, args.floor_absolute)))
                if self.collected:
                    self.spectrum_rows.append(spectrum)
                    del p.current_cov
                dist.all_gather(params[offset:offset+world], p)
        # One collective failure decision, avoiding a deadlock on one bad owner.
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
        if not valid.item():
            raise FloatingPointError('Nonfinite geometry or zero weight norm')
        self.norm_rows = torch.stack(self.norm_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Weighted covariance MuonH from the step-975 checkpoint.')
    parser.add_argument('--resume', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--mode', choices=('matched-muonh',), default='matched-muonh')
    parser.add_argument('--weighting', choices=('weighted', 'plain'), required=True)
    # Damping relative to the mean eigenvalue: large values approach plain MuonH.
    parser.add_argument('--damping', type=float, default=.01)
    # Output-space step as a multiple of Muon's own step size.
    parser.add_argument('--step-ratio', type=float, default=1.)
    # Updates up to this step use damping 1e6 (plain MuonH); whitening starts after it.
    parser.add_argument('--switch-step', type=int, default=975)
    parser.add_argument('--refresh-every', type=int, choices=(25,), required=True)
    parser.add_argument('--stop', type=int, choices=(3250,), default=3250)
    parser.add_argument('--max-seconds', type=float, required=True)
    parser.add_argument('--expected-start-loss', type=float, default=3.6683349609375)
    parser.add_argument('--start-loss-tolerance', type=float, default=1e-6)
    parser.add_argument('--reference-replay', type=Path)
    parser.add_argument('--diagnostics', choices=('on',), default='on')
    args = parser.parse_args()
    # Fixed controls cannot be accidentally changed by sweep arguments.
    # Muon's peak LR: the step is Muon's size, only its direction is whitened.
    args.peak_lr, args.cov_ema = .0275, .95
    args.floor_relative, args.floor_absolute = 1e-6, 1e-12
    assert (args.switch_step - 975) % args.refresh_every == 0, 'Whitening must start on a refresh step'
    if args.max_seconds <= 0 or not (args.resume/'READY').is_file():
        raise ValueError('A complete audited step-975 checkpoint and positive time limit are required')
    if not torch.__version__.startswith('2.11.0') or torch.version.cuda != '12.8':
        raise RuntimeError(f'Preserve GPU runtime: need Torch 2.11.0+cu128, found {torch.__version__}/{torch.version.cuda}')
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group(backend='nccl', device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 8, 'Preserve all eight checkpoint shards and ownership mapping'
    audit = json.loads(args.audit.read_text())
    assert audit['step'] == 975 and len(audit['files']) == 9
    # Each rank verifies its own shard; rank zero verifies the shared file.
    verified = torch.ones((),device=device,dtype=torch.int)
    for filename in ([f'rank{rank}.pt'] + (['common.pt'] if rank == 0 else [])):
        path = args.resume/filename
        h = hashlib.sha256()
        if not path.is_file():
            verified.zero_()
            continue
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(8*1024*1024),b''):
                h.update(chunk)
        expected = audit['files'][filename]
        if path.stat().st_size != expected['bytes'] or h.hexdigest() != expected['sha256']:
            verified.zero_()
    dist.all_reduce(verified,op=dist.ReduceOp.MIN)
    if not verified.item():
        raise ValueError('Input checkpoint does not match the audited step-975 bytes')
    saved = torch.load(args.resume/'common.pt', map_location='cpu', weights_only=True, mmap=True)
    old = saved['config']
    start = saved['step']
    assert start == 975 and saved['mode'] == 'adaptive', 'Never initialize or resume another step'
    assert old['trainer_sha256'] == audit['source_sha256'] == 'a6715cd56fbdd8619f8f5f68d4a402f4ff85ce2d42214fc917adc7e9fa81febd'
    batch_size, val_tokens, mbs = 524288, 10485760, 64
    manifest = [(f.name,f.stat().st_size) for f in sorted(args.data.glob('fineweb_train_*.bin'))]
    assert manifest == old['files'], 'Require the original ordered training shard manifest'
    assert (old['seed'],old['peak_lr'],old['batch'],old['world'],old['switch']) == (0,.0275,batch_size,8,975)
    baseline = {int(s):float(v) for s,v in re.findall(r'^step:(\d+)/3250 val_loss:(\S+)',args.baseline.read_text(),re.M)}
    if rank == 0:
        args.output.mkdir(parents=True,exist_ok=False)
        args.checkpoints.mkdir(parents=True,exist_ok=False)
    dist.barrier()
    model = GPT(50304,12,768).cuda()
    optimizer1 = AdamW([dict(params=[model.embed.weight],lr=.7),
                       dict(params=[model.proj.weight],lr=.004),
                       dict(params=[p for p in model.parameters() if p.ndim<2],lr=.015)],
                       betas=(.8,.95),eps=1e-10,weight_decay=.001,fused=True)
    optimizer2 = CadenceMuon([p for p in model.blocks.parameters() if p.ndim==2],args.peak_lr)
    names = {id(p):n for n,p in model.named_parameters()}
    for i,p in enumerate(optimizer2.param_groups[0]['params']):
        p.owner,p.label = i % world,names[id(p)]
    owned = [p for p in optimizer2.param_groups[0]['params'] if p.owner == rank]
    assert len(owned) == 9
    model.load_state_dict(saved['model'])
    optimizer1.load_state_dict(saved['adam'])
    del saved
    shard = torch.load(args.resume/f'rank{rank}.pt',map_location='cpu',weights_only=True,mmap=True)
    assert len(shard['muon']['state']) == 9
    assert all(set(s) == {'momentum'} for s in shard['muon']['state'].values())
    optimizer2.load_state_dict(shard['muon'])
    for group in optimizer2.param_groups:
        group.update(initial_lr=args.peak_lr, lr=args.peak_lr, weight_decay=0.)
    torch.set_rng_state(shard['cpu_rng'])
    torch.cuda.set_rng_state(shard['gpu_rng'],device)
    del shard
    for p in model.parameters():
        dist.broadcast(p.detach(),0)
    train_loader = distributed_data_generator('fineweb_train_*.bin',batch_size,skip=975)
    val_inputs,val_targets = next(distributed_data_generator('fineweb_val_*.bin',val_tokens))
    probe_inputs,probe_targets = val_inputs[-1:],val_targets[-1:]
    source_hash = hashlib.sha256(code.encode()).hexdigest()
    config = dict(mode=args.mode,seed=0,peak_lr=args.peak_lr,weight_decay=0.,radius_reference='step_975',direction='polar(M P) P scaled to Muon feature size',weighting=args.weighting,validation_spike=.20,baseline_gap=.40,cov_ema=.95,damping=args.damping,step_ratio=args.step_ratio,switch_step=args.switch_step,
                  cov_sample_sequences_per_rank=8,cov_sample_seed=91237,refresh_every=args.refresh_every,probe_every=25,stop=args.stop,start=975,
                  floor_relative=1e-6,floor_absolute=1e-12,batch=batch_size,world=world,
                  files=manifest,trainer_sha256=source_hash,diagnostics=args.diagnostics,
                  diagnostics_sha256=hashlib.sha256(Path(__file__).with_name('diagnostics.py').read_bytes()).hexdigest(),
                  checkpoint_hashes=audit['files'],parent_config=old,
                  runtime=dict(torch=torch.__version__,cuda=torch.version.cuda,
                               gpu=torch.cuda.get_device_name(),python=sys.version))
    if rank == 0:
        (args.output/'source.py').write_text(code)
        (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    model.compile(dynamic=False)
    wall_start = time.perf_counter()
    training_seconds = 0.
    norm_buffer,step_buffer = [],[]
    stop_reason = 'completed'
    best_validation = math.inf
    optimizer2.last_refresh = None
    for step in range(975,args.stop+1):
        budget = torch.tensor(time.perf_counter()-wall_start >= args.max_seconds,device=device,dtype=torch.int)
        dist.all_reduce(budget,op=dist.ReduceOp.MAX)
        if budget.item():
            stop_reason = 'compute_budget_time_limit'
        ending = step == args.stop or stop_reason != 'completed'
        if step in (975,976,980,985) or step % 25 == 0 or ending:
            model.eval()
            loss_sum = torch.zeros((),device=device)
            with torch.no_grad():
                for i in range(len(val_inputs)//mbs):
                    loss_sum += model(val_inputs[i*mbs:(i+1)*mbs],val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(loss_sum)
            val_loss = (loss_sum/val_tokens).item()
            if not math.isfinite(val_loss):
                raise FloatingPointError('Nonfinite validation loss')
            if step == 975 and abs(val_loss-args.expected_start_loss) > args.start_loss_tolerance:
                raise ValueError(('Restored step-975 validation mismatch',val_loss,args.expected_start_loss))
            prior_best = best_validation
            if val_loss >= prior_best + .20:
                stop_reason = 'validation_spike'
                ending = True
            if step in baseline and val_loss > baseline[step] + .40:
                stop_reason = 'gap_to_muon'
                ending = True
            best_validation = min(best_validation, val_loss)
            if rank == 0:
                row = dict(event='validation',prior_best=(prior_best if math.isfinite(prior_best) else None),stop_reason=stop_reason if ending else None,step=step,val_loss=val_loss,baseline=baseline.get(step),
                           wall_seconds=time.perf_counter()-wall_start)
                with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
            model.train()
        if ending:
            if norm_buffer:
                torch.save(dict(steps=step_buffer,names=[p.label for p in owned],fields=NORM_FIELDS,
                                values=torch.stack(norm_buffer).cpu()),args.output/f'norms-rank{rank}-through-{step}.pt')
            checkpoint = args.checkpoints/f'step-{step}'
            if rank == 0:
                checkpoint.mkdir(exist_ok=False)
                (args.output/'result.json').write_text(json.dumps(dict(start=975,step=step,val_loss=val_loss,
                    stop_reason=stop_reason,checkpoint_complete=False,source_hash=source_hash),indent=2))
            dist.barrier()
            if rank == 0:
                torch.save(dict(model=model.state_dict(),adam=optimizer1.state_dict(),config=config,
                                step=step,mode=args.mode),checkpoint/'common.pt')
            torch.save(dict(muon=optimizer2.state_dict(),cpu_rng=torch.get_rng_state(),
                            gpu_rng=torch.cuda.get_rng_state(device)),checkpoint/f'rank{rank}.pt')
            dist.barrier()
            if rank == 0:
                (checkpoint/'READY').touch()
                (args.output/'result.json').write_text(json.dumps(dict(start=975,step=step,val_loss=val_loss,
                    stop_reason=stop_reason,checkpoint_complete=True,source_hash=source_hash,
                    training_seconds=training_seconds,wall_seconds=time.perf_counter()-wall_start),indent=2))
            break
        inputs,targets = next(train_loader)
        assert len(inputs) == mbs
        refresh = (step-975) % args.refresh_every == 0
        measure = args.diagnostics == 'on' and ((step-975) % 25 == 0 or step+1 == args.stop)
        collected = refresh or measure
        optimizer2.refresh,optimizer2.measure,optimizer2.collected = refresh,measure,collected
        optimizer2.completed_step = step+1
        optimizer2.diagnostic_events = []
        if step == 975:
            batch_hash = hashlib.sha256(inputs.cpu().numpy().tobytes()+targets.cpu().numpy().tobytes()).hexdigest()
            probe_hash = hashlib.sha256(probe_inputs.cpu().numpy().tobytes()).hexdigest()
        torch.cuda.synchronize()
        total_tick = time.perf_counter()
        if measure:
            cpu_rng,gpu_rng = torch.get_rng_state(),torch.cuda.get_rng_state(device)
            probe,probes = True,{}
            with torch.no_grad():model.forward(probe_inputs,probe_targets)
            old_probes = probes
            probe,probes = False,{}
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng,device)
        torch.cuda.synchronize()
        core_tick = time.perf_counter()
        collect = collected
        if collected:
            cpu_rng,gpu_rng = torch.get_rng_state(),torch.cuda.get_rng_state(device)
            # The sample is shared by all layers on this rank. Its independent
            # seed makes it reproducible without advancing either training RNG.
            sample_rng = torch.Generator(device="cpu").manual_seed(91237 + step * world + rank)
            sample = torch.randperm(mbs, generator=sample_rng)[:mbs // 8]
            sample_ids = sample.to(inputs.device)
            with torch.no_grad():
                model.forward(inputs.index_select(0, sample_ids), targets.index_select(0, sample_ids))
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng,device)
        collect = False
        torch.cuda.synchronize()
        collection_seconds = time.perf_counter()-core_tick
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
        if step == 975:
            gradients = {p.label:hashlib.sha256(p.grad.cpu().numpy().tobytes()).hexdigest() for p in owned}
        eta = min(1.,(1-step/3250)/.7)
        for opt in (optimizer1,optimizer2):
            for group in opt.param_groups:
                group['lr'] = group['initial_lr'] * eta
        optimizer1.step()
        optimizer2.step()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        core_seconds = time.perf_counter()-core_tick
        training_seconds += core_seconds
        inverse_seconds = sum(a.elapsed_time(b) for a,b in optimizer2.inverse_events)/1000
        diagnostic_spectrum_seconds = sum(a.elapsed_time(b) for a,b in optimizer2.diagnostic_events)/1000
        if step == 975:
            replay = dict(start=975,first_update=976,batch_sha256=batch_hash,probe_sha256=probe_hash,
                          gradient_sha256=gradients,momentum_sha256={},weight_sha256={})
            for p in owned:
                replay['momentum_sha256'][p.label] = hashlib.sha256(optimizer2.state[p]['momentum'].cpu().numpy().tobytes()).hexdigest()
                replay['weight_sha256'][p.label] = hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()
            replay['model_sha256'] = {}
            for name,p in model.state_dict().items():
                replay['model_sha256'][name] = hashlib.sha256(p.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
            (args.output/f'replay-rank{rank}.json').write_text(json.dumps(replay,indent=2)+'\n')
            if args.reference_replay:
                reference = json.loads((args.reference_replay/f'replay-rank{rank}.json').read_text())
                # All three arms refresh from the same first batch at update 976.
                keys = ['batch_sha256','probe_sha256','gradient_sha256','momentum_sha256']
                equal = torch.tensor(all(replay[k]==reference[k] for k in keys),device=device,dtype=torch.int)
                dist.all_reduce(equal,op=dist.ReduceOp.MIN)
                if not equal.item():raise ValueError('First-update replay mismatch; sweep must stop')
        if collected:
            with (args.output/f"samples-rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(dict(update=step+1, refresh=refresh, population=mbs,
                    sequence_length=inputs.shape[1], selected=sample.tolist()))+"\n")
        norm_buffer.append(optimizer2.norm_rows.detach())
        step_buffer.append(step+1)
        if len(norm_buffer) == 25:
            torch.save(dict(steps=step_buffer,names=[p.label for p in owned],fields=NORM_FIELDS,
                            values=torch.stack(norm_buffer).cpu()),args.output/f'norms-rank{rank}-through-{step+1}.pt')
            norm_buffer,step_buffer = [],[]
        if measure:
            spectrum_cpu = [{key:value.cpu() if isinstance(value,Tensor) else value for key,value in row.items()}
                            for row in optimizer2.spectrum_rows]
            torch.save(spectrum_cpu,args.output/f'spectra-rank{rank}-step-{step+1}.pt')
            summaries = []
            for entry in spectrum_cpu:
                summary = dict(name=entry['name'],step=step+1,covariance_age=entry['covariance_age'])
                for kind in ('current','ema'):
                    if kind+'_eigenvalues' not in entry:
                        continue
                    eigenvalues = entry[kind+'_eigenvalues']
                    minimum,maximum = eigenvalues[0].item(),eigenvalues[-1].item()
                    summary[kind] = dict(minimum=minimum,maximum=maximum,trace=eigenvalues.sum().item(),
                        quantiles=torch.quantile(eigenvalues,torch.tensor([0.,.01,.1,.5,.9,.99,1.])).tolist(),
                        negative_count=int((eigenvalues<0).sum()),
                        raw_condition=maximum/minimum if minimum>0 else None,
                        raw_condition_nonpositive_minimum=minimum<=0)
                    if kind == 'ema':
                        damping = entry['damping'].item()
                        summary[kind].update(damping=damping,
                            damped_condition=(max(maximum,0)+damping)/(max(minimum,0)+damping),
                            maximum_inverse_root=(max(minimum,0)+damping)**-.5)
                summary['floor'] = dict(zip(('mean_output_energy','value','fraction','minimum_output_energy',
                                            'maximum_output_energy'),entry['floor_statistics'].tolist()))
                summary['metric_actual_step_norm'] = entry['training_batch_actual_feature_rms'].item()
                summary['metric_optimizer_step_norm'] = entry['training_batch_optimizer_feature_rms'].item()
                summaries.append(summary)
            with (args.output/f'spectrum-summary-rank{rank}.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step+1,matrices=summaries),allow_nan=False)+'\n')
        if measure:
            cpu_rng,gpu_rng = torch.get_rng_state(),torch.cuda.get_rng_state(device)
            probe,probes = True,{}
            with torch.no_grad():model.forward(probe_inputs,probe_targets)
            probe = False
            for row in optimizer2.feature_rows:
                row['network'] = feature_geometry(old_probes[row['name']][1],probes[row['name']][1],
                                                  args.floor_relative,args.floor_absolute)
            with (args.output/f'features-rank{rank}.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step+1,matrices=optimizer2.feature_rows),allow_nan=False)+'\n')
            old_probes,probes = {},{}
            torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng,device)
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-total_tick
        timings = torch.tensor([core_seconds,elapsed,collection_seconds,inverse_seconds,diagnostic_spectrum_seconds],device=device)
        dist.all_reduce(timings,op=dist.ReduceOp.MAX)
        if rank == 0:
            values = timings.tolist()
            row = dict(event='train',step=step+1,train_loss=train_loss,lr=optimizer2.param_groups[0]['lr'],
                       refresh=refresh,probe=measure,covariance_collected=collected,
                       core_seconds=values[0],total_seconds=values[1],collection_seconds=values[2],
                       inverse_seconds=values[3],diagnostic_spectrum_seconds=values[4])
            with (args.output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    dist.destroy_process_group()
