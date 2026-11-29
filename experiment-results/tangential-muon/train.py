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
import wandb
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
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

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

import directions
from directions import constrained_direction, spherical_step
# Keep identical converged polar computation in both arms; no aspect-ratio
# multiplier: D has a unit spectral budget and c=sqrt(min(rows, columns)).
directions.polar_ns = torch.compile(directions.polar_ns, fullgraph=True)

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=.0275, mu=.95):
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        super().__init__(params, dict(lr=lr, mu=mu))

    @torch.no_grad()
    def step(self):
        world = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            buckets = {}
            for p in params[rank::world]:
                buckets.setdefault(tuple(p.shape), []).append(p)
            for shape, local in buckets.items():
                w = torch.stack(local)
                raw = torch.stack([p.grad for p in local]) / batch_size
                for p in local:
                    if not self.state[p]:
                        self.state[p]["momentum"] = torch.zeros_like(p)
                        self.state[p]["dual_beta"] = p.new_zeros(())
                momentum = torch.stack([self.state[p]["momentum"] for p in local])
                momentum.lerp_(raw, 1-group["mu"])
                proposal = raw.lerp(momentum, group["mu"])
                beta = torch.stack([self.state[p]["dual_beta"] for p in local])
                unit = w / w.norm(dim=(-2,-1), keepdim=True)
                if args.mode == "projected":
                    u = directions.polar_ns(proposal)
                    radial = (u*unit).sum(dim=(-2,-1), keepdim=True)
                    d = u-radial*unit
                    info = dict(gap=w.new_zeros(len(local)), evaluations=1,
                                tangency=(d*unit).sum(dim=(-2,-1)).abs())
                else:
                    d, beta, info = constrained_direction(proposal, w, beta)
                    if self.measure:
                        u = directions.polar_ns(proposal)
                        radial = (u*unit).sum(dim=(-2,-1), keepdim=True)
                lr = group["lr"]
                next_w, theta, log_change = spherical_step(w, raw, d, lr, args.alpha)
                if not bool(torch.isfinite(next_w).all()):
                    raise FloatingPointError('Nonfinite spherical update or radius')
                if self.measure:
                    dims=(-2,-1)
                    radius=w.norm(dim=dims)
                    post_radius=next_w.norm(dim=dims)
                    after_unit=next_w/post_radius[:,None,None]
                    cosine=(unit*after_unit).sum(dim=dims)
                    actual=torch.atan2((after_unit-cosine[:,None,None]*unit).norm(dim=dims), cosine)
                    gr=(raw*unit).sum(dim=dims)
                    # Exact SVD audit on logged steps only; not used to select D.
                    spectral=torch.linalg.svdvals(d, driver="gesvd").amax(dim=-1)
                    if args.mode == 'constrained' and bool((spectral > 1.0001).any()):
                        raise FloatingPointError('Constrained spectral audit failed')
                    u_spectral=torch.linalg.svdvals(u, driver="gesvd").amax(dim=-1)
                    values=torch.stack([
                        raw.norm(dim=dims), radius, post_radius, gr, gr.abs(),
                        radial.flatten(), radial.flatten().abs(),
                        (raw*w).sum(dim=dims), log_change.flatten(), post_radius-radius,
                        d.norm(dim=dims), theta.flatten(), actual,
                        actual/lr if lr else torch.zeros_like(actual),
                        theta.flatten()/lr if lr else torch.zeros_like(actual),
                        info['tangency'], spectral, u_spectral,
                        (raw*d).sum(dim=dims), info['gap'],
                        torch.full_like(radius, info['evaluations']),
                    ],dim=-1)
                    self.rows.extend((names[id(p)], value) for p,value in zip(local,values))
                self.max_evals=max(self.max_evals,info['evaluations'])
                for j,p in enumerate(local):
                    p.copy_(next_w[j])
                    self.state[p]['momentum'].copy_(momentum[j])
                    self.state[p]['dual_beta'].copy_(beta[j])
            padding=(-len(params))%world
            padded=params+[torch.empty_like(params[-1]) for _ in range(padding)]
            for i in range(0,len(params),world):
                dist.all_gather(padded[i:i+world],padded[i+rank])


########################################
#                Setup                 #
########################################

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["projected","constrained"], required=True)
parser.add_argument("--peak-lr", type=float, default=.0275)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--alpha", type=float, default=1.0)
parser.add_argument("--stop", type=int, default=3250)
parser.add_argument("--extra-lr-fraction", type=float, help="For updates beyond 3250, hold this fraction of each peak LR")
parser.add_argument("--resume", type=Path)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--checkpoints", required=True, type=Path)
parser.add_argument("--data", required=True, type=Path)
parser.add_argument("--smoke", action="store_true", help="Full architecture, smaller batch and validation set")
args = parser.parse_args()
if args.stop > 3250 and not (args.extra_lr_fraction and args.extra_lr_fraction > 0):
    parser.error("continuation beyond cooldown requires --extra-lr-fraction")
args.output.mkdir(parents=True, exist_ok=True)
args.checkpoints.mkdir(parents=True, exist_ok=True)
torch.use_deterministic_algorithms(True)
torch.manual_seed(args.seed)
# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
if dist.get_rank() == 0:
    logfile = args.output / "train.log"
    wandb.init(project="tangential-muon", name=args.output.name, dir=str(args.output),
               config={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}, mode="offline")
    print(logfile)
def print0(s, console=False, log=True):
    if dist.get_rank() == 0:
        if console:
            print(s)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)

# we begin by logging this file itself
print0(code)
print0("# directions.py\n" + Path(directions.__file__).read_text())
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
       + f" on {torch.cuda.get_device_name(device)} with world_size {dist.get_world_size()}")
print0("="*100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
if args.smoke:
    batch_size = val_tokens = 8 * dist.get_world_size() * 1024
    mbs = 8
val_inputs, val_targets = next(distributed_data_generator("fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)


num_trials = 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss
    train_steps = 3250

    # initialize model parameters
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

        if name.endswith(".attn.proj.weight"):
            w.mul_(1.25)
        elif name.endswith(".mlp.proj.weight"):
            w.mul_(3.0)
        elif name.endswith(".mlp.fc.weight"):
            w.mul_(1.5)

    # create the optimizer(s)
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.910),
                        dict(params=[model.proj.weight], lr=0.0064),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.0195)],
                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([p for p in model.blocks.parameters() if p.ndim >= 2],
                      lr=args.peak_lr)
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # Match tuned MuonH: full matrix cooldown; auxiliary cooldown fraction .85.
    def set_hparams(step):
        progress=step/train_steps
        for opt, fraction in ((optimizer1,.85),(optimizer2,1.0)):
            multiplier=min(1.0,(1-progress)/fraction)
            for group in opt.param_groups:
                group['lr']=group['initial_lr']*multiplier


    ########################################
    #        Training and Validation       #
    ########################################

    rank = dist.get_rank()
    world = dist.get_world_size()
    names = {id(p):n for n,p in model.named_parameters()}
    start = 0
    manifest = [(f.name, f.stat().st_size) for f in sorted(args.data.glob("fineweb_train_*.bin"))]
    config = dict(seed=args.seed, peak_lr=args.peak_lr, mode=args.mode, alpha=args.alpha, c="sqrt_min_dimension", batch=batch_size, world=world,
                  files=manifest, trainer_sha256=hashlib.sha256(code.encode()).hexdigest(),
                  directions_sha256=hashlib.sha256(Path(directions.__file__).read_bytes()).hexdigest(),
                  init="tuned_muonh_actual_code", matrix_cooldown=1.0, aux_cooldown=.85,
                  aux_lr=[.910,.0064,.0195], momentum=.95, dual_tolerance=1e-4,
                  polar_iterations=32, val_tokens=val_tokens)
    if args.resume:
        if not (args.resume / "READY").exists():
            raise ValueError("Incomplete checkpoint")
        saved = torch.load(args.resume / "common.pt", map_location="cpu", weights_only=True)
        saved_config = saved["config"]
        if manifest[:len(saved_config["files"])] != saved_config["files"] or any(
            config[k] != v for k,v in saved_config.items() if k != "files"
        ):
            raise ValueError("Resume configuration or dataset mismatch")
        start = saved["step"]
        if start > args.stop or saved["mode"] != args.mode:
            raise ValueError("Incompatible optimizer branch or requested stopping step")
        model.load_state_dict(saved["model"])
        optimizer1.load_state_dict(saved["adam"])
        del saved
        shard = torch.load(args.resume / f"rank{rank}.pt", map_location="cpu", weights_only=True)
        optimizer2.load_state_dict(shard["muon"])
        torch.set_rng_state(shard["cpu_rng"])
        torch.cuda.set_rng_state(shard["gpu_rng"], device)
        del shard
    train_loader = distributed_data_generator("fineweb_train_*.bin", batch_size, skip=start)
    print0(f"config={config} start={start} mode={args.mode} stop={args.stop}", console=True)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    # start the clock
    training_time = 0
    wall_start=time.perf_counter()
    if rank==0:
        (args.output/"config.json").write_text(json.dumps(config,indent=2))
    last_val_step = start
    dist.barrier()
    t0 = time.perf_counter()
    for step in range(start, args.stop + 1):

        # --------------- VALIDATION SECTION -----------------
        val_step_freq = 125 if step / train_steps < 0.9 else 25
        if step in (start, args.stop) or step % val_step_freq == 0:
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > last_val_step else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            model.eval()
            val_loss = 0
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss += model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_tokens
            print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            if not torch.isfinite(val_loss):
                raise FloatingPointError(f"Validation diverged at {step}")
            if rank == 0:
                record=dict(step=step,val_loss=val_loss.item(),training_seconds=training_time,
                            segment_wall_seconds=time.perf_counter()-wall_start,seed=args.seed,mode=args.mode)
                with (args.output/"metrics.jsonl").open("a") as f:
                    f.write(json.dumps(record)+"\n")
                wandb.log({"objective": val_loss.item(), "val_loss": val_loss.item(), "updates":step})
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if step == args.stop or (step > start and step % 500 == 0):
            checkpoint = args.checkpoints / f"step-{step}"
            if (checkpoint / "READY").exists():
                raise FileExistsError(checkpoint)
            checkpoint.mkdir(parents=True, exist_ok=True)
            if rank == 0:
                torch.save(dict(model=model.state_dict(), adam=optimizer1.state_dict(), config=config,
                                step=step, mode=args.mode), checkpoint / "common.pt")
            torch.save(dict(muon=optimizer2.state_dict(), cpu_rng=torch.get_rng_state(),
                            gpu_rng=torch.cuda.get_rng_state(device)), checkpoint / f"rank{rank}.pt")
            dist.barrier()
            if rank == 0:
                (checkpoint / "READY").touch()
            dist.barrier()
        if step == args.stop:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        # accumulate across microbatches in case we are running with fewer than 8 gpus
        assert len(inputs) % mbs == 0
        for i in range(len(inputs) // mbs):
            model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        # set optimization hyperparameters and take a step
        if step < train_steps:
            set_hparams(step)
        else:
            for opt in optimizers:
                for group in opt.param_groups:
                    group["lr"] = group["initial_lr"] * args.extra_lr_fraction
        optimizer2.mode = args.mode
        optimizer2.max_evals=0
        optimizer2.measure = args.smoke or (step + 1) % 25 == 0 or step == 0 or step + 1 == args.stop
        optimizer2.valid = torch.ones((), device=device, dtype=torch.bool)
        optimizer2.rows = []
        if optimizer2.measure and rank == 0:
            total_grad = torch.stack([p.grad.float().norm() for p in model.parameters()]).norm() / batch_size
            total_weight = torch.stack([p.float().detach().norm() for p in model.parameters()]).norm()
        for opt in optimizers:
            opt.step()
        if optimizer2.measure:
            records = [(n, vec) for (n,_),vec in zip(optimizer2.rows,
                       torch.stack([v for _,v in optimizer2.rows]).tolist())]
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(records, gathered, dst=0)
            if rank == 0:
                fields = ["grad_norm","weight_pre","weight_post","raw_radial_signed","raw_radial_norm",
                          "muon_radial_signed","muon_radial_norm","grad_dot_weight","log_radius_change",
                          "radius_change","tangent_norm","intended_angle","actual_angle","actual_angle_over_lr",
                          "intended_angle_over_lr","tangency_residual","tangent_spectral_norm","muon_spectral_norm",
                          "gradient_alignment","normalized_dual_gap_bound","dual_evaluations"]
                row = dict(step=step+1, mode=optimizer2.mode, lr=optimizer2.param_groups[0]["lr"],
                           grad_norm=total_grad.item(), weight_pre=total_weight.item(),
                           matrices={n:dict(zip(fields,[x if math.isfinite(x) else None for x in v]))
                                     for part in gathered for n,v in part})
                with (args.output / "norms.jsonl").open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                wandb.log({"grad_norm": row["grad_norm"], "weight_norm":row["weight_pre"], "updates":step+1})
            optimizer2.rows.clear()
        model.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1-start):.2f}ms dual_evals:{optimizer2.max_evals}", console=True, log=False)

dist.destroy_process_group()

if rank == 0:
    (args.output/"result.json").write_text(json.dumps(dict(mode=args.mode,seed=args.seed,
        peak_lr=args.peak_lr,step=args.stop,val_loss=val_loss.item(),training_seconds=training_time,
        segment_wall_seconds=time.perf_counter()-wall_start,checkpoint=str(checkpoint)),indent=2))
    wandb.finish()
