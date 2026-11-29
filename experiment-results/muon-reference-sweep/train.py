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

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                    w = p.detach()
                    lr = group["lr"]
                    if self.measure:
                        # Gradients are summed over tokens and ranks. Record per-token norms.
                        raw_grad_norm = p.grad.float().norm() / batch_size
                        before = w.clone()
                    update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    q = update.float()
                    # All reductions use the current pre-update FP32 W and full scaled Q.
                    a = w.square().sum()
                    dot = (w * q).sum()
                    c = q.square().sum()
                    nonzero = a > 0
                    radial = torch.where(nonzero, dot / a.clamp_min(1e-30), 0.)
                    reference_lr = group["initial_lr"]
                    reference_decay = group["weight_decay"]
                    k = lr / reference_lr
                    if self.mode == "radial":
                        decay = k * reference_decay + (k - 1) * radial
                    elif self.mode == "scheduled":
                        decay = torch.full_like(radial, k * reference_decay)
                    else:
                        decay = torch.full_like(radial, reference_decay)
                    self.valid.logical_and_(torch.isfinite(decay))
                    state.setdefault("negative_count", torch.zeros((), device=p.device)).add_(decay < 0)
                    state.setdefault("update_count", torch.zeros((), device=p.device)).add_(1)
                    state["lambda_min"] = torch.minimum(state.get("lambda_min", decay), decay)
                    state["lambda_max"] = torch.maximum(state.get("lambda_max", decay), decay)
                    # Decoupled decay followed by the original full Muon direction. No projection.
                    p.mul_(1 - lr * decay)
                    p.add_(update, alpha=-lr)
                    if self.measure:
                        # Match the exact equilibrium expression at the reference LR,
                        # evaluated at THIS step's b (not a frozen b or target radius).
                        s0 = reference_decay + radial
                        d = 2 * s0 / reference_lr - s0.square()
                        disc = 1 - lr**2 * d
                        root_valid = nonzero & (disc >= 0) & (1-reference_lr*s0 >= 0)
                        exact_decay = lr * d / (1 + disc.clamp_min(0).sqrt()) - radial
                        nan = torch.full_like(a, float("nan"))
                        exact_decay = torch.where(root_valid, exact_decay, nan)
                        denominator = torch.where(nonzero, a.sqrt(), nan)
                        # atan2 on the actual FP32 displacement retains small angles.
                        delta = p - before
                        proj = (delta * before).sum() / a.clamp_min(1e-30)
                        turn = torch.atan2((delta - proj * before).norm(), (1 + proj) * a.sqrt())
                        self.rows.append((names[id(p)], torch.stack([
                            raw_grad_norm, a.sqrt(), p.norm(), c.sqrt(), dot,
                            dot / (a*c).sqrt(), torch.where(nonzero, turn, nan), decay,
                            raw_grad_norm / denominator, c.sqrt() / denominator,
                            torch.where(nonzero, radial, nan), exact_decay, disc,
                            root_valid.float(), state["negative_count"].clone(),
                            state["update_count"].clone(), state["lambda_min"].clone(),
                            state["lambda_max"].clone(),
                        ])))

                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


########################################
#                Setup                 #
########################################

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["baseline","scheduled","radial"], required=True)
parser.add_argument("--peak-lr", type=float, default=.025)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--switch", type=int, default=0)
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
    wandb.init(project="muon-reference-sweep", name=args.output.name, dir=str(args.output),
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
    train_steps = 8 if args.smoke else 3250

    # initialize model parameters
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "proj" in name:
                w.zero_()
            elif "embed" in name:
                w.normal_()  # default torch init
            else:
                w.normal_(std=0.33**0.5 / w.size(-1)**0.5)  # default torch init
        elif name.endswith("bias"):
            w.zero_()
        elif name.endswith("gains"):
            w.normal_(mean=1, std=0)
        else:
            raise Exception(f"Uninitialized parameter: {name}")

    # create the optimizer(s)
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.7),
                        dict(params=[model.proj.weight], lr=0.004),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.015)],
                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = Muon([p for p in model.blocks.parameters() if p.ndim >= 2],
                      lr=args.peak_lr, weight_decay=0.05)
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]

    # learning rate schedule: stable then decay
    def set_hparams(step, cooldown_frac=0.7):
        progress = step / train_steps
        assert 0 <= progress < 1
        if progress < 1 - cooldown_frac:
            eta = 1.0
        else:
            eta = (1 - progress) / cooldown_frac
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * eta


    ########################################
    #        Training and Validation       #
    ########################################

    rank = dist.get_rank()
    world = dist.get_world_size()
    names = {id(p):n for n,p in model.named_parameters()}
    start = 0
    manifest = [(f.name, f.stat().st_size) for f in sorted(args.data.glob("fineweb_train_*.bin"))]
    config = dict(seed=args.seed, peak_lr=args.peak_lr, switch=args.switch, batch=batch_size, world=world,
                  files=manifest, trainer_sha256=hashlib.sha256(code.encode()).hexdigest())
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
        if start > args.stop or (start > args.switch and saved["mode"] != args.mode):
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
    last_val_step = start
    dist.barrier()
    wall_start = time.perf_counter()
    t0 = wall_start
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
                wandb.log({"objective": val_loss.item(), "val_loss": val_loss.item(), "updates":step, "training_seconds":training_time, "wall_seconds":time.perf_counter()-wall_start})
                with (args.output / "validation.jsonl").open("a") as f:
                    f.write(json.dumps(dict(step=step, val_loss=val_loss.item(), training_seconds=training_time,
                                             wall_seconds=time.perf_counter()-wall_start, tokens_seen=step*batch_size)) + "\n")
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if (step == args.stop or (step > start and step == args.switch) or (step > start and step % 500 == 0)):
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
        optimizer2.mode = args.mode if step >= args.switch else "baseline"
        optimizer2.measure = args.smoke or (step + 1) % 25 == 0 or step in (0,args.switch) or step + 1 == args.stop
        optimizer2.valid = torch.ones((), device=device, dtype=torch.bool)
        optimizer2.rows = []
        if optimizer2.measure and rank == 0:
            total_grad = torch.stack([p.grad.float().norm() for p in model.parameters()]).norm() / batch_size
            total_weight = torch.stack([p.float().detach().norm() for p in model.parameters()]).norm()
        for opt in optimizers:
            opt.step()
        dist.all_reduce(optimizer2.valid, op=dist.ReduceOp.MIN)
        if not optimizer2.valid.item():
            raise FloatingPointError(f"Nonfinite weight decay at update {step+1}")
        if optimizer2.measure:
            records = [(n, vec) for (n,_),vec in zip(optimizer2.rows,
                       torch.stack([v for _,v in optimizer2.rows]).tolist())]
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(records, gathered, dst=0)
            if rank == 0:
                fields = ["grad_norm","weight_pre","weight_post","q_norm","w_dot_q","alignment","angle_radians","decay",
                          "grad_weight_ratio","q_weight_ratio","b","exact_reference_decay","exact_discriminant",
                          "exact_root_valid","negative_decay_count","update_count","lambda_min","lambda_max"]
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
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()

if rank == 0:
    wall_seconds = time.perf_counter() - wall_start
    (args.output / "result.json").write_text(json.dumps(dict(
        mode=args.mode, seed=args.seed, peak_lr=args.peak_lr, start=start, step=args.stop,
        val_loss=val_loss.item(), training_seconds=training_time, wall_seconds=wall_seconds,
        gpu_hours=world*wall_seconds/3600, gpu_count=world, tokens=(args.stop-start)*batch_size,
        checkpoint=str(checkpoint), trainer_sha256=config["trainer_sha256"]), indent=2))
    wandb.finish()
