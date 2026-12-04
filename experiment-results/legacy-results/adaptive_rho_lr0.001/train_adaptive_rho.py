"""
train_leaky.py

modded-nanogpt's train_gpt_simple_muonh.py (track 3, MuonH record) with RETROACTIVE RESIDUAL
RETENTION added to MuonH. Each weight is W = R + C: R lives on the Hyperball sphere, C is a store.
A Hyperball step throws away the residual E = X - normalize(X) = c * R_new (one number c per matrix).
On the NEXT batch, the gradient decides how much of that residual to put into C:
    lam = clip(-ETA_H * cos(g, E), LAM_MIN, LAM_MAX),   C += lam * E
lam = 0 always is plain MuonH; lam = 1 always is plain Muon with no weight decay.
Env vars: MODE ("retro" as above, or "gain": same rule but W = s * R with one number s per matrix
and no stored snapshots), ETA_H, LAM_MIN, LAM_MAX, LAM_FIXED (skip the gradient rule, use this lam),
EMA_BETA (replace cos(g, E) by its running average with this decay, so lam stops flipping sign),
DATA_DIR, LOG_DIR, SEED, RUN_NAME.

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.

Differs from `train_gpt_simple.py` only in the init and the optimizer: the matrix-parameter
Muon update is replaced by MuonH (the same Newton-Schulz orthogonalised direction, applied
via a hyperball projection that preserves the Frobenius norm of every hidden 2D weight
matrix at every step), and the residual-side projections / mlp.fc are initialised with
per-module multipliers on the default Kaiming init so MuonH has non-zero matrices to operate
on from step 0.
"""

import os
import sys
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from pathlib import Path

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

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024):
    files = sorted(Path(os.environ.get("DATA_DIR", "data/fineweb10B")).glob(filename_pattern))
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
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

def scale_invariant_update_(param: Tensor, update: Tensor, lr: float, eps: float = 1e-10) -> None:
    """Hyperball-constrained step: take a Muon-orthogonalised update of size lr * ||param||,
    then renormalise back onto the Frobenius sphere of the parameter's initial radius. Preserves
    ||param|| exactly across training; the invariant lets us drop weight decay on hidden
    matrices entirely (the constraint already prevents norm growth)."""
    p_norm = param.norm()
    u_norm = update.norm()
    new_param = param - lr * update * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    param.copy_(new_param / new_norm * p_norm)

rho_lr = float(os.environ.get("RHO_LR", "0.001"))  # how fast rho moves: rho += rho_lr * cos(this hypergradient, last one)
rho_max = float(os.environ.get("RHO_MAX", "1"))    # rho is kept in [0, rho_max]
rho_fixed = float(os.environ["RHO_FIXED"]) if "RHO_FIXED" in os.environ else None  # constant rho (Jeffrey's recipe); 0 = plain MuonH
leak_start = int(os.environ.get("LEAK_START", "0"))  # rho is held at 0 before this step

# Leaky Hyperball (Jeffrey's transfer) with a per-matrix leak size rho that sets itself.
# W = R + C is the weight the model uses; R stays on the sphere of radius r, C is unconstrained.
# Each step moves dR = -rho * b * (hypergradient scaled to length 1) from C into R, where b is the
# length of the plain MuonH step and the hypergradient is d(this batch's loss) / d(last step's dR).
# Per-matrix measurements:
#   rho          leak size, as a fraction of the plain MuonH step
#   cos_hh       cosine between this step's hypergradient and the last one (>0 = last transfer was too small)
#   abs_cos_hh   the same cosine with its sign dropped (large while cos_hh is near 0 = the sign keeps flipping)
#   abs_cos_hgR  how much of the hypergradient points along R (1 = it only asks for a length change)
#   hg_rel       ||hypergradient|| / ||gradient||
#   W_norm       ||W|| / r
#   C_norm       ||C|| / r
#   dphi         angle (radians) that W turned this step: the effective angular learning rate
STAT_NAMES = ["rho", "cos_hh", "abs_cos_hh", "abs_cos_hgR", "hg_rel", "W_norm", "C_norm", "dphi"]

class MuonH(torch.optim.Optimizer):
    """MuonH: same Newton-Schulz orthogonalised direction as Muon, applied via a Frobenius-
    norm-preserving hyperball projection. Used here for ALL hidden 2D weight matrices —
    q, k, v, mlp.fc, attn.proj, mlp.proj — under non-zero (Kaiming-derived) init."""
    def __init__(self, params, lr=0.014, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu)
        super().__init__(params, defaults)
        # running sums of STAT_NAMES, one row per matrix (same order as the sorted params)
        self.stats = torch.zeros(len(params), len(STAT_NAMES), device=params[0].device)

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
                        state["R"] = p.clone()            # the part kept on the sphere; p itself holds W = R + C
                        state["Y_hat"] = p / p.norm()     # direction of normalize(R + dR) from the last step
                        state["a"] = p.new_ones(())       # product of the last step's two rescale factors
                        state["d"] = torch.zeros_like(p)  # last step's hypergradient, scaled to length 1
                        state["rho"] = p.new_zeros(())
                    g, R = p.grad, state["R"]
                    r = R.norm()
                    W_old = p.clone()  # only for the dphi measurement

                    # 1) hypergradient: how this batch's loss would have changed with a different LAST transfer dR.
                    #    W = normalize(normalize(R_prev + dR) - step) + (C_prev - dR), differentiated by hand:
                    #    hg = a * P_Y(P_R(g)) - g, where P_M removes the part of a matrix that points along M.
                    R_hat, Y_hat, a = R / r, state["Y_hat"], state["a"]
                    g_R = (g * R_hat).sum()
                    hg = (a - 1) * g - a * (g_R * R_hat + ((g - g_R * R_hat) * Y_hat).sum() * Y_hat)
                    hg_norm, g_norm = hg.norm(), g.norm()
                    d = hg / hg_norm
                    cos_hh = (d * state["d"]).sum()

                    # 2) rho: if the new hypergradient agrees with the last one, the last transfer was too small
                    if rho_fixed is None:
                        state["rho"] = (state["rho"] + rho_lr * cos_hh * group["leak_on"]).clamp(0, rho_max)
                    rho = state["rho"] if rho_fixed is None else p.new_tensor(rho_fixed) * group["leak_on"]

                    # 3) the MuonH step, and the length b it would move R with no transfer
                    update = muon_update(g, state["momentum"], mu=group["mu"])  # overwrites g in place
                    step = group["lr"] * r * update.float() / update.float().norm()
                    plain = R - step
                    b = (R - plain * (r / plain.norm())).norm()

                    # 4) move dR from C into R, then take the MuonH step on R; only R is rescaled
                    dR = -rho * b * d
                    S = R + dR
                    Y = S * (r / S.norm())
                    X = Y - step
                    Q = X * (r / X.norm())
                    p.add_(Q - R - dR)  # W = R + C: R becomes Q, C loses dR
                    state["R"], state["Y_hat"], state["a"], state["d"] = Q, Y / r, (r / S.norm()) * (r / X.norm()), d

                    p_norm = p.norm()
                    self.stats[base_i + rank] += torch.stack([rho, cos_hh, cos_hh.abs(), (d * R_hat).sum().abs(), hg_norm / g_norm,
                                                              p_norm / r, (p - Q).norm() / r,
                                                              (p / p_norm - W_old / W_old.norm()).norm()])
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
log_dir = os.environ.get("LOG_DIR", "logs")
if dist.get_rank() == 0:
    import wandb
    os.makedirs(log_dir, exist_ok=True)
    run_id = uuid.uuid4()
    logfile = f"{log_dir}/{run_id}.txt"
    print(logfile)
    wandb.init(project="leaky-hyperball", name=os.environ.get("RUN_NAME", "leaky"), dir=log_dir)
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
val_inputs, val_targets = next(distributed_data_generator("fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
for name, p in model.blocks.named_parameters():
    if p.ndim == 2:
        p.kind = name.split(".", 1)[1].removesuffix(".weight")  # "0.attn.q.weight" -> "attn.q"
model.compile(dynamic=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for trial in range(num_trials):
    seed = int(os.environ.get("SEED", "0")) + trial
    torch.manual_seed(seed)
    print0(f"seed:{seed} rho_lr:{rho_lr} rho_max:{rho_max} rho_fixed:{rho_fixed} leak_start:{leak_start}", console=True)


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss
    train_steps = 3325

    # initialize model parameters. Per-module multipliers on the default nn.Linear Kaiming-uniform
    # init (std = 1/sqrt(3*fan_in), so ~0.0208 for fan_in=768 and ~0.0104 for fan_in=3072):
    #   - attn.proj.weight (fan_in=768):  default × 1.25 → std ≈ 0.026
    #   - mlp.proj.weight  (fan_in=3072): default × 3.0  → std ≈ 0.031
    #   - mlp.fc.weight    (fan_in=768):  default × 1.5  → std ≈ 0.031
    # qkv weights keep their default init. The vocab head (proj.weight) and all "proj" biases are
    # zeroed so initial logits are 0.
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
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.3),
                        dict(params=[model.proj.weight], lr=1/320),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.01)],
                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0, fused=True)
    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=0.018)
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    for group in optimizer1.param_groups:
        group["cooldown_frac"] = 0.4
    for group in optimizer2.param_groups:
        group["cooldown_frac"] = 1.0

    # learning rate schedule: stable then decay. The h (MuonH) groups use full linear cooldown
    # over the entire run (cooldown_frac=1.0); the aux (AdamW) group uses a shorter cooldown
    # (cooldown_frac=0.4) to keep the embed/head learning longer before tapering.
    def set_hparams(step):
        progress = step / train_steps
        assert 0 <= progress < 1
        for opt in optimizers:
            for group in opt.param_groups:
                if progress < 1 - group["cooldown_frac"]:
                    eta = 1.0
                else:
                    eta = (1 - progress) / group["cooldown_frac"]
                group["lr"] = group["initial_lr"] * eta


    ########################################
    #        Training and Validation       #
    ########################################

    muon_params = optimizer2.param_groups[0]["params"]
    kinds = sorted(set(p.kind for p in muon_params))
    history = []  # one [num_matrices, len(STAT_NAMES)] tensor of window means per 25 steps
    train_loader = distributed_data_generator("fineweb_train_*.bin", batch_size)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    # start the clock
    training_time = 0
    last_val_step = 0
    dist.barrier()
    t0 = time.perf_counter()
    for step in range(train_steps + 1):

        # --------------- VALIDATION SECTION -----------------
        if step == train_steps or step % 125 == 0:
            # stop the clock
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > 0 else float("nan")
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
            # mean RMSNorm gain per block input: the volume knobs the model can already turn
            gain1 = torch.stack([b.norm1.gains.mean() for b in model.blocks]).mean().item()
            gain2 = torch.stack([b.norm2.gains.mean() for b in model.blocks]).mean().item()
            print0(f"step:{step} gains norm1:{gain1:.4f} norm2:{gain2:.4f}", console=True)
            if dist.get_rank() == 0:
                wandb.log(dict(objective=val_loss.item(), val_loss=val_loss.item(), gain1=gain1, gain2=gain2), step=step)
                if history:
                    torch.save(dict(stats=torch.stack(history), kinds=[p.kind for p in muon_params],
                                    names=STAT_NAMES), f"{log_dir}/{run_id}_meas.pt")
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps:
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
        set_hparams(step)
        for group in optimizer2.param_groups:
            group["leak_on"] = step >= max(leak_start, 1)  # step 0 has no previous transfer to judge
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)
        # every 25 steps: report the measurements, averaged over those steps and over the 12 layers
        if (step + 1) % 25 == 0:
            dist.all_reduce(optimizer2.stats, op=dist.ReduceOp.SUM)  # each matrix is measured on one rank
            window = optimizer2.stats / 25
            history.append(window.cpu())
            for kind in kinds:
                rows = window[[i for i, p in enumerate(muon_params) if p.kind == kind]]
                means = dict(zip(STAT_NAMES, rows.mean(0).tolist()))
                print0(f"step:{step+1} meas {kind} " + " ".join(f"{k}:{v:.3e}" for k, v in means.items()), console=True)
                if dist.get_rank() == 0:
                    wandb.log({f"{kind}/{k}": v for k, v in means.items()}, step=step + 1)
            optimizer2.stats.zero_()
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
