"""
train_delta.py

modded-nanogpt's train_gpt_simple.py (track 3, tuned Muon + aux AdamW baseline) with a DELTA-RULE
MOMENTUM BUFFER swapped in for Muon's momentum from step DELTA_START onwards. Before that step the
run is plain Muon, unchanged. Weight decay and the aux AdamW are untouched throughout.

Phi is the buffer, G the gradient of one weight matrix (rows = outputs, columns = inputs), and
Sigma = Xhat^T Xhat / N the tally of which directions that layer's inputs point in this step
(Xhat = the inputs with every row scaled to length 1, so Sigma's eigenvalues sum to 1).

MODE=outer (Muon applied last):
    Phi  = mu*Phi + (1-mu)*G - ALPHA * Phi @ Sigma
    step = msign(nesterov blend of G and Phi)            ALPHA=0 is exactly plain Muon
MODE=inner (Muon applied to each gradient as it goes in):
    O    = msign(G)
    Phi  = mu*Phi + (1-mu)*O - ALPHA * Phi @ Sigma
    step = (nesterov blend of O and Phi), rescaled to the size a Muon step has
    At step DELTA_START the Muon momentum M is converted once: Phi = msign(M).

Every 25 steps, per kind of matrix (see STAT_NAMES / SNAP_NAMES): weight norm, update norm, cosine
between consecutive updates, and how far the update moves the layer's outputs.

Env vars: MODE, ALPHA, DELTA_START, DATA_DIR, LOG_DIR, SEED, RUN_NAME.

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.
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


# Called from the forward pass on the steps that need it. Adds this microbatch's input tally to the
# layer's buffers: sigma uses length-1 rows (for the delta rule), sigma_raw the inputs as they are
# (for measuring how far the outputs move).
want_sigma = want_raw = False

def tally(x, sigma, sigma_raw):
    with torch.no_grad():
        x = x.detach().flatten(0, -2).float()
        if want_raw:
            sigma_raw.add_(x.T @ x, alpha=1 / x.size(0))
        if want_sigma:
            x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            sigma.add_(x.T @ x, alpha=1 / x.size(0))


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
        for name, d in (("qkv", dim), ("proj", hdim)):  # q, k and v read the same input, so they share
            self.register_buffer(f"{name}_sigma", torch.zeros(d, d), persistent=False)
            self.register_buffer(f"{name}_sigma_raw", torch.zeros(d, d), persistent=False)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        if want_sigma or want_raw:
            tally(x, self.qkv_sigma, self.qkv_sigma_raw)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        if want_sigma or want_raw:
            tally(y, self.proj_sigma, self.proj_sigma_raw)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        for name, d in (("fc", dim), ("proj", hdim)):
            self.register_buffer(f"{name}_sigma", torch.zeros(d, d), persistent=False)
            self.register_buffer(f"{name}_sigma_raw", torch.zeros(d, d), persistent=False)

    def forward(self, x: Tensor):
        if want_sigma or want_raw:
            tally(x, self.fc_sigma, self.fc_sigma_raw)
        x = self.fc(x)
        x = x.relu().square()
        if want_sigma or want_raw:
            tally(x, self.proj_sigma, self.proj_sigma_raw)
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

mode = os.environ.get("MODE", "outer")
alpha = float(os.environ.get("ALPHA", "0.5"))
delta_start = int(os.environ.get("DELTA_START", "800"))
assert mode in ("outer", "inner")

@torch.compile
def delta_update(grad, buf, sigma, mu, alpha, inner):
    new = zeropower_via_newtonschulz5(grad).float() if inner else grad
    corr = buf @ sigma  # what the buffer already says about the inputs seen this step
    buf.mul_(mu).add_(new, alpha=1 - mu).sub_(corr, alpha=alpha)
    update = new.lerp(buf, mu)  # the same nesterov blend muon_update uses
    if inner:
        update = update * (grad.size(-2)**0.5 / update.norm())  # a Muon step has Frobenius norm sqrt(rows)
    else:
        update = zeropower_via_newtonschulz5(update)
        update = update * max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

# Per-matrix measurements.
# Averaged over each 25-step window:
#   w_norm  Frobenius norm of the weight
#   u_norm  Frobenius norm of the step taken (lr * update, weight decay not included)
#   u_cos   cosine between this step's update and the previous step's
# Taken on the last step of each window (needs the raw input tally):
#   dy      root-mean-square (over tokens) L2 distance the step moves the layer's outputs, inputs held fixed
#   y_norm  root-mean-square (over tokens) L2 norm of the layer's outputs, bias not included
STAT_NAMES = ["w_norm", "u_norm", "u_cos"]
SNAP_NAMES = ["dy", "y_norm"]

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)
        # one row per matrix (same order as the sorted params); each matrix is measured on one rank
        self.stats = torch.zeros(len(params), len(STAT_NAMES), device=params[0].device)
        self.snap = torch.zeros(len(params), len(SNAP_NAMES), device=params[0].device)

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
                        state["prev"] = torch.zeros_like(p)  # last step's update, for u_cos
                    if group["switch"] and mode == "inner":
                        state["momentum"].copy_(zeropower_via_newtonschulz5(state["momentum"]))
                    if group["delta_on"]:
                        update = delta_update(p.grad, state["momentum"], p.sigma, group["mu"], alpha, mode == "inner")
                    else:
                        update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    update = update.float()
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

                    u_cos = F.cosine_similarity(update.flatten(), state["prev"].flatten(), dim=0)
                    state["prev"].copy_(update)
                    self.stats[base_i + rank] += torch.stack([p.norm(), group["lr"] * update.norm(), u_cos])
                    if group["measure"]:  # ||X dW^T||^2 / N = trace(dW sigma_raw dW^T)
                        dy = group["lr"] * ((update @ p.sigma_raw) * update).sum().clamp_min(0).sqrt()
                        self.snap[base_i + rank] = torch.stack([dy, ((p @ p.sigma_raw) * p).sum().clamp_min(0).sqrt()])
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
    wandb.init(project="delta-momentum", name=os.environ.get("RUN_NAME", "delta"), dir=log_dir)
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
# hang each layer's input tallies off its weight so the optimizer can reach them
sigmas = []  # (sigma, sigma_raw), one pair per distinct layer input
for block in model.blocks:
    a, m = block.attn, block.mlp
    for mods, sigma, sigma_raw in (((a.q, a.k, a.v), a.qkv_sigma, a.qkv_sigma_raw), ((a.proj,), a.proj_sigma, a.proj_sigma_raw),
                                   ((m.fc,), m.fc_sigma, m.fc_sigma_raw), ((m.proj,), m.proj_sigma, m.proj_sigma_raw)):
        sigmas.append((sigma, sigma_raw))
        for mod in mods:
            mod.weight.sigma, mod.weight.sigma_raw = sigma, sigma_raw
model.compile(dynamic=False)


num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1

for trial in range(num_trials):
    seed = int(os.environ.get("SEED", "0")) + trial
    torch.manual_seed(seed)
    print0(f"seed:{seed} mode:{mode} alpha:{alpha} delta_start:{delta_start}", console=True)


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss
    train_steps = 3250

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
                      lr=0.025, weight_decay=0.05)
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

    muon_params = optimizer2.param_groups[0]["params"]
    kinds = sorted(set(p.kind for p in muon_params))
    history = []  # one [num_matrices, len(STAT_NAMES + SNAP_NAMES)] tensor per 25 steps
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
        val_step_freq = 125 if step / train_steps < 0.9 else 25
        if step == train_steps or step % val_step_freq == 0:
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
            if dist.get_rank() == 0:
                wandb.log(dict(objective=val_loss.item(), val_loss=val_loss.item()), step=step)
                if history:
                    torch.save(dict(stats=torch.stack(history), kinds=[p.kind for p in muon_params],
                                    names=STAT_NAMES + SNAP_NAMES), f"{log_dir}/{run_id}_meas.pt")
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps:
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        delta_on = step >= delta_start
        want_sigma = delta_on and alpha > 0  # the delta rule needs the input tally on every step
        want_raw = (step + 1) % 25 == 0      # the dy measurement needs the raw one, once per window
        for sigma, sigma_raw in sigmas:
            if want_sigma:
                sigma.zero_()
            if want_raw:
                sigma_raw.zero_()
        # accumulate across microbatches in case we are running with fewer than 8 gpus
        assert len(inputs) % mbs == 0
        for i in range(len(inputs) // mbs):
            model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs]).backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        for sigma, sigma_raw in sigmas:  # average the tallies over microbatches and over ranks
            for s_, used in ((sigma, want_sigma), (sigma_raw, want_raw)):
                if used:
                    s_.div_(len(inputs) // mbs)
                    dist.all_reduce(s_, op=dist.ReduceOp.AVG)
        if want_sigma:  # rows have length 1, so the tally's diagonal must sum to 1; fails if the tally did not run
            assert abs(sigmas[0][0].trace().item() - 1) < 1e-3
        want_sigma = want_raw = False  # off again before the next validation pass
        set_hparams(step)
        for group in optimizer2.param_groups:
            group["delta_on"], group["switch"], group["measure"] = delta_on, step == delta_start, (step + 1) % 25 == 0
        for opt in optimizers:
            opt.step()
        model.zero_grad(set_to_none=True)
        # every 25 steps: report the measurements, averaged over the 12 layers
        if (step + 1) % 25 == 0:
            dist.all_reduce(optimizer2.stats, op=dist.ReduceOp.SUM)  # each matrix is measured on one rank
            dist.all_reduce(optimizer2.snap, op=dist.ReduceOp.SUM)
            window = torch.cat([optimizer2.stats / 25, optimizer2.snap], dim=1)
            history.append(window.cpu())
            for kind in kinds:
                rows = window[[i for i, p in enumerate(muon_params) if p.kind == kind]]
                means = dict(zip(STAT_NAMES + SNAP_NAMES, rows.mean(0).tolist()))
                print0(f"step:{step+1} meas {kind} " + " ".join(f"{k}:{v:.3e}" for k, v in means.items()), console=True)
                if dist.get_rank() == 0:
                    wandb.log({f"{kind}/{k}": v for k, v in means.items()}, step=step + 1)
            optimizer2.stats.zero_()
            optimizer2.snap.zero_()
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

dist.destroy_process_group()
