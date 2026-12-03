"""
train_gpt_simple_muonh.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.

Seed-zero input-only spike-capped MuonH with normalized matrix updates and configurable covariance cadence.
"""

import os
import sys
import hashlib
import json
import math
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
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

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024, skip_batches=0):
    files = sorted(Path.cwd().glob(filename_pattern))
    assert batch_size % dist.get_world_size() == 0
    local_batch_size = batch_size // dist.get_world_size()
    file_iter = iter(files)
    tokens, pos = _load_data_shard(next(file_iter)), 0
    while skip_batches:
        available = (len(tokens) - 2) // batch_size
        if skip_batches <= available:
            pos = skip_batches * batch_size
            break
        skip_batches -= available
        tokens = _load_data_shard(next(file_iter))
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
        if collect and hasattr(self.weight, "owner"):
            collect_covariance(self.weight, x)
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))


@torch.no_grad()
def collect_covariance(weight, inputs):
    x = inputs.flatten(0, -2).float()
    energy = F.linear(x, weight.float()).square().sum(-1)
    mean_energy = energy.mean()
    dist.all_reduce(mean_energy, op=dist.ReduceOp.AVG)
    floor = (1e-6 * mean_energy).clamp_min(1e-12)
    weighted = x * energy.clamp_min(floor).rsqrt().unsqueeze(-1)
    current = weighted.T @ weighted / (len(x) * dist.get_world_size())
    dist.reduce(current, dst=weight.owner)
    if dist.get_rank() == weight.owner:
        weight.current_cov = current


def tensor_hash(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data).hexdigest()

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
def muon_update(grad, momentum, inner, outer, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update @ inner)
    if outer is not None:
        update = update.float() @ outer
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

class MuonH(torch.optim.Optimizer):
    """MuonH: same Newton-Schulz orthogonalised direction as Muon, applied via a Frobenius-
    norm-preserving hyperball projection. Used here for ALL hidden 2D weight matrices —
    q, k, v, mlp.fc, attn.proj, mlp.proj — under non-zero (Kaiming-derived) init."""
    def __init__(self, params, lr=0.014, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu)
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
                    if refresh:
                        current = p.current_cov
                        del p.current_cov
                        if "cov" in state:
                            state["cov"].lerp_(current, 0.05)
                        else:
                            state["cov"] = current
                        cov = state["cov"]
                        average = cov.diagonal().mean()
                        values, vectors = torch.linalg.eigh(cov)
                        # With all-zero covariance every direction gets unit gain.
                        relative = values / torch.where(average > 0, average, 1.0)
                        gains = relative.clamp_min(1.0).rsqrt()
                        state["inner"] = (vectors * gains) @ vectors.T
                        state["outer"] = ((vectors * gains.sqrt()) @ vectors.T
                                          if arm == "inner-outer" else None)
                        probe = vectors[:, [len(gains) // 2, -1]].contiguous()
                        smallest, largest = values[0].item(), values[-1].item()
                        resolution = torch.finfo(values.dtype).eps * largest * len(values)
                        condition = largest / smallest if smallest > 0 else None
                        spectra.append([p.label, smallest, largest, condition, smallest <= resolution])
                    update = muon_update(p.grad, state["momentum"], state["inner"],
                                         state["outer"], mu=group["mu"])
                    before = p.clone()
                    scale_invariant_update_(p, update, group["lr"])
                    delta = p - before
                    step_norms.append(torch.stack([update.float().norm(), delta.norm(), p.norm()]))
                    matrix_names.append(p.label)
                    if refresh:
                        output_shift = (delta @ probe).norm(dim=0)
                        metrics = torch.stack([(relative > 1).float().mean(), gains.min(),
                                               relative.max(), update.float().norm(), delta.norm(),
                                               *output_shift]).tolist()
                        geometry.append([p.label, *metrics])
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
torch.manual_seed(0)
collect = False
arm = sys.argv[1]
assert arm in ("inner", "inner-outer")
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
assert arm == "inner" and len(sys.argv) in (3, 4, 5)
refresh_every = int(sys.argv[2])
assert refresh_every in (5, 15, 25)
peak_lr = float(sys.argv[3]) if len(sys.argv) >= 4 else 0.018
start_step = 0
out = Path(sys.argv[4]) if len(sys.argv) >= 5 else Path(f"lr_{peak_lr:g}")
reference = {int(k): v for k, v in json.loads(Path("tuned-muon-seed0.json").read_text()).items()}
if dist.get_rank() == 0:
    out.mkdir(parents=True, exist_ok=False)
    logfile = out / "trainer.log"
    print(logfile)
dist.barrier()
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
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)


num_trials = 1

for _ in range(num_trials):


    ########################################
    #       Init & Optim Hyperparams       #
    ########################################

    # we want to minimize this while still reaching 3.28 val loss
    train_steps = 3250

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
    # aux AdamW hyperparameters grafted from the tuned baseline in
    # https://github.com/KellerJordan/modded-nanogpt/pull/323 (embed 0.3->0.7,
    # head 1/320->0.004, scalars 0.01->0.015, weight_decay 0->0.001)
    # per-module aux lr tuning around x1.3 center: head_hi (others at x1.3)
    optimizer1 = AdamW([dict(params=[model.embed.weight], lr=0.910),
                        dict(params=[model.proj.weight], lr=0.0064),
                        dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.0195)],
                       betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001, fused=True)
    optimizer2 = MuonH([p for p in model.blocks.parameters() if p.ndim == 2], lr=peak_lr)
    for index, p in enumerate(optimizer2.param_groups[0]["params"]):
        p.owner = index % dist.get_world_size()
    for name, p in model.named_parameters():
        p.label = name
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups
               for p in group["params"]) == set(model.parameters())
    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    for group in optimizer1.param_groups:
        group["cooldown_frac"] = 0.85  # aux cooldown sweep (PR #323 baseline uses 0.7)
    for group in optimizer2.param_groups:
        group["cooldown_frac"] = 1.0

    # learning rate schedule: stable then decay. The h (MuonH) groups use full linear cooldown
    # over the entire run (cooldown_frac=1.0); the aux (AdamW) group uses the tuned baseline's
    # cooldown_frac=0.7, matching the schedule under which the PR #323 aux lrs were tuned.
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

    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size,
                                              skip_batches=start_step)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    if dist.get_rank() == 0:
        (out / "initial.json").write_text(json.dumps(
            {n: tensor_hash(p) for n, p in model.named_parameters()}))
        (out / "config.json").write_text(json.dumps(dict(
            arm=arm, seed=0, steps=train_steps, peak_lr=peak_lr, matrix_cooldown=1.0,
            adam_rates=[g["initial_lr"] for g in optimizer1.param_groups],
            adam_cooldown=.85, adam_decay=.001, adam_betas=[.8,.95], adam_eps=1e-10,
            refresh_every=refresh_every, fraction=1/8, cov_ema=.95, covariance_tokens=batch_size//8,
            batch_tokens=batch_size, validation_tokens=val_tokens, world=dist.get_world_size(),
            gain_threshold=1, outer_exponent=.5 if arm == "inner-outer" else None,
            update_normalization=True, weight_projection="pre_update_frobenius_norm",
            norm_fields=["proposal_norm","delta_norm","weight_norm_after"],
            spectrum_fields=["matrix","min_eigenvalue","max_eigenvalue","raw_condition_or_null",
                             "unresolved_at_dimension_times_fp32_epsilon"],
            stop_rule=dict(validation_every=125, rise_from_best=0.20, gap_vs_tuned_muon=0.40,
                           stop_on_nonfinite_loss=True),
            geometry_fields=["matrix","fraction_braked","min_gain","max_relative_variance",
                             "proposal_norm","delta_norm","median_pc_output_shift","top_pc_output_shift"])))
    rank = dist.get_rank()
    sample_digest = hashlib.sha256()
    refresh_count = 0
    # start the clock
    training_time = 0
    best = float("inf")
    stop_reason = "completed"
    assert set(range(0, train_steps + 1, 125)) <= reference.keys()
    last_val_step = start_step
    dist.barrier()
    t0 = time.perf_counter()
    for step in range(start_step, train_steps + 1):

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
            val = val_loss.item()
            if not math.isfinite(val):
                stop_reason = "nonfinite_validation_loss"
            elif val >= best + 0.20:
                stop_reason = "validation_rise_ge_0.20"
            elif val > reference[step] + 0.40:
                stop_reason = "validation_gap_gt_0.40"
            previous_best = best if math.isfinite(best) else None
            if math.isfinite(val):
                best = min(best, val)
            if rank == 0:
                with (out / "validation.jsonl").open("a") as f:
                    print(json.dumps(dict(step=step, loss=val if math.isfinite(val) else None,
                                          tuned_muon=reference[step], previous_best=previous_best,
                                          stop_reason=stop_reason if stop_reason != "completed" else None),
                                     allow_nan=False), file=f)
            print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
                   + f" step_avg:{1000*step_avg:.2f}ms", console=True)
            model.train()
            # start the clock again
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps or stop_reason != "completed":
            break

        # --------------- TRAINING SECTION -----------------
        inputs, targets = next(train_loader)
        if step == 0:
            (out / f"data-rank{rank}.json").write_text(json.dumps(
                [tensor_hash(t) for t in (inputs, targets, val_inputs, val_targets)]))
        refresh = step % refresh_every == 0
        if refresh:
            refresh_count += 1
            rng = torch.Generator().manual_seed(91237 + step * dist.get_world_size() + rank)
            ids = torch.randperm(len(inputs), generator=rng)[:len(inputs)//8]
            assert len(ids) * inputs.shape[1] * dist.get_world_size() == batch_size // 8
            sample_digest.update(ids.numpy().tobytes())
            ids = ids.to(device)
            spectra = []
            geometry = []
            collect = True
            with torch.no_grad():
                model.forward(inputs.index_select(0, ids), targets.index_select(0, ids))
            collect = False
        # accumulate across microbatches in case we are running with fewer than 8 gpus
        assert len(inputs) % mbs == 0
        batch_loss = torch.zeros((), device=device)
        for i in range(len(inputs) // mbs):
            micro_loss = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])
            batch_loss += micro_loss.detach()
            micro_loss.backward()
        dist.all_reduce(batch_loss)
        if not torch.isfinite(batch_loss).item():
            stop_reason = "nonfinite_training_loss"
            break
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        # set optimization hyperparameters and take a step
        matrix_names, step_norms = [], []
        set_hparams(step)
        for opt in optimizers:
            opt.step()
        with (out / f"norms-rank{rank}.jsonl").open("a") as f:
            f.write(json.dumps(dict(update=step+1, lr=optimizer2.param_groups[0]["lr"],
                                    matrices=dict(zip(matrix_names, torch.stack(step_norms).tolist())))) + "\n")
        if refresh:
            with (out / f"spectrum-rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(dict(update=step+1, matrices=spectra), allow_nan=False) + "\n")
            with (out / f"geometry-rank{rank}.jsonl").open("a") as f:
                print(json.dumps(dict(update=step+1, sample_digest=sample_digest.hexdigest(),
                                      matrices=geometry), allow_nan=False), file=f)
        model.zero_grad(set_to_none=True)
        approx_training_time = training_time + (time.perf_counter() - t0)
        print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
               + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

    if stop_reason == "completed":
        assert step == train_steps and refresh_count == len(range(0, train_steps, refresh_every))
    if rank == 0:
        (out / "result.json").write_text(json.dumps(dict(step=step, loss=val if math.isfinite(val) else None, last_validation_step=last_val_step, stop_reason=stop_reason,
            refresh_count=refresh_count, tokens=step*batch_size, training_seconds=training_time)))
dist.destroy_process_group()
