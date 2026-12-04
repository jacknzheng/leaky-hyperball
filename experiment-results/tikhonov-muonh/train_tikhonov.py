"""
train_tikhonov.py

Controlled replacement of the spike-capped clipping gain rule in normalized inner-only MuonH
with Newton-Muon's heavy Tikhonov regularization: (K + (gamma * tr(K)/d + eps) * I)^{-p},
for p = 0.5 (inverse square root) and p = 1.0 (full inverse), with default gamma = 0.2.

Matches experiment-results/spike-capped-muonh/normalized-input-refresh-ablation/train.py
on architecture, initialization, data, seed 0, LR schedules, weighted 1/8-batch covariance,
0.95 EMA, refresh cadence, inner-only msign(M B), hyperball projection, and stop rules.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

with open(sys.argv[0]) as f:
    code = f.read()

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import qualia
except ImportError:
    qualia = None


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2])
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy())
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens


def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024, skip_batches=0):
    files = sorted(Path.cwd().glob(filename_pattern))
    assert len(files) > 0, f"No files matched pattern: {filename_pattern} in {Path.cwd()}"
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
#       Preconditioner Gain Rule       #
########################################

def compute_preconditioner_gains(
    values: Tensor,
    average: Tensor,
    mode: str,
    gamma: float = 0.2,
    eps: float = 1e-8,
):
    """Compute spectral gains for inner preconditioner B = Q diag(gains) Q^T.

    Because zeropower_via_newtonschulz5 normalizes its input by Frobenius norm,
    scaling B by any positive scalar is invariant. Working in relative eigenvalue
    units v_i = lambda_i / mean_eig keeps gains O(1) for clean bfloat16 precision:
      - spike_capped:      g_i = max(v_i, 1.0)^{-1/2}
      - tikhonov_inv_sqrt: g_i = (max(v_i, 0) + gamma + eps / mean_eig)^{-1/2}
                           proportional to (K + (gamma * mean_eig + eps) I)^{-1/2}
      - tikhonov_inv:      g_i = (max(v_i, 0) + gamma + eps / mean_eig)^{-1}
                           proportional to (K + (gamma * mean_eig + eps) I)^{-1}
    When average <= 0 (all-zero covariance), every direction gets unit gain.
    """
    ones = torch.ones_like(average)
    safe_avg = torch.where(average > 0, average, ones)
    relative = values / safe_avg
    if mode == "spike_capped":
        gains = relative.clamp_min(1.0).rsqrt()
    elif mode == "spike_capped_inv":
        gains = relative.clamp_min(1.0).reciprocal()
    elif mode == "tikhonov_inv_sqrt":
        ridge_rel = gamma + eps / safe_avg
        gains = torch.where(
            average > 0,
            (relative.clamp_min(0.0) + ridge_rel).rsqrt(),
            torch.ones_like(relative),
        )
    elif mode == "tikhonov_inv":
        ridge_rel = gamma + eps / safe_avg
        gains = torch.where(
            average > 0,
            (relative.clamp_min(0.0) + ridge_rel).reciprocal(),
            torch.ones_like(relative),
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return relative, gains


########################################
#             Architecture             #
########################################

collect = False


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
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim // 4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim // 4)]))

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
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            scale=0.12, is_causal=True,
        ).transpose(1, 2)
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
        logits = 15 * logits * (logits.square() + 15 ** 2).rsqrt()
        return F.cross_entropy(logits.view(targets.numel(), -1), targets.view(-1), reduction="sum")


########################################
#              Optimizer               #
########################################

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


@torch.compile
def muon_update(grad, momentum, inner, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update @ inner)
    update *= max(1, grad.size(-2) / grad.size(-1)) ** 0.5
    return update


def scale_invariant_update_(param: Tensor, update: Tensor, lr: float, eps: float = 1e-10) -> None:
    p_norm = param.norm()
    u_norm = update.norm()
    new_param = param - lr * update * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    param.copy_(new_param / new_norm * p_norm)


class MuonH(torch.optim.Optimizer):
    def __init__(self, params, lr=0.018, mu=0.95, mode="tikhonov_inv_sqrt", gamma=0.2, ridge_eps=1e-8):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu)
        self.mode = mode
        self.gamma = gamma
        self.ridge_eps = ridge_eps
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, refresh: bool, spectra: list, geometry: list, step_norms: list, matrix_names: list):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            pad_n = (world_size - len(params) % world_size) % world_size
            params_pad = params + [torch.empty_like(params[-1])] * pad_n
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
                        relative, gains = compute_preconditioner_gains(
                            values, average, mode=self.mode, gamma=self.gamma, eps=self.ridge_eps
                        )
                        state["inner"] = (vectors * gains) @ vectors.T
                        probe = vectors[:, [len(gains) // 2, -1]].contiguous()
                        smallest, largest = values[0].item(), values[-1].item()
                        resolution = torch.finfo(values.dtype).eps * largest * len(values)
                        condition = largest / smallest if smallest > 0 else None
                        spectra.append([p.label, smallest, largest, condition, smallest <= resolution])
                    update = muon_update(p.grad, state["momentum"], state["inner"], mu=group["mu"])
                    before = p.clone()
                    scale_invariant_update_(p, update, group["lr"])
                    delta = p - before
                    step_norms.append(torch.stack([update.float().norm(), delta.norm(), p.norm()]))
                    matrix_names.append(p.label)
                    if refresh:
                        output_shift = (delta @ probe).norm(dim=0)
                        g_min = gains.min()
                        g_max = gains.max()
                        metrics = torch.stack([
                            (relative > 1).float().mean(),
                            g_min,
                            g_max,
                            g_max / g_min.clamp_min(1e-12),
                            relative.max(),
                            update.float().norm(),
                            delta.norm(),
                            *output_shift,
                        ]).tolist()
                        geometry.append([p.label, *metrics])
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


########################################
#          Qualia Live Tables          #
########################################

class LiveTableLogger:
    def __init__(self, enabled: bool):
        self.enabled = enabled and (qualia is not None)
        self.loop = None
        self.val_tbl = None
        self.diag_tbl = None
        self.summary_tbl = None
        if self.enabled:
            ids_path = Path("experiment-results/tikhonov-muonh/table_ids.json")
            if ids_path.exists():
                tids = json.loads(ids_path.read_text())
                self.loop = asyncio.new_event_loop()
                self.val_tbl = qualia.table(table_id=tids["val_table_id"])
                self.diag_tbl = qualia.table(table_id=tids["diag_table_id"])
                self.summary_tbl = qualia.table(table_id=tids["summary_table_id"])
            else:
                self.enabled = False

    def write(self, tbl, record: dict, row_id: str):
        if not self.enabled or tbl is None:
            return
        try:
            self.loop.run_until_complete(tbl.write([record], row_ids=[row_id]))
            self.loop.run_until_complete(tbl.flush())
        except Exception as exc:
            print(f"[qualia-table-warn] {row_id}: {exc}", file=sys.stderr, flush=True)

    def close(self):
        if not self.enabled or self.loop is None:
            return
        for tbl in (self.val_tbl, self.diag_tbl, self.summary_tbl):
            try:
                self.loop.run_until_complete(tbl.flush())
            except Exception as exc:
                print(f"[qualia-table-flush-warn] {exc}", file=sys.stderr, flush=True)
        self.loop.close()


########################################
#                 Main                 #
########################################

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["tikhonov_inv_sqrt", "tikhonov_inv", "spike_capped", "spike_capped_inv"],
        required=True,
    )
    parser.add_argument("--gamma", type=float, default=0.2)
    parser.add_argument("--ridge-eps", type=float, default=1e-8)
    parser.add_argument("--refresh-every", type=int, default=15)
    parser.add_argument("--steps", type=int, default=3250)
    parser.add_argument("--val-every", type=int, default=125)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--no-qualia-tables", action="store_true")
    return parser.parse_args()


def load_reference_curves():
    root = Path.cwd()
    tuned_muon = {
        int(k): float(v)
        for k, v in json.loads(
            (root / "experiment-results/spike-capped-muonh/normalized-input-refresh-ablation/tuned-muon-seed0.json").read_text()
        ).items()
    }
    clip15 = {}
    with (root / "experiment-results/spike-capped-muonh/input-only-full/validation-comparison.csv").open() as f:
        header = f.readline().strip().split(",")
        idx_step = header.index("step")
        idx_in = header.index("input_only")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) > idx_in and parts[idx_in]:
                clip15[int(parts[idx_step])] = float(parts[idx_in])
    vanilla_muonh = {}
    with (root / "experiment-results/spike-capped-muonh/vanilla-tuned-seed0/validation.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            vanilla_muonh[int(rec["step"])] = float(rec["val_loss"])
    return tuned_muon, clip15, vanilla_muonh


def main():
    global collect
    args = parse_args()

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.manual_seed(0)
    collect = False

    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert 8 % world_size == 0

    out = Path(args.out_dir)
    tuned_muon_ref, clip15_ref, vanilla_ref = load_reference_curves()

    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        logfile = out / "trainer.log"
        print(f"Logging to {logfile}", flush=True)
    dist.barrier()

    def print0(s, console=False, log=True):
        if rank == 0:
            if console:
                print(s, flush=True)
            if log:
                with open(logfile, "a") as f:
                    print(s, file=f)

    print0(code)
    print0("=" * 100)
    print0(
        f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}"
        f" on {torch.cuda.get_device_name(device)} with world_size {world_size}"
    )
    print0(f"Args: {vars(args)}")
    print0("=" * 100)

    val_tokens = 20 * 524288
    batch_size = 8 * 64 * 1024
    mbs = 64
    val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

    model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
    model.compile(dynamic=False)

    train_steps = args.steps
    for name, p in model.named_parameters():
        w = p.data
        if name.endswith("weight"):
            if "embed" in name:
                w.normal_()
            else:
                w.normal_(std=0.33 ** 0.5 / w.size(-1) ** 0.5)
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

    optimizer1 = AdamW(
        [
            dict(params=[model.embed.weight], lr=0.910),
            dict(params=[model.proj.weight], lr=0.0064),
            dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.0195),
        ],
        betas=(0.8, 0.95),
        eps=1e-10,
        weight_decay=0.001,
        fused=True,
    )
    optimizer2 = MuonH(
        [p for p in model.blocks.parameters() if p.ndim == 2],
        lr=0.018,
        mode=args.mode,
        gamma=args.gamma,
        ridge_eps=args.ridge_eps,
    )
    for index, p in enumerate(optimizer2.param_groups[0]["params"]):
        p.owner = index % world_size
    for name, p in model.named_parameters():
        p.label = name
    optimizers = [optimizer1, optimizer2]
    assert set(p for opt in optimizers for group in opt.param_groups for p in group["params"]) == set(model.parameters())

    for opt in optimizers:
        for group in opt.param_groups:
            group["initial_lr"] = group["lr"]
    for group in optimizer1.param_groups:
        group["cooldown_frac"] = 0.85
    for group in optimizer2.param_groups:
        group["cooldown_frac"] = 1.0

    # Preserve the 3250-step LR schedule even during short smoke runs
    schedule_steps = max(train_steps, 3250)

    def set_hparams(step):
        progress = step / schedule_steps
        assert 0 <= progress < 1
        for opt in optimizers:
            for group in opt.param_groups:
                if progress < 1 - group["cooldown_frac"]:
                    eta = 1.0
                else:
                    eta = (1 - progress) / group["cooldown_frac"]
                group["lr"] = group["initial_lr"] * eta

    train_loader = distributed_data_generator("data/fineweb10B/fineweb_train_*.bin", batch_size, skip_batches=0)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)

    exponent = -0.5 if args.mode in ("tikhonov_inv_sqrt", "spike_capped") else -1.0
    gamma_val = args.gamma if args.mode not in ("spike_capped", "spike_capped_inv") else None

    if rank == 0:
        (out / "initial.json").write_text(json.dumps({n: tensor_hash(p) for n, p in model.named_parameters()}))
        (out / "config.json").write_text(json.dumps(dict(
            run_id=args.run_id, mode=args.mode, gamma=gamma_val, ridge_eps=args.ridge_eps,
            exponent=exponent, arm="inner", seed=0, steps=train_steps, schedule_steps=schedule_steps,
            peak_lr=0.018, matrix_cooldown=1.0,
            adam_rates=[g["initial_lr"] for g in optimizer1.param_groups],
            adam_cooldown=0.85, adam_decay=0.001, adam_betas=[0.8, 0.95], adam_eps=1e-10,
            refresh_every=args.refresh_every, fraction=1 / 8, cov_ema=0.95,
            covariance_tokens=batch_size // 8, batch_tokens=batch_size,
            validation_tokens=val_tokens, world=world_size,
            update_normalization=True, weight_projection="pre_update_frobenius_norm",
            stop_rule=dict(validation_every=args.val_every, rise_from_best=0.20,
                           gap_vs_tuned_muon=0.40, stop_on_nonfinite_loss=True),
            geometry_fields=[
                "matrix", "fraction_above_mean", "min_gain", "max_gain", "gain_ratio",
                "max_relative_variance", "proposal_norm", "delta_norm",
                "median_pc_output_shift", "top_pc_output_shift",
            ],
        ), indent=2))

    logger = LiveTableLogger(enabled=(rank == 0 and not args.no_qualia_tables))

    sample_digest = hashlib.sha256()
    refresh_count = 0
    training_time = 0.0
    best = float("inf")
    stop_reason = "completed"
    last_val_step = 0
    val = float("nan")

    pbar = tqdm(total=train_steps, desc=args.run_id, unit="step", file=sys.stderr) if (rank == 0 and tqdm is not None) else None

    dist.barrier()
    t0 = time.perf_counter()
    for step in range(0, train_steps + 1):
        # --------------- VALIDATION SECTION -----------------
        if step == train_steps or step % args.val_every == 0:
            dist.barrier()
            time_since_last_val = time.perf_counter() - t0
            step_avg = time_since_last_val / (step - last_val_step) if step > last_val_step else float("nan")
            last_val_step = step
            training_time += time_since_last_val
            model.eval()
            val_loss = torch.zeros((), device=device)
            with torch.no_grad():
                assert len(val_inputs) % mbs == 0
                for i in range(len(val_inputs) // mbs):
                    val_loss += model(val_inputs[i * mbs:(i + 1) * mbs], val_targets[i * mbs:(i + 1) * mbs])
            dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
            val_loss /= val_tokens
            val = val_loss.item()
            ref_muon = tuned_muon_ref.get(step)
            ref_clip = clip15_ref.get(step)
            ref_van = vanilla_ref.get(step)
            if not math.isfinite(val):
                stop_reason = "nonfinite_validation_loss"
            elif val >= best + 0.20:
                stop_reason = "validation_rise_ge_0.20"
            elif ref_muon is not None and val > ref_muon + 0.40:
                stop_reason = "validation_gap_gt_0.40"
            previous_best = best if math.isfinite(best) else None
            if math.isfinite(val):
                best = min(best, val)
            if rank == 0:
                with (out / "validation.jsonl").open("a") as f:
                    print(json.dumps(dict(
                        step=step,
                        loss=val if math.isfinite(val) else None,
                        tuned_muon=ref_muon,
                        clip15=ref_clip,
                        vanilla_muonh=ref_van,
                        previous_best=previous_best,
                        train_seconds=training_time,
                        step_ms=1000 * step_avg if math.isfinite(step_avg) else None,
                        stop_reason=stop_reason if stop_reason != "completed" else None,
                    ), allow_nan=False), file=f)
                if math.isfinite(val):
                    logger.write(
                        logger.val_tbl,
                        dict(
                            run_id=args.run_id,
                            method=args.mode,
                            gamma=gamma_val,
                            exponent=exponent,
                            refresh_every=args.refresh_every,
                            step=step,
                            val_loss=float(val),
                            val_minus_clip15=float(val - ref_clip) if ref_clip is not None else None,
                            val_minus_vanilla_muonh=float(val - ref_van) if ref_van is not None else None,
                            train_seconds=float(training_time),
                            step_ms=float(1000 * step_avg) if math.isfinite(step_avg) else None,
                        ),
                        row_id=f"{args.run_id}:step-{step}",
                    )
            gap_str = f" vs_clip15:{val - ref_clip:+.5f}" if (ref_clip is not None and math.isfinite(val)) else ""
            print0(
                f"step:{step}/{train_steps} val_loss:{val:.5f}{gap_str} "
                f"train_time:{training_time:.3f}s step_avg:{1000 * step_avg:.2f}ms",
                console=True,
            )
            model.train()
            dist.barrier()
            t0 = time.perf_counter()

        if step == train_steps or stop_reason != "completed":
            break

        # --------------- TRAINING SECTION -----------------
        step_t0 = time.perf_counter()
        inputs, targets = next(train_loader)
        if step == 0:
            (out / f"data-rank{rank}.json").write_text(json.dumps(
                [tensor_hash(t) for t in (inputs, targets, val_inputs, val_targets)]
            ))
        refresh = step % args.refresh_every == 0
        spectra = []
        geometry = []
        if refresh:
            refresh_count += 1
            rng = torch.Generator().manual_seed(91237 + step * world_size + rank)
            ids = torch.randperm(len(inputs), generator=rng)[:len(inputs) // 8]
            assert len(ids) * inputs.shape[1] * world_size == batch_size // 8
            sample_digest.update(ids.numpy().tobytes())
            ids = ids.to(device)
            collect = True
            with torch.no_grad():
                model.forward(inputs.index_select(0, ids), targets.index_select(0, ids))
            collect = False

        assert len(inputs) % mbs == 0
        batch_loss = torch.zeros((), device=device)
        for i in range(len(inputs) // mbs):
            micro_loss = model(inputs[i * mbs:(i + 1) * mbs], targets[i * mbs:(i + 1) * mbs])
            batch_loss += micro_loss.detach()
            micro_loss.backward()
        dist.all_reduce(batch_loss)
        if not torch.isfinite(batch_loss).item():
            stop_reason = "nonfinite_training_loss"
            break
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

        matrix_names, step_norms = [], []
        set_hparams(step)
        optimizer1.step()
        optimizer2.step(refresh, spectra, geometry, step_norms, matrix_names)

        with (out / f"norms-rank{rank}.jsonl").open("a") as f:
            f.write(json.dumps(dict(
                update=step + 1,
                lr=optimizer2.param_groups[0]["lr"],
                matrices=dict(zip(matrix_names, torch.stack(step_norms).tolist())),
            )) + "\n")
        if refresh:
            with (out / f"spectrum-rank{rank}.jsonl").open("a") as f:
                f.write(json.dumps(dict(update=step + 1, matrices=spectra), allow_nan=False) + "\n")
            with (out / f"geometry-rank{rank}.jsonl").open("a") as f:
                print(json.dumps(dict(
                    update=step + 1,
                    sample_digest=sample_digest.hexdigest(),
                    matrices=geometry,
                ), allow_nan=False), file=f)

            # Gather refresh geometry across ranks to log clean global medians to live table
            gathered = [None] * world_size if rank == 0 else None
            dist.gather_object(geometry, gathered, dst=0)
            if rank == 0:
                all_rows = [row for shard in gathered for row in shard]
                step_dt_ms = (time.perf_counter() - step_t0) * 1000.0
                train_loss_val = float(batch_loss.item() / batch_size)
                logger.write(
                    logger.diag_tbl,
                    dict(
                        run_id=args.run_id,
                        step=step + 1,
                        train_loss=train_loss_val,
                        lr=float(optimizer2.param_groups[0]["lr"]),
                        step_ms=float(step_dt_ms),
                        median_proposal_norm=float(statistics.median(r[6] for r in all_rows)),
                        median_delta_norm=float(statistics.median(r[7] for r in all_rows)),
                        median_min_gain=float(statistics.median(r[2] for r in all_rows)),
                        median_max_gain=float(statistics.median(r[3] for r in all_rows)),
                        median_gain_ratio=float(statistics.median(r[4] for r in all_rows)),
                        median_max_rel_var=float(statistics.median(r[5] for r in all_rows)),
                        median_med_pc_shift=float(statistics.median(r[8] for r in all_rows)),
                        median_top_pc_shift=float(statistics.median(r[9] for r in all_rows)),
                    ),
                    row_id=f"{args.run_id}:update-{step + 1}",
                )

        model.zero_grad(set_to_none=True)
        if pbar is not None:
            pbar.update(1)
            if (step + 1) % 25 == 0:
                pbar.set_postfix(loss=f"{batch_loss.item()/batch_size:.3f}", lr=f"{optimizer2.param_groups[0]['lr']:.4f}")

    if pbar is not None:
        pbar.close()

    if stop_reason == "completed":
        assert step == train_steps and refresh_count == len(range(0, train_steps, args.refresh_every))

    if rank == 0:
        final_clip15 = clip15_ref.get(step)
        final_van = vanilla_ref.get(step)
        result = dict(
            run_id=args.run_id,
            mode=args.mode,
            gamma=gamma_val,
            exponent=exponent,
            refresh_every=args.refresh_every,
            step=step,
            loss=val if math.isfinite(val) else None,
            delta_vs_clip15=(val - final_clip15) if (final_clip15 is not None and math.isfinite(val)) else None,
            delta_vs_vanilla_muonh=(val - final_van) if (final_van is not None and math.isfinite(val)) else None,
            last_validation_step=last_val_step,
            stop_reason=stop_reason,
            refresh_count=refresh_count,
            tokens=step * batch_size,
            training_seconds=training_time,
            world_size=world_size,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        if math.isfinite(val):
            logger.write(
                logger.summary_tbl,
                dict(
                    run_id=args.run_id,
                    method=args.mode,
                    gamma=gamma_val,
                    exponent=exponent,
                    refresh_every=args.refresh_every,
                    steps=int(step),
                    final_val_loss=float(val),
                    delta_vs_clip15=float(val - final_clip15) if final_clip15 is not None else None,
                    delta_vs_vanilla_muonh=float(val - final_van) if final_van is not None else None,
                    train_seconds=float(training_time),
                    stop_reason=stop_reason,
                    world_size=int(world_size),
                ),
                row_id=args.run_id,
            )
        logger.close()
        print0(f"DONE: {json.dumps(result)}", console=True)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
