"""Three adaptive MuonH arms. CPU smoke data are synthetic, not FineWeb evidence."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch
import torch.distributed as dist
from torch.optim import AdamW

from model import GPT
from optimizer import AdaptiveHyperball


def batches(pattern, batch_tokens, seq_len, rank, world, device, start_batch=0):
    files = sorted(Path(pattern).parent.glob(Path(pattern).name))
    if not files:
        raise FileNotFoundError(pattern)
    local_tokens = batch_tokens // world
    for path in files:
        header = torch.from_file(str(path), False, 256, dtype=torch.int32)
        if header[0] != 20240520 or header[1] != 1:
            raise ValueError(f"Invalid FineWeb shard header: {path}")
        count = int(header[2])
        shard_batches = (count - 2) // batch_tokens
        if start_batch >= shard_batches:
            start_batch -= shard_batches
            continue
        tokens = torch.empty(count, dtype=torch.uint16, pin_memory=device.type == "cuda")
        with path.open("rb", buffering=0) as f:
            f.seek(1024)
            if f.readinto(tokens.numpy()) != 2 * count:
                raise ValueError(f"Truncated FineWeb shard: {path}")
        pos = start_batch * batch_tokens
        start_batch = 0
        # Match the original baseline's shard-boundary behavior exactly.
        while pos + batch_tokens + 1 < count:
            buf = tokens[pos + rank * local_tokens:][:local_tokens + 1]
            yield (buf[:-1].to(device=device, dtype=torch.int32).view(-1, seq_len),
                   buf[1:].to(device=device, dtype=torch.int64).view(-1, seq_len))
            pos += batch_tokens


def save_checkpoint(folder, model, auxiliary, matrix_optimizer, config, step, rank, world):
    """A checkpoint is usable only after every rank's file and COMPLETE.json exist."""
    destination = folder / f"step_{step:06d}"
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"optimizer.rank{rank}.pt"
    torch.save(dict(matrix_optimizer=matrix_optimizer.state_dict(), step=step,
                    world_size=world, rank=rank, cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None),
               path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    if rank == 0:
        path = destination / "model.pt"
        torch.save(dict(model=model.state_dict(), auxiliary=auxiliary.state_dict(), config=config),
                   path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)
    if world > 1:
        dist.barrier()
    if rank == 0:
        (destination / "COMPLETE.json").write_text(json.dumps(dict(step=step, world_size=world)) + "\n")
        # Keep the latest two complete generations; never remove incomplete or unrelated directories.
        complete = sorted(p for p in folder.glob("step_*") if (p / "COMPLETE.json").is_file())
        for old in complete[:-2]:
            shutil.rmtree(old)
        if str(folder).startswith("/scratch/"):
            subprocess.run(["sync", "/scratch"], check=True)
    if world > 1:
        dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["radius", "lr", "both"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true", help="Tiny CPU model and synthetic token data")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--schedule-steps", type=int, default=None,
                        help="Full schedule horizon; keep 3325 for a truncated full-model pilot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fineweb10B"))
    parser.add_argument("--radius-rate", type=float, default=0.1)
    parser.add_argument("--lr-rate", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=0.018)
    parser.add_argument("--max-log-change", type=float, default=0.02)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--wandb", action="store_true", help="Write offline metrics for Strange Loop figures")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="A complete step_NNNNNN checkpoint directory")
    parser.add_argument("--deterministic", action="store_true", help="Require reproducible CUDA kernels for checkpoint replay")
    args = parser.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
    steps = args.steps if args.steps is not None else (24 if args.smoke else 3325)
    horizon = args.schedule_steps if args.schedule_steps is not None else (steps if args.smoke else 3325)
    val_every = args.val_every if args.val_every is not None else (8 if args.smoke else 125)
    if not 0 < steps <= horizon or val_every <= 0 or args.checkpoint_every <= 0:
        parser.error("Require 0 < steps <= schedule-steps and val-every > 0")
    torch.set_num_threads(args.threads)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    start_step = 0
    if args.resume is not None:
        manifest = json.loads((args.resume / "COMPLETE.json").read_text())
        start_step = manifest["step"]
        if manifest["world_size"] != world or not 0 <= start_step < steps:
            raise ValueError("Resume requires the same rank count and a checkpoint before the target step")
    if args.smoke:
        device = torch.device("cpu")
        if world > 1:
            dist.init_process_group("gloo")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("Full training needs an NVIDIA GPU; use --smoke for local checks")
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
        if world > 1:
            dist.init_process_group("nccl", device_id=device)
        if world not in (1, 2, 4, 8):
            raise ValueError("Full training supports 1, 2, 4, or 8 ranks")
    # Exclusive creation prevents accidental overwriting of experiment evidence.
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    config = vars(args).copy()
    config.update(steps=steps, schedule_steps=horizon, world_size=world,
                  torch_version=torch.__version__, device=str(device),
                  radius_policy="paper_init_std_1_over_sqrt_fan_in",
                  historical_baseline_matched=False, baseline_rerun=False,
                  controller_settings="exploratory defaults, not tuned or validated for FineWeb")
    config["collective_settings"] = {k: os.environ.get(k) for k in ("NCCL_ALGO", "NCCL_PROTO", "CUBLAS_WORKSPACE_CONFIG")}
    model = GPT(vocab_size=64 if args.smoke else 50304,
                num_layers=1 if args.smoke else 12, model_dim=128 if args.smoke else 768).to(device)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("weight"):
                if "embed" in name:
                    p.normal_()
                else:
                    p.normal_(std=0.33 ** 0.5 / p.size(-1) ** 0.5)
                    if name.startswith("blocks.") and p.ndim == 2:
                        # Same random direction; apply the paper's initialization std.
                        p.div_(0.33 ** 0.5)
            elif name.endswith("bias"):
                p.zero_()
            elif name.endswith("gains"):
                p.fill_(1)
            else:
                raise ValueError(f"Unhandled parameter: {name}")
    if world > 1:
        for p in model.parameters():
            dist.broadcast(p.detach(), src=0)
    digest = hashlib.sha256()
    initial_radii = {}
    for name, p in model.named_parameters():
        digest.update(name.encode())
        digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        if name.startswith("blocks.") and p.ndim == 2:
            initial_radii[name] = p.norm().item()
    config["initial_weights_sha256"] = digest.hexdigest()
    config["initial_radii"] = initial_radii
    config["code_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in Path(__file__).parent.glob("*.py")}
    batch_tokens = 64 if args.smoke else 524288
    seq_len = 16 if args.smoke else 1024
    mbs = 2 if args.smoke else 64
    if batch_tokens % (world * seq_len * mbs):
        raise ValueError("Batch must divide evenly into ranks and microbatches")
    config.update(batch_tokens=batch_tokens, seq_len=seq_len, microbatch_sequences=mbs)
    auxiliary = AdamW([dict(params=[model.embed.weight], lr=0.3),
                       dict(params=[model.proj.weight], lr=1 / 320),
                       dict(params=[p for p in model.parameters() if p.ndim < 2], lr=0.01)],
                      betas=(0.8, 0.95), eps=1e-10, weight_decay=0,
                      fused=device.type == "cuda")
    for group in auxiliary.param_groups:
        group["initial_lr"] = group["lr"]
    matrix_optimizer = AdaptiveHyperball(
        [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2],
        arm=args.arm, lr=args.lr, radius_rate=args.radius_rate, lr_rate=args.lr_rate,
        grad_divisor=batch_tokens, max_log_change=args.max_log_change,
        compile_direction=device.type == "cuda" and not args.no_compile)
    owned = [p for opt in (auxiliary, matrix_optimizer) for g in opt.param_groups for p in g["params"]]
    if len(owned) != len(set(owned)) or set(owned) != set(model.parameters()):
        raise ValueError("Optimizer parameters overlap or do not cover the model")
    if args.smoke:
        generator = torch.Generator().manual_seed(10000 + args.seed)
        synthetic = torch.randint(0, 64, (horizon + 1, batch_tokens // seq_len, seq_len + 1), generator=generator)
        config["data_sha256"] = hashlib.sha256(synthetic.numpy().tobytes()).hexdigest()
        local_sequences = batch_tokens // (world * seq_len)
        own = synthetic[:, rank * local_sequences:(rank + 1) * local_sequences]
        train_loader = iter((row[:, :-1].contiguous(), row[:, 1:].contiguous()) for row in own[start_step:steps])
        val_inputs, val_targets = own[-1, :, :-1].contiguous(), own[-1, :, 1:].contiguous()
        val_tokens = batch_tokens
    else:
        val_tokens = 20 * 524288
        train_loader = batches(str(args.data_dir / "fineweb_train_*.bin"), batch_tokens, seq_len, rank, world, device, start_step)
        val_inputs, val_targets = next(batches(str(args.data_dir / "fineweb_val_*.bin"), val_tokens, seq_len, rank, world, device))
        config["data_files"] = [{"name": str(p), "bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
                                for p in sorted(args.data_dir.glob("fineweb_*.bin"))]
        if (args.data_dir / "manifest.json").is_file():
            config["data_manifest"] = json.loads((args.data_dir / "manifest.json").read_text())
        if not args.no_compile:
            model.compile(dynamic=False)
    if args.resume is not None:
        saved = torch.load(args.resume / "model.pt", map_location=device, weights_only=False)
        for key in ("arm", "seed", "schedule_steps", "batch_tokens", "seq_len", "radius_policy", "lr",
                    "radius_rate", "lr_rate", "max_log_change", "initial_weights_sha256", "smoke", "deterministic", "collective_settings"):
            if config[key] != saved["config"][key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        if args.smoke and config["data_sha256"] != saved["config"]["data_sha256"]:
            raise ValueError("Resume synthetic data differ")
        if not args.smoke:
            data_key = "data_manifest" if "data_manifest" in config else "data_files"
            if config[data_key] != saved["config"][data_key]:
                raise ValueError("Resume FineWeb manifest differs")
        model.load_state_dict(saved["model"])
        auxiliary.load_state_dict(saved["auxiliary"])
        del saved
        shard = torch.load(args.resume / f"optimizer.rank{rank}.pt", map_location=device, weights_only=False)
        matrix_optimizer.load_state_dict(shard["matrix_optimizer"])
        torch.set_rng_state(shard["cpu_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state(shard["cuda_rng"].cpu())
        del shard
    config["start_step"] = start_step
    tracking = None
    if rank == 0:
        (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2) + "\n")
        print(json.dumps(dict(event="effective_config", config=config), default=str), flush=True)
        if args.wandb:
            import wandb
            tracking = wandb.init(project="adaptive-hyperball", name=args.run_name or f"{args.arm}-seed{args.seed}",
                                  mode="offline", dir=str(args.out), config=json.loads(json.dumps(config, default=str)))
            print(json.dumps(dict(event="wandb_path", path=str(Path(tracking.dir).parent))), flush=True)
    start = time.perf_counter()
    previous_train_loss = None
    final_val = None
    metric_file = (args.out / f"matrices.rank{rank}.jsonl").open("w")
    loss_file = (args.out / "loss.jsonl").open("w") if rank == 0 else None
    try:
        for step in range(start_step, steps + 1):
            if step % val_every == 0 or step == steps or step == start_step:
                model.eval()
                val_loss = torch.zeros((), device=device)
                with torch.no_grad():
                    for i in range(0, len(val_inputs), mbs):
                        val_loss += model(val_inputs[i:i + mbs], val_targets[i:i + mbs])
                if world > 1:
                    dist.all_reduce(val_loss)
                final_val = (val_loss / val_tokens).item()
                if not torch.isfinite(val_loss):
                    raise FloatingPointError("Nonfinite validation loss")
                if rank == 0:
                    record = dict(step=step, validation_loss=final_val, elapsed_seconds=time.perf_counter() - start)
                    loss_file.write(json.dumps(record) + "\n")
                    loss_file.flush()
                    print(json.dumps(record), flush=True)
                    if tracking:
                        tracking.log(dict(validation_loss=final_val, objective=final_val, training_step=step))
                model.train()
            if step == steps:
                break
            inputs, targets = next(train_loader)
            train_loss = torch.zeros((), device=device)
            for i in range(0, len(inputs), mbs):
                loss = model(inputs[i:i + mbs], targets[i:i + mbs])
                train_loss += loss.detach()
                loss.backward()
            if world > 1:
                dist.all_reduce(train_loss)
                for p in model.parameters():
                    dist.all_reduce(p.grad)
            mean_loss = (train_loss / batch_tokens).item()
            if not torch.isfinite(train_loss):
                raise FloatingPointError("Nonfinite training loss")
            progress = step / horizon
            for group in auxiliary.param_groups:
                group["lr"] = group["initial_lr"] * min(1.0, (1 - progress) / 0.4)
            if args.arm == "radius":
                matrix_optimizer.param_groups[0]["lr"] = args.lr * (1 - progress)
            # Matrix derivatives read the original accumulated gradients; auxiliary params are disjoint.
            rows = matrix_optimizer.step()
            auxiliary.step()
            for row in rows:
                metric_file.write(json.dumps(row, allow_nan=False) + "\n")
            metric_file.flush()
            # Gather only headline diagnostics; complete per-matrix rows remain owner-local.
            names = ("radius_ratio", "angle_radians", "lr", "lag_one_alignment", "radius_relative_error",
                     "lr_step_clipped", "radius_step_clipped")
            stats = torch.tensor([sum(r[k] or 0.0 for r in rows) for k in names] + [len(rows)],
                                 device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(stats)
            if rank == 0:
                loss_file.write(json.dumps(dict(step=step + 1, training_loss=mean_loss,
                    loss_jump=None if previous_train_loss is None else mean_loss - previous_train_loss,
                    auxiliary_lr=[g["lr"] for g in auxiliary.param_groups],
                    elapsed_seconds=time.perf_counter() - start)) + "\n")
                loss_file.flush()
                if tracking:
                    tracking.log(dict(training_loss=mean_loss, training_step=step + 1,
                                      **{f"matrix_mean/{k}": value for k, value in zip(names, (stats[:-1] / stats[-1]).tolist())}))
            previous_train_loss = mean_loss
            model.zero_grad(set_to_none=True)
            if (step + 1) % args.checkpoint_every == 0 or step + 1 == steps:
                save_checkpoint(args.checkpoint_dir or args.out / "checkpoints", model, auxiliary,
                                matrix_optimizer, config, step + 1, rank, world)
        # Matrix state is sharded by owner; keep every rank's checkpoint.
        torch.save(dict(matrix_optimizer=matrix_optimizer.state_dict(), step=steps,
                        world_size=world, rank=rank), args.out / f"optimizer.rank{rank}.pt")
        if rank == 0:
            torch.save(dict(model=model.state_dict(), auxiliary=auxiliary.state_dict(), config=config), args.out / "model.pt")
            (args.out / "summary.json").write_text(json.dumps(dict(status="completed", arm=args.arm,
                steps=steps, final_validation_loss=final_val, elapsed_seconds=time.perf_counter() - start,
                evidence="synthetic CPU smoke only" if args.smoke else "FineWeb training"), indent=2) + "\n")
    except Exception as error:
        (args.out / f"failure.rank{rank}.json").write_text(json.dumps(dict(error=repr(error), step=step)) + "\n")
        raise
    finally:
        metric_file.close()
        if loss_file:
            loss_file.close()
        if tracking:
            tracking.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
