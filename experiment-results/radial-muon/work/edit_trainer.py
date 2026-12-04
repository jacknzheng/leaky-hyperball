from pathlib import Path
p = Path('outputs/muon-radial/train.py')
s = p.read_text().replace('import uuid','import argparse\nimport json\nimport math\nimport hashlib\nimport wandb')
s=s.replace('seq_len=1024):','seq_len=1024, skip=0):',1).replace('files = sorted(Path.cwd().glob(filename_pattern))','files = sorted(args.data.glob(filename_pattern))').replace('tokens, pos = _load_data_shard(next(file_iter)), 0\n    while True:', '''for file in file_iter:
        header = torch.from_file(str(file), False, 256, dtype=torch.int32)
        batches = (int(header[2]) - 2) // batch_size
        if skip < batches:
            tokens, pos = _load_data_shard(file), skip * batch_size
            break
        skip -= batches
    else:
        raise RuntimeError("Out of data at requested loader position")
    while True:''',1)
s=s.replace('                    update = muon_update', '''                    w = p.detach()
                    lr = group["lr"]
                    if self.measure:
                        # Gradients are summed over tokens and ranks. Record per-token norms.
                        raw_grad_norm = p.grad.float().norm() / batch_size
                        before = w.clone()
                    update = muon_update''')
s=s.replace('                    p.mul_(1 - group["lr"] * group["weight_decay"])\n                    p.add_(update, alpha=-group["lr"])','''                    q = update.float()
                    if self.mode in ("adaptive", "exact") or self.measure:
                        a = w.square().sum()
                        b = (w * q).sum()
                        c = q.square().sum()
                    if self.mode == "adaptive" or self.mode == "exact":
                        if self.mode == "adaptive":
                            decay = (0.5 * lr * c - b) / a
                        else:
                            radial = b / a
                            tangent_sq = ((q - radial * w).square().sum() / a)
                            disc = 1 - lr**2 * tangent_sq
                            # Rationalized positive root, continuous at zero LR.
                            decay = -radial + lr * tangent_sq / (1 + disc.sqrt())
                        self.valid.logical_and_(torch.isfinite(decay))
                    elif self.mode == "scheduled":
                        decay = 0.05 * lr / group["initial_lr"]
                    elif self.mode == "fixed_k":
                        decay = 2 * lr
                    else:
                        decay = 0.05
                    p.mul_(1 - lr * decay)
                    p.add_(update, alpha=-lr)
                    if self.measure:
                        # atan2 on the actual FP32 displacement retains small angles.
                        delta = p - before
                        proj = (delta * before).sum() / a
                        turn = torch.atan2((delta - proj * before).norm(), (1 + proj) * a.sqrt())
                        self.rows.append((names[id(p)], torch.stack([
                            raw_grad_norm, a.sqrt(), p.norm(), c.sqrt(), b,
                            b / (a*c).sqrt(), turn, torch.as_tensor(decay, device=p.device),
                        ])))
''')
s=s.replace('# torchrun sets these env variables','''parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["baseline","scheduled","fixed_k","adaptive","exact"], required=True)
parser.add_argument("--peak-lr", type=float, default=.025)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--switch", type=int, default=975)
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
torch.manual_seed(args.seed)
# torchrun sets these env variables''')
s=s.replace('    os.makedirs("logs", exist_ok=True)\n    logfile = f"logs/{uuid.uuid4()}.txt"', '''    logfile = args.output / "train.log"
    wandb.init(project="muon-radial", name=args.output.name, dir=str(args.output),
               config={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}, mode="offline")''')
s=s.replace('mbs = 64','mbs = 64\nif args.smoke:\n    batch_size = val_tokens = 8 * dist.get_world_size() * 1024\n    mbs = 8')
s=s.replace('data/fineweb10B/fineweb_', 'fineweb_')
s=s.replace('num_trials = int(sys.argv[-1]) if len(sys.argv) > 1 else 1','num_trials = 1')
s=s.replace('lr=0.025, weight_decay=0.05)', 'lr=args.peak_lr, weight_decay=0.05)')
s=s.replace('    train_loader = distributed_data_generator("fineweb_train_*.bin", batch_size)','''    rank = dist.get_rank()
    world = dist.get_world_size()
    names = {id(p):n for n,p in model.named_parameters()}
    start = 0
    manifest = [(f.name, f.stat().st_size) for f in sorted(args.data.glob("fineweb_train_*.bin"))]
    config = dict(seed=args.seed, peak_lr=args.peak_lr, switch=args.switch, batch=batch_size, world=world,
                  files=manifest, trainer_sha256=hashlib.sha256(code.encode()).hexdigest())
    if args.resume:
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
    print0(f"config={config} start={start} mode={args.mode} stop={args.stop}", console=True)''')
s=s.replace('last_val_step = 0','last_val_step = start').replace('range(train_steps + 1)','range(start, args.stop + 1)').replace('if step == train_steps or step % val_step_freq == 0:', 'if step in (start, args.stop) or step % val_step_freq == 0:').replace('if step > 0 else','if step > last_val_step else')
s=s.replace('            model.train()', '''            if not torch.isfinite(val_loss):
                raise FloatingPointError(f"Validation diverged at {step}")
            if rank == 0:
                wandb.log({"objective": val_loss.item(), "val_loss": val_loss.item(), "updates":step})
            model.train()''')
s=s.replace('        if step == train_steps:\n            break','''        if (step == args.stop or (step > start and step == args.switch) or (step > start and step % 500 == 0)):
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
            break''')
s=s.replace('        set_hparams(step)','''        if step < train_steps:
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
            total_weight = torch.stack([p.float().detach().norm() for p in model.parameters()]).norm()''')
s=s.replace('        model.zero_grad(set_to_none=True)','''        if optimizer2.mode in ("exact", "adaptive"):
            dist.all_reduce(optimizer2.valid, op=dist.ReduceOp.MIN)
            if not optimizer2.valid.item():
                raise FloatingPointError(f"Undefined radial solution at update {step+1}")
        if optimizer2.measure:
            records = [(n, vec) for (n,_),vec in zip(optimizer2.rows,
                       torch.stack([v for _,v in optimizer2.rows]).tolist())]
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(records, gathered, dst=0)
            if rank == 0:
                fields = ["grad_norm","weight_pre","weight_post","q_norm","w_dot_q","alignment","angle_radians","decay"]
                row = dict(step=step+1, mode=optimizer2.mode, lr=optimizer2.param_groups[0]["lr"],
                           grad_norm=total_grad.item(), weight_pre=total_weight.item(),
                           matrices={n:dict(zip(fields,[x if math.isfinite(x) else None for x in v]))
                                     for part in gathered for n,v in part})
                with (args.output / "norms.jsonl").open("a") as f:
                    f.write(json.dumps(row, allow_nan=False) + "\\n")
                wandb.log({"grad_norm": row["grad_norm"], "weight_norm":row["weight_pre"], "updates":step+1})
            optimizer2.rows.clear()
        model.zero_grad(set_to_none=True)''')
s=s.replace('    if args.resume:\n        saved','    if args.resume:\n        if not (args.resume / "READY").exists():\n            raise ValueError("Incomplete checkpoint")\n        saved')
s += '\nif rank == 0:\n    wandb.finish()\n'
p.write_text(s)
