"""Paired seed-0 comparison using the PR 351 matrix learning-rate schedule."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import train as core
import torch
import torch.distributed as dist
from diagnostics import NORM_FIELDS, update_geometry

STEPS = 3125
BATCH = 524288
VAL_TOKENS = 10485760


def matrix_lr(step):
    if step < 100:
        return .030 * (step + 1) / 100
    if step < 200:
        return .030
    if step < 1750:
        return .030 - .024 * ((step - 200) / 1550) ** .6
    return .006 * (1 - (step - 1750) / (STEPS - 1750))


@torch.no_grad()
def initialize(model):
    for name, p in model.named_parameters():
        if name == 'proj.weight' or name.endswith('bias'):
            p.zero_()
        elif name.endswith('gains'):
            p.fill_(1.)
        elif name == 'embed.weight':
            p.normal_()
        else:
            assert name.startswith('blocks.') and name.endswith('.weight') and p.ndim == 2
            p.normal_(std=math.sqrt(.33 / p.shape[1]))
            if name.endswith('.attn.proj.weight'):
                p.mul_(1.25)
            elif name.endswith('.mlp.fc.weight'):
                p.mul_(1.5)
            elif name.endswith('.mlp.proj.weight'):
                p.mul_(3.)


def tensor_hash(t):
    return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', required=True, choices=['muon', 'whitened'])
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--refresh-every', type=int, choices=(5, 15, 25))
    parser.add_argument('--deadline', type=float, required=True, help='UTC Unix time to end training')
    args = parser.parse_args()
    whiten = args.arm == 'whitened'
    if whiten != (args.baseline is not None) or whiten != (args.refresh_every is not None):
        parser.error('Provide the baseline and refresh interval for each whitening arm')
    core.args = args
    args.floor_relative, args.floor_absolute = 1e-6, 1e-12
    torch.use_deterministic_algorithms(True)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    if not torch.__version__.startswith('2.11.0') or torch.version.cuda != '12.8':
        raise RuntimeError('This pair uses PyTorch 2.11.0+cu128')
    dist.init_process_group(backend='nccl', device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world in (2, 4, 8)
    torch.manual_seed(0)
    out = args.output
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    if rank == 0:
        (out / 'config.json').write_text(json.dumps(dict(
            arm='weighted-muonh', weighting='inverse_squared_output_norm', refresh_every=args.refresh_every, sample_fraction=1/8 if whiten else None,
            sample_seed=91237 if whiten else None, ema_per_refresh=.95 if whiten else None,
            batch_tokens=BATCH, world=world, horizon=STEPS, seed=0)))
    model = core.GPT(50304, 12, 768).to(device)
    initialize(model)
    for p in model.parameters():
        dist.broadcast(p.detach(), 0)
    hidden = sorted([(n, p) for n, p in model.named_parameters() if n.startswith('blocks.') and p.ndim == 2],
                    key=lambda item: item[1].size(), reverse=True)
    assert len(hidden) == 72
    for i, (name, p) in enumerate(hidden):
        p.owner, p.label = i % world, name
    owned = hidden[rank::world]
    weights_at_start = {n: tensor_hash(p) for n, p in model.named_parameters()}
    radii = {n: p.detach().norm() for n, p in owned}
    assert all(float(r) > 0 for r in radii.values())
    initial = dict(weights=weights_at_start, radii={n: float(r) for n, r in radii.items()})
    init_file = f'initial-rank{rank}.json'
    (out / init_file).write_text(json.dumps(initial))
    baseline = {}
    if whiten:
        assert initial == json.loads((args.baseline / init_file).read_text()), 'Initial weights differ'
        baseline = {r['step']: r['loss'] for r in map(json.loads, (args.baseline / 'validation.jsonl').read_text().splitlines())}
        historical = {int(k): v for k,v in json.loads(Path(__file__).with_name('historical-muon.json').read_text()).items()}
    rates = (.7, .004, .015)
    aux = torch.optim.AdamW([dict(params=[model.embed.weight], lr=rates[0]),
                            dict(params=[model.proj.weight], lr=rates[1]),
                            dict(params=[p for p in model.parameters() if p.ndim < 2], lr=rates[2])],
                           betas=(.8, .95), eps=1e-10, weight_decay=.001, fused=True)
    momentum = {n: torch.zeros_like(p) for n, p in owned}
    cov, roots, spectra = {}, {}, {}
    refresh_count = 0
    model.compile(dynamic=False)
    manifest = [[f.name, f.stat().st_size] for f in sorted(args.data.glob('fineweb_train_*.bin'))]
    assert manifest == json.loads(Path(__file__).with_name('parent-config.json').read_text())['config']['files']
    loader = core.distributed_data_generator('fineweb_train_*.bin', BATCH)
    vx, vy = next(core.distributed_data_generator('fineweb_val_*.bin', VAL_TOKENS))
    best, reason = math.inf, 'completed'
    names = [n for n, p in owned]
    fields = [*NORM_FIELDS, 'cov_stable_rank', 'damped_condition', 'sampled_relative_output_rms_on_refresh']
    rows, steps, lrs = [], [], []
    for step in range(STEPS + 1):
        timeout = torch.tensor(int(time.time() >= args.deadline), device=device)
        dist.all_reduce(timeout, op=dist.ReduceOp.MAX)
        if timeout.item():
            reason = 'budget'
        scheduled_eval = step in (0, 1, 5, 10) or step % 25 == 0
        if scheduled_eval:
            model.eval()
            total = torch.zeros((), device=device)
            with torch.no_grad():
                for x, y in zip(vx.split(64), vy.split(64), strict=True):
                    total += model(x, y)
            dist.all_reduce(total)
            val = float(total / VAL_TOKENS)
            reference = baseline.get(step, historical.get(step)) if whiten else None
            if not math.isfinite(val):
                reason = 'nonfinite_validation'
            elif val >= best + .20:
                reason = 'validation_spike'
            elif reference is not None and val > reference + .40:
                reason = 'gap_to_muon'
            if whiten and step == 0:
                assert abs(val - baseline[step]) < 1e-6
            best = min(best, val)
            if rank == 0:
                record = dict(step=step, loss=val, paired_muon=baseline.get(step), reference_loss=reference,
                              reference_source=('paired' if step in baseline else 'historical' if reference is not None else None))
                with (out / 'validation.jsonl').open('a') as f:
                    print(json.dumps(record), file=f)
                print(record, flush=True)
            model.train()
        if rows and (scheduled_eval or reason != 'completed'):
            torch.save(dict(names=names, fields=fields, steps=steps, lrs=lrs, values=torch.stack(rows).cpu()),
                       out / f'geometry-rank{rank}-through-{step}.pt')
            rows, steps, lrs = [], [], []
        if step == STEPS or reason != 'completed':
            if rank == 0:
                (out / 'result.json').write_text(json.dumps(dict(reason=reason, step=step, refresh_count=refresh_count)))
            break
        x, y = next(loader)
        if step == 0:
            fingerprint = dict(x=tensor_hash(x), y=tensor_hash(y), vx=tensor_hash(vx), vy=tensor_hash(vy))
            batch_file = f'first-batch-rank{rank}.json'
            (out / batch_file).write_text(json.dumps(fingerprint))
            if whiten:
                assert fingerprint == json.loads((args.baseline / batch_file).read_text())
        refresh = whiten and step % args.refresh_every == 0
        if refresh:
            refresh_count += 1
            rng = torch.Generator(device='cpu').manual_seed(91237 + step * world + rank)
            ids = torch.randperm(len(x), generator=rng)[:len(x) // 8]
            assert len(ids) * x.shape[1] * world == BATCH // 8
            with (out / f'samples-rank{rank}.jsonl').open('a') as f:
                print(json.dumps(dict(update=step + 1, sequences=ids.tolist())), file=f)
            ids = ids.to(device)
            core.collect = True
            with torch.no_grad():
                model.forward(x.index_select(0, ids), y.index_select(0, ids))
            core.collect = False
        batch_loss = torch.zeros((), device=device)
        for micro_x, micro_y in zip(x.split(64), y.split(64), strict=True):
            loss = model(micro_x, micro_y)
            batch_loss += loss.detach()
            loss.backward()
        for p in model.parameters():
            dist.all_reduce(p.grad)
        dist.all_reduce(batch_loss)
        if not torch.isfinite(batch_loss).item():
            raise FloatingPointError('Nonfinite training loss')
        lr = matrix_lr(step)
        for group, rate in zip(aux.param_groups, rates, strict=True):
            group['lr'] = rate * min(1., (1 - step / STEPS) / .7)
        aux.step()
        with torch.no_grad():
            row = []
            for i, (name, p) in enumerate(owned):
                old = p.clone()
                grad_norm = p.grad.norm() / BATCH
                missing = p.new_tensor(float('nan'))
                stable_rank = condition = relative_output = missing
                if whiten:
                    if refresh:
                        current = p.current_cov
                        if name in cov:
                            cov[name].lerp_(current, .05)
                        else:
                            cov[name] = current.clone()
                        roots[name], eig, damping = core.inverse_root(cov[name], .01)
                        eig = eig.clamp_min(0)
                        spectra[name] = ((eig / eig[-1].clamp_min(1e-30)).square().sum(),
                                         (eig[-1] + damping) / (eig[0] + damping))
                    stable_rank, condition = spectra[name]
                    proposal, _, _ = core.covariance_update(p.grad, momentum[name], roots[name])
                    update = proposal * (radii[name] / proposal.norm().clamp_min(1e-30))
                    p.add_(update, alpha=-lr)
                    p.mul_(radii[name] / p.norm())
                    if refresh:
                        delta = p - old
                        relative_output = (((delta @ current) * delta).sum().clamp_min(0)
                                           / ((old @ current) * old).sum().clamp_min(1e-30)).sqrt()
                        del p.current_cov
                else:
                    update = core.muon_update(p.grad, momentum[name])
                    p.mul_(1 - lr * .05)
                    p.add_(update, alpha=-lr)
                geom = update_geometry(old, p, -lr * update.float(), grad_norm)
                row.append(torch.cat([geom, torch.stack([stable_rank, condition, relative_output])]))
                group = hidden[i * world:(i + 1) * world]
                dist.all_gather([q for _, q in group], p)
            measurement = torch.stack(row)
            values_to_check = measurement[:, :len(NORM_FIELDS)]
            if whiten:
                values_to_check = measurement if refresh else measurement[:, :-1]
            valid = torch.isfinite(values_to_check).all()
            if whiten:
                target = torch.stack([radii[n] for n in names])
                valid &= torch.isclose(measurement[:, 1], target, rtol=3e-6, atol=0).all()
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if not valid.item():
                raise FloatingPointError('Invalid geometry or radius drift')
            rows.append(measurement)
            steps.append(step + 1)
            lrs.append(lr)
        model.zero_grad(set_to_none=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
