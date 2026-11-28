import argparse
import json
import time
from pathlib import Path

from sweep import cli, remote, run, log, out

parser = argparse.ArgumentParser()
parser.add_argument("peak", choices=["0.0225", "0.02375", "0.02625", "0.0275"])
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
peak = args.peak
seed = args.seed
label = f"radial-fine-s{seed}-lr{peak}"
waiting = False
while True:
    try:
        response = cli("gpu", "up", "--gpu", "H100", "--count", "8", "--hours", "1",
                       "--image", "sl-probe-torch211", "--label", label, "--json")
        lease = json.loads(response)["id"]
        break
    except RuntimeError as exc:
        if "You already hold 4 GPU leases" not in str(exc):
            raise
        if not waiting:
            log(f"Seed {seed} waiting for an available GPU reservation")
            waiting = True
        time.sleep(55)
log(f"LR {peak} lease {lease}")
try:
    status = json.loads(cli("gpu", "status", lease, "--json"))
    assert status["gpu_count"] == 8 and status["gpu_type"] == "H100"
    cli("gpu", "push", lease, str(out/"train.py"), "/workspace/train.py")
    cli("gpu", "push", lease, "work/run-seed.sh", "/workspace/run-one.sh")
    remote(lease, "mkdir -p /tmp/radial-data && cp /scratch/datasets/fineweb10B-gpt2/*/*.bin /tmp/radial-data/")
    result = run(lease, status["artifact_dir"], "adaptive", peak, seed)
    if not result["ok"]:
        raise RuntimeError(str(result))
    folder = out / "runs" / result["name"]
    last = json.loads((folder / "norms.jsonl").read_text().splitlines()[-1])
    assert last["step"] == 3250 and last["mode"] == "adaptive"
    log(str(result))
finally:
    cli("gpu", "down", lease)
    log(f"Released {lease}")
