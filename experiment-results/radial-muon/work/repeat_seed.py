import argparse
import json
from pathlib import Path

from sweep import cli, remote, run, log, out

parser = argparse.ArgumentParser()
parser.add_argument("seed", type=int, choices=[1, 2, 3])
seed = parser.parse_args().seed
label = f"radial-replicate-s{seed}-lr025"
lease = json.loads(cli("gpu", "up", "--gpu", "H100", "--count", "8", "--hours", "1",
                       "--image", "sl-probe-torch211", "--label", label, "--json"))["id"]
log(f"Seed {seed} lease {lease}")
try:
    status = json.loads(cli("gpu", "status", lease, "--json"))
    assert status["gpu_count"] == 8 and status["gpu_type"] == "H100"
    cli("gpu", "push", lease, str(out/"train.py"), "/workspace/train.py")
    cli("gpu", "push", lease, "work/run-seed.sh", "/workspace/run-one.sh")
    remote(lease, "mkdir -p /tmp/radial-data && cp /scratch/datasets/fineweb10B-gpt2/*/*.bin /tmp/radial-data/")
    result = run(lease, status["artifact_dir"], "adaptive", "0.025", seed)
    if not result["ok"]:
        raise RuntimeError(str(result))
    folder = out / "runs" / result["name"]
    last = json.loads((folder / "norms.jsonl").read_text().splitlines()[-1])
    assert last["step"] == 3250 and last["mode"] == "adaptive"
    log(str(result))
finally:
    cli("gpu", "down", lease)
    log(f"Released {lease}")
