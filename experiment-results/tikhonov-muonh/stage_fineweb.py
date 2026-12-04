"""Download and verify the 19 FineWeb-10B train shards and 1 val shard for Track 3 GPT runs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
import json
import shutil
import struct
import time

ROOT = Path(__file__).resolve().parents[2]  # repo root
MANIFEST_PATH = ROOT / "experiment-results" / "spike-capped-muonh" / "dataset.json"
DATA_DIR = ROOT / "data" / "fineweb10B"
DATA_DIR.mkdir(parents=True, exist_ok=True)

manifest = json.loads(MANIFEST_PATH.read_text())
revision = manifest["revision"]
files = manifest["files"]


def fetch(item):
    name, expected_size = item
    path = DATA_DIR / name
    for attempt in range(4):
        try:
            if not path.exists() or path.stat().st_size != expected_size:
                url = f"https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/resolve/{revision}/{name}"
                temp = path.with_suffix(".part")
                with urlopen(
                    Request(url, headers={"User-Agent": "Tikhonov-MuonH-experiment/1"}),
                    timeout=120,
                ) as src, temp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                temp.replace(path)
            with path.open("rb") as f:
                magic, version, tokens = struct.unpack("<3i", f.read(12))
            assert (magic, version) == (20240520, 1), f"Bad header in {name}"
            actual_size = path.stat().st_size
            assert actual_size == 1024 + 2 * tokens, f"Token size mismatch in {name}"
            assert actual_size == expected_size, f"Size mismatch in {name}: {actual_size} != {expected_size}"
            print(f"Verified {name} ({actual_size:,} bytes)", flush=True)
            return name
        except Exception as exc:
            print(f"Attempt {attempt + 1} failed for {name}: {exc}", flush=True)
            if path.exists():
                path.unlink()
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=6) as pool:
        done = list(pool.map(fetch, files.items()))
    elapsed = time.perf_counter() - t0
    print(f"All {len(done)} shards verified in {elapsed:.1f}s at {DATA_DIR}", flush=True)
