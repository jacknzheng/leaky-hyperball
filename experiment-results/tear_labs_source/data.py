"""FineWeb-10B GPT-2 pretokenized binary shard loader (kjj0/fineweb10B-gpt2 format)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch


HEADER_INTS = 256
MAGIC = 20240520
VERSION = 1


def load_shard(path: Path) -> np.ndarray:
    """Memory-map a modded-nanoGPT uint16 shard after verifying its header."""
    header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if header.size < 3 or int(header[0]) != MAGIC or int(header[1]) != VERSION:
        raise ValueError(f"Bad FineWeb shard header in {path}: {header[:4]}")
    num_tokens = int(header[2])
    tokens = np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_INTS * 4, shape=(num_tokens,))
    return tokens


class FineWebDataLoader:
    """Deterministic sequential token batch loader across binary shards."""

    def __init__(self, shard_paths: List[Path], batch_size: int, seq_len: int):
        if not shard_paths:
            raise ValueError("No shard paths provided")
        self.shard_paths = sorted(shard_paths)
        self.B = batch_size
        self.T = seq_len
        self.reset()

    def reset(self) -> None:
        self.shard_idx = 0
        self.tokens = load_shard(self.shard_paths[self.shard_idx])
        self.pos = 0

    def next_batch(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        span = self.B * self.T
        if self.pos + span + 1 > len(self.tokens):
            self.shard_idx = (self.shard_idx + 1) % len(self.shard_paths)
            self.tokens = load_shard(self.shard_paths[self.shard_idx])
            self.pos = 0
        buf = np.asarray(self.tokens[self.pos : self.pos + span + 1], dtype=np.int64)
        self.pos += span
        t = torch.from_numpy(buf)
        x = t[:-1].view(self.B, self.T).to(device, non_blocking=True)
        y = t[1:].view(self.B, self.T).to(device, non_blocking=True)
        return x, y
