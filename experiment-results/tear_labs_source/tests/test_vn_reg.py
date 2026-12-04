"""Fast CPU unit tests for vn_reg, model, and muon."""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import GPT, GPTConfig
from muon import Muon
from vn_reg import lambda_schedule, measure_layer_ranks, vn_spectral_loss


def test_dual_covariance_matches_gram():
    torch.manual_seed(0)
    x = torch.randn(2, 64, 16)
    loss_d, stats_d = vn_spectral_loss(x, mode="vn", center=False, subsample=128, deterministic=True)

    z = torch.nn.functional.normalize(x.reshape(-1, 16).float(), dim=-1)
    gram = (z @ z.T) / z.shape[0]
    ev = torch.linalg.eigvalsh(0.5 * (gram + gram.T)).clamp_min(1e-7)
    s_gram = -(ev * ev.log()).sum()

    assert abs((-loss_d).item() - s_gram.item()) < 1e-4, (loss_d.item(), s_gram.item())
    assert 1.0 <= stats_d["erank"] <= 16.0 + 1e-3


def test_vn_and_renyi2_increase_rank():
    for mode in ("vn", "renyi2", "renyi2_tr"):
        torch.manual_seed(42)
        # Collapsed rank-1 + small noise
        base = torch.randn(1, 16)
        x = (base.repeat(128, 1) + 0.05 * torch.randn(128, 16)).requires_grad_(True)
        opt = torch.optim.Adam([x], lr=0.1)
        _, s0 = vn_spectral_loss(x, mode=mode, subsample=128, deterministic=True)
        for _ in range(15):
            opt.zero_grad()
            loss, _ = vn_spectral_loss(x, mode=mode, subsample=128, deterministic=True)
            assert torch.isfinite(loss)
            loss.backward()
            assert torch.isfinite(x.grad).all()
            opt.step()
        _, s1 = vn_spectral_loss(x, mode=mode, subsample=128, deterministic=True)
        assert s1["erank"] > s0["erank"] * 2.0, (mode, s0["erank"], s1["erank"])


def test_schedule():
    assert lambda_schedule(0, 100, 0.01, "constant") == 0.01
    assert lambda_schedule(99, 100, 0.01, "constant") == 0.01
    assert abs(lambda_schedule(0, 100, 0.01, "cosine_decay", 0.5) - 0.01) < 1e-9
    assert abs(lambda_schedule(25, 100, 0.01, "cosine_decay", 0.5) - 0.005) < 1e-9
    assert lambda_schedule(50, 100, 0.01, "cosine_decay", 0.5) == 0.0


def test_tiny_model_and_taps_and_muon():
    cfg = GPTConfig(vocab_size=128, n_layer=4, n_head=2, n_embd=32, block_size=16)
    m = GPT(cfg)
    idx = torch.randint(0, 128, (2, 16))
    tgt = torch.randint(0, 128, (2, 16))
    logits, loss, taps = m(idx, targets=tgt, collect_taps=True)
    assert logits.shape == (2, 16, 128)
    assert "L1" in taps and "final" in taps
    vloss, _ = vn_spectral_loss(taps["L1"], mode="vn", subsample=32, deterministic=True)
    (loss + 0.01 * vloss).backward()

    ranks = measure_layer_ranks(taps, max_tokens=32)
    assert 1.0 <= ranks["L1"]["erank_l2"] <= 32.0 + 1e-3

    muon_p, emb_p, head_p, sc_p = m.param_groups_for_muon_and_adam()
    assert len(muon_p) == 4 * 4  # 4 layers * (c_qkv, c_proj, c_fc, mlp.c_proj)
    assert all(p.ndim == 2 for p in muon_p)
    assert len(emb_p) == 1 and len(head_p) == 1 and len(sc_p) == 3

    # Verify Muon step runs cleanly (uncompiled fallback check via direct call)
    opt = Muon(muon_p, lr=0.01)
    opt.step()


if __name__ == "__main__":
    test_dual_covariance_matches_gram()
    test_vn_and_renyi2_increase_rank()
    test_schedule()
    test_tiny_model_and_taps_and_muon()
    print("ALL UNIT TESTS PASSED")
