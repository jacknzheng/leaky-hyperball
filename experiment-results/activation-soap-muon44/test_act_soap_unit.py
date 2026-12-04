"""CPU unit tests for Activation-SOAP-Muon (#44 surgical swap)."""

import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_act_soap_muon44 as mod


def test_damp_covariance_and_eigenbasis():
    torch.manual_seed(0)
    # Rank-deficient PSD matrix (simulating dead ReLU^2 channels)
    X = torch.randn(64, 32)
    X[:, -8:] = 0.0
    cov = (X.T @ X) / len(X)
    damped = mod.damp_covariance(cov, cov_gamma=0.2, eps=1e-8)
    eigs = torch.linalg.eigvalsh(damped)
    assert torch.isfinite(eigs).all() and eigs.min().item() > 0.0, f"Expected strictly PD, got min eig {eigs.min()}"

    q = mod.soap_eigenbasis(cov, cov_gamma=0.2)
    ident = q.T @ q
    err = (ident - torch.eye(32)).abs().max().item()
    assert err < 1e-5, f"Eigenbasis not orthonormal: max err {err}"
    print(f"[PASS] damp_covariance + soap_eigenbasis (min_eig={eigs.min():.4f}, orth_err={err:.2e})")


def test_soap_basis_qr_and_v_gamma():
    torch.manual_seed(1)
    row_gg = torch.randn(16, 16)
    row_gg = row_gg @ row_gg.T
    X = torch.randn(32, 24)
    X[:, -6:] = 0.0
    col_gg = (X.T @ X) / len(X)

    q_row = mod.soap_eigenbasis(row_gg)
    q_col = mod.soap_eigenbasis(col_gg, cov_gamma=0.2)
    exp_avg_sq = torch.rand(16, 24)
    q_row2, q_col2, exp_avg_sq2 = mod.soap_basis_qr(row_gg, col_gg, q_row, q_col, exp_avg_sq, col_cov_gamma=0.2)
    assert torch.isfinite(q_row2).all() and torch.isfinite(q_col2).all()
    assert (q_col2.T @ q_col2 - torch.eye(24)).abs().max().item() < 1e-5

    state = dict(q_row=q_row2, q_col=q_col2, exp_avg_sq=torch.zeros(16, 24))
    upd = torch.randn(16, 24)
    pre = mod.soap_precondition_momentum(upd, state, v_gamma=0.01)
    assert torch.isfinite(pre).all()
    # Norm preservation check
    r_in = mod.gram_frobenius_norm_estimate(upd).item()
    r_out = mod.gram_frobenius_norm_estimate(pre).item()
    assert abs(r_in - r_out) / r_in < 1e-4, f"Norm mismatch: {r_in} vs {r_out}"
    print(f"[PASS] soap_basis_qr + trace-scaled V_hat damping (norm ratio={r_out/r_in:.6f})")


def test_tiny_gpt_act_soap_steps():
    torch.manual_seed(42)
    model = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    # Zero proj weights just like Track 3 #44
    for name, p in model.named_parameters():
        if "proj" in name:
            p.data.zero_()
    opt_muon = mod.Muon(
        [(n, p) for n, p in model.blocks.named_parameters() if p.ndim >= 2],
        lr=0.0375,
        mu=0.95,
        use_act_whitening=True,
        v_gamma=0.01,
        col_cov_gamma=0.2,
    )
    for p in opt_muon.param_groups[0]["params"]:
        p.owner = 0

    for step in range(4):
        x = torch.randint(0, 128, (4, 16))
        y = torch.randint(0, 128, (4, 16))
        mod.collect_act = True
        with torch.no_grad():
            model.forward(x, y)
        mod.collect_act = False

        # Verify shared QKV activation covariance is identical across q, k, v
        blk = model.blocks[0]
        assert torch.allclose(blk.attn.q.weight.current_act_cov, blk.attn.k.weight.current_act_cov)
        assert torch.allclose(blk.attn.q.weight.current_act_cov, blk.attn.v.weight.current_act_cov)

        loss = model(x, y)
        loss.backward()
        opt_muon.step()
        model.zero_grad(set_to_none=True)
        for p in opt_muon.param_groups[0]["params"]:
            assert not hasattr(p, "current_act_cov"), "current_act_cov was not consumed/deleted!"
            assert torch.isfinite(p).all(), "Non-finite parameter!"
    print(f"[PASS] 4-step tiny GPT Activation-SOAP-MuonH loop (final loss={loss.item():.4f})")


if __name__ == "__main__":
    test_damp_covariance_and_eigenbasis()
    test_soap_basis_qr_and_v_gamma()
    test_tiny_gpt_act_soap_steps()
    print("ALL UNIT TESTS PASSED")
