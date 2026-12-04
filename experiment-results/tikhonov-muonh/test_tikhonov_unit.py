"""Fast CPU unit tests for Newton-Muon Tikhonov gain math and equivalence inside msign."""

import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_tikhonov import compute_preconditioner_gains, zeropower_via_newtonschulz5


def test_tikhonov_equivalence():
    torch.manual_seed(42)
    d = 64
    A = torch.randn(d, d)
    # Create spiky PSD covariance mimicking real transformer activations
    U, _ = torch.linalg.qr(A)
    eigs = torch.logspace(-4, 2, d)
    cov = (U * eigs) @ U.T
    cov = 0.5 * (cov + cov.T)

    gamma = 0.2
    eps = 1e-8
    mean_eig = cov.diagonal().mean()
    ridge = gamma * mean_eig + eps
    damped = cov + ridge * torch.eye(d)

    # Exact matrix inverse and inverse square root of damped covariance
    exact_inv = torch.linalg.inv(damped)
    vals_d, vecs_d = torch.linalg.eigh(damped)
    exact_inv_sqrt = (vecs_d * vals_d.rsqrt()) @ vecs_d.T

    # Our relative-eigenvalue gain formulation
    vals, vecs = torch.linalg.eigh(cov)
    _, gains_sqrt = compute_preconditioner_gains(vals, mean_eig, "tikhonov_inv_sqrt", gamma=gamma, eps=eps)
    B_sqrt = (vecs * gains_sqrt) @ vecs.T

    _, gains_inv = compute_preconditioner_gains(vals, mean_eig, "tikhonov_inv", gamma=gamma, eps=eps)
    B_inv = (vecs * gains_inv) @ vecs.T

    # Check exact proportionality: B_sqrt == mean_eig^{0.5} * exact_inv_sqrt, B_inv == mean_eig * exact_inv
    err_sqrt = (B_sqrt - (mean_eig ** 0.5) * exact_inv_sqrt).abs().max().item()
    err_inv = (B_inv - mean_eig * exact_inv).abs().max().item()
    assert err_sqrt < 1e-4, f"inv_sqrt mismatch: {err_sqrt}"
    assert err_inv < 1e-4, f"inv mismatch: {err_inv}"

    # Check invariance inside zeropower_via_newtonschulz5 (scale-invariant msign)
    M = torch.randn(32, d)
    msign_ours_sqrt = zeropower_via_newtonschulz5(M @ B_sqrt)
    msign_exact_sqrt = zeropower_via_newtonschulz5(M @ exact_inv_sqrt)
    diff_sqrt = (msign_ours_sqrt - msign_exact_sqrt).float().abs().max().item()
    assert diff_sqrt < 1e-2, f"msign inv_sqrt diff too large: {diff_sqrt}"

    msign_ours_inv = zeropower_via_newtonschulz5(M @ B_inv)
    msign_exact_inv = zeropower_via_newtonschulz5(M @ exact_inv)
    diff_inv = (msign_ours_inv - msign_exact_inv).float().abs().max().item()
    assert diff_inv < 1e-2, f"msign inv diff too large: {diff_inv}"

    # Check zero covariance edge case
    zero_vals = torch.zeros(d)
    zero_avg = torch.tensor(0.0)
    for mode in ("spike_capped", "tikhonov_inv_sqrt", "tikhonov_inv"):
        _, g = compute_preconditioner_gains(zero_vals, zero_avg, mode, gamma=gamma, eps=eps)
        assert torch.allclose(g, torch.ones(d)), f"Zero cov failed for {mode}: {g}"

    # Check tiny negative numerical eigenvalues from eigh
    neg_vals = torch.tensor([-1e-7, 0.0, 1.0, 100.0])
    avg = neg_vals.mean()
    for mode in ("tikhonov_inv_sqrt", "tikhonov_inv"):
        _, g = compute_preconditioner_gains(neg_vals, avg, mode, gamma=gamma, eps=eps)
        assert torch.isfinite(g).all() and (g > 0).all(), f"Negative eig failed for {mode}: {g}"

    print(
        f"ALL UNIT TESTS PASSED: err_sqrt={err_sqrt:.2e}, err_inv={err_inv:.2e}, "
        f"msign_diff_sqrt={diff_sqrt:.2e}, msign_diff_inv={diff_inv:.2e}, "
        f"gain_range_sqrt=[{gains_sqrt.min():.3f}, {gains_sqrt.max():.3f}], "
        f"gain_range_inv=[{gains_inv.min():.3f}, {gains_inv.max():.3f}]"
    )


if __name__ == "__main__":
    test_tikhonov_equivalence()
