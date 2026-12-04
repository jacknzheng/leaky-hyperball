"""CPU unit tests for Slow-EMA-SOAP-Muon (#44 surgical swap) and its 33-metric diagnostic suite."""

import copy
import math
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "activation-soap-muon44"))

import train_slow_ema_soap_muon44 as mod
import diagnostics as diag_mod
import train_act_soap_muon44 as ref_mod


def test_exact_track3_44_parity():
    """beta_s=0, beta_l=beta_r=0.90, v_gamma=0, s_source='momentum' must match Track 3 #44 grad_soap."""
    torch.manual_seed(7)
    m_new = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    for name, p in m_new.named_parameters():
        if "proj" in name:
            p.data.zero_()
    m_ref = ref_mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    m_ref.load_state_dict(copy.deepcopy(m_new.state_dict()))

    opt_new = mod.Muon(
        [(n, p) for n, p in m_new.blocks.named_parameters() if p.ndim >= 2],
        lr=0.0375,
        mu=0.95,
        beta_s=0.0,
        beta_l=0.90,
        beta_r=0.90,
        beta2=0.90,
        v_gamma=0.0,
        cov_gamma=0.0,
        s_source="momentum",
        update_basis_before_step=False,
    )
    aux_new = torch.optim.AdamW([m_new.embed.weight, m_new.proj.weight], lr=0.01)
    opt_ref = ref_mod.Muon(
        [(n, p) for n, p in m_ref.blocks.named_parameters() if p.ndim >= 2],
        lr=0.0375,
        mu=0.95,
        use_act_whitening=False,
        v_gamma=0.0,
        col_cov_gamma=0.0,
    )
    aux_ref = torch.optim.AdamW([m_ref.embed.weight, m_ref.proj.weight], lr=0.01)

    init_fc = m_new.blocks[0].mlp.fc.weight.detach().clone()
    for _ in range(6):
        x = torch.randint(0, 128, (4, 16))
        y = torch.randint(0, 128, (4, 16))
        m_new(x, y).backward()
        m_ref(x, y).backward()
        opt_new.step()
        aux_new.step()
        opt_ref.step()
        aux_ref.step()
        m_new.zero_grad(set_to_none=True)
        m_ref.zero_grad(set_to_none=True)

    fc_moved = (m_new.blocks[0].mlp.fc.weight.detach() - init_fc).abs().max().item()
    assert fc_moved > 0.0, "Block weights never updated!"
    max_diff = max(
        (p1.float() - p2.float()).abs().max().item()
        for p1, p2 in zip(m_new.parameters(), m_ref.parameters())
    )
    assert max_diff < 1e-4, f"Expected parity with Track 3 #44 grad_soap, max param diff={max_diff}"
    print(f"[PASS] exact Track 3 #44 grad_soap parity (fc_moved={fc_moved:.3e}, max_param_diff={max_diff:.2e})")


def test_boxed_rule_algebra_and_s_source():
    """Verify H_t, L_t, R_t, S_t (raw_grad vs momentum), and trace-scaled ridge."""
    torch.manual_seed(11)
    m, n = 16, 24
    beta_s, beta_l, beta_r, beta2, v_gamma = 0.90, 0.95, 0.98, 0.90, 0.01
    state = dict(
        basis_ema=torch.zeros(m, n),
        exp_avg_sq=torch.zeros(m, n),
        row_gg=torch.zeros(m, m),
        col_gg=torch.zeros(n, n),
        q_row=None,
        q_col=None,
        soap_step=0,
    )
    g1 = torch.randn(m, n)
    g2 = torch.randn(m, n)
    m2 = 0.9 * g1 + 0.1 * g2

    bdiag1, h1 = mod.soap_update_preconditioner(
        g1, state, beta_s=beta_s, beta_l=beta_l, beta_r=beta_r, collect_diag=True
    )
    h1_expected = (1.0 - beta_s) * g1
    assert torch.allclose(state["basis_ema"], h1_expected, atol=1e-6)
    assert torch.allclose(h1, h1_expected, atol=1e-6)
    assert torch.allclose(state["row_gg"], (1.0 - beta_l) * (h1_expected @ h1_expected.T), atol=1e-6)
    assert torch.allclose(state["col_gg"], (1.0 - beta_r) * (h1_expected.T @ h1_expected), atol=1e-6)
    assert bdiag1["row_gram_perturbation"] is None  # step 0 had zero row_gg

    q_row, q_col = state["q_row"], state["q_col"]
    pre, ndiag = mod.soap_precondition_momentum(
        m2, g2, state, beta2=beta2, v_gamma=v_gamma, s_source="raw_grad", collect_diag=True
    )
    expected_s = (1.0 - beta2) * (q_row.T @ g2 @ q_col).square()
    assert torch.allclose(state["exp_avg_sq"], expected_s, atol=1e-6)
    r_in = mod.gram_frobenius_norm_estimate(m2).item()
    r_out = mod.gram_frobenius_norm_estimate(pre).item()
    assert abs(r_in - r_out) / r_in < 1e-4
    assert len(ndiag["snr_decile_energy"]) == 10
    assert abs(sum(ndiag["snr_decile_energy"]) - 1.0) < 1e-5

    bdiag2, _ = mod.soap_update_preconditioner(
        g2, state, beta_s=beta_s, beta_l=beta_l, beta_r=beta_r, collect_diag=True
    )
    assert (state["q_row"].T @ state["q_row"] - torch.eye(m)).abs().max().item() < 1e-5
    assert (state["q_col"].T @ state["q_col"] - torch.eye(n)).abs().max().item() < 1e-5
    assert bdiag2["row_gram_perturbation"] is not None and bdiag2["row_gram_perturbation"] > 0.0
    assert bdiag2["second_moment_inconsistency"] is not None and bdiag2["second_moment_inconsistency"] >= 0.0
    print(
        f"[PASS] boxed rule algebra + QR tracking "
        f"(gram_pert_r={bdiag2['row_gram_perturbation']:.3f}, s_inc={bdiag2['second_moment_inconsistency']:.3f})"
    )


def test_diagnostic_identities():
    """Verify exact mathematical identities for subspace drift, activation change, T_t(S), and entropy rank."""
    torch.manual_seed(99)
    # 1. Top-k subspace drift identity vs explicit projector difference
    d = 32
    u1, _ = torch.linalg.qr(torch.randn(d, d))
    u2, _ = torch.linalg.qr(u1 + 0.15 * torch.randn(d, d))
    bchange = diag_mod.compute_basis_change_metrics(u1, u2)
    for k in (8, 32):
        p1 = u1[:, :k] @ u1[:, :k].T
        p2 = u2[:, :k] @ u2[:, :k].T
        direct = float((p2 - p1).norm().item() / math.sqrt(2.0 * k))
        got = bchange["subspace_drift"][f"k{k}"]
        assert abs(direct - got) < 1e-5, f"Subspace drift mismatch k={k}: {direct} vs {got}"

    # 2. Exact relative activation change ||delta_W X^T||_F / ||W X^T||_F via Gram C_X
    x = torch.randn(128, 24)
    w = torch.randn(16, 24)
    dw = 0.05 * torch.randn(16, 24)
    cx = (x.T @ x) / x.size(0)
    direct_act = float((x @ dw.T).norm().item() / (x @ w.T).norm().item())
    gram_act = diag_mod.compute_relative_activation_change(w, dw, cx)
    assert abs(direct_act - gram_act) < 1e-5, f"Activation change mismatch: {direct_act} vs {gram_act}"

    # 3. Second-moment inconsistency: 0 under sign flips, >0 under rotation
    v1, _ = torch.linalg.qr(torch.randn(24, 24))
    signs = torch.where(torch.randn(d) > 0, 1.0, -1.0)
    u1_flipped = u1 * signs[None, :]
    s_mat = torch.rand(d, 24) + 0.1
    inc_flip = diag_mod.compute_second_moment_inconsistency(u1, v1, u1_flipped, v1, s_mat)
    assert inc_flip < 1e-6, f"Expected 0 inconsistency under sign flip, got {inc_flip}"
    inc_rot = diag_mod.compute_second_moment_inconsistency(u1, v1, u2, v1, s_mat)
    assert inc_rot > 1e-3, f"Expected nonzero inconsistency under rotation, got {inc_rot}"

    # 4. Entropy effective rank == k for uniform rank-k PSD matrix
    k_rank = 6
    q_k, _ = torch.linalg.qr(torch.randn(d, k_rank))
    psd_k = q_k @ q_k.T
    spec = diag_mod.compute_gram_spectrum_metrics(psd_k)
    assert abs(spec["eff_rank"] - k_rank) < 1e-4, f"Expected eff_rank={k_rank}, got {spec['eff_rank']}"
    assert abs(spec["numerical_rank_frac"] - (k_rank / d)) < 1e-6

    print(
        f"[PASS] exact diagnostic identities (subspace_drift_err<1e-5, act_gram_err<1e-5, "
        f"sign_flip_inc={inc_flip:.1e}, entropy_rank={spec['eff_rank']:.4f})"
    )


def test_denoising_subspace_recovery():
    """On a noisy low-rank gradient stream, H_t basis should recover signal subspace better than raw G_t."""
    torch.manual_seed(123)
    d = 32
    rank = 4
    true_u, _ = torch.linalg.qr(torch.randn(d, rank))
    true_v, _ = torch.linalg.qr(torch.randn(d, rank))

    def run_stream(beta_s, beta_lr):
        state = dict(
            basis_ema=torch.zeros(d, d),
            exp_avg_sq=torch.zeros(d, d),
            row_gg=torch.zeros(d, d),
            col_gg=torch.zeros(d, d),
            q_row=None,
            q_col=None,
            soap_step=0,
        )
        gen = torch.Generator().manual_seed(999)
        for _ in range(80):
            coeff = torch.diag(torch.tensor([4.0, 3.0, 2.0, 1.5]))
            signal = true_u @ coeff @ true_v.T
            noise = 1.5 * torch.randn((d, d), generator=gen)
            g = signal + noise
            mod.soap_update_preconditioner(g, state, beta_s=beta_s, beta_l=beta_lr, beta_r=beta_lr)
        proj = state["q_row"][:, :rank].T @ true_u
        return float((proj * proj).sum().item() / rank)

    cap_raw = run_stream(beta_s=0.0, beta_lr=0.90)
    cap_ema = run_stream(beta_s=0.90, beta_lr=0.95)
    assert cap_ema > cap_raw, f"Expected H_t basis ({cap_ema:.4f}) > raw G_t basis ({cap_raw:.4f})"
    print(f"[PASS] noisy subspace recovery: raw G_t={cap_raw:.4f} vs H_t EMA={cap_ema:.4f}")


def test_zero_perturbation_and_all_33_metrics():
    """Verify probe + 33-metric diagnostics leave training trajectory bit-for-bit identical and populate every metric."""
    torch.manual_seed(42)
    m_diag = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    for name, p in m_diag.named_parameters():
        if "proj" in name:
            p.data.zero_()
    m_clean = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    m_clean.load_state_dict(copy.deepcopy(m_diag.state_dict()))

    def make_opts(model):
        opt = mod.Muon(
            [(n, p) for n, p in model.blocks.named_parameters() if p.ndim >= 2],
            lr=0.0375,
            mu=0.95,
            beta_s=0.90,
            beta_l=0.95,
            beta_r=0.95,
            v_gamma=0.01,
            s_source="raw_grad",
        )
        for p in opt.param_groups[0]["params"]:
            p.owner = 0
        aux = torch.optim.AdamW([model.embed.weight, model.proj.weight], lr=0.01)
        return opt, aux

    opt_diag, aux_diag = make_opts(m_diag)
    opt_clean, aux_clean = make_opts(m_clean)
    soap_list = [p for p in opt_diag.param_groups[0]["params"] if p in opt_diag.soap_params]

    probe_x = torch.randint(0, 128, (4, 16))
    probe_y = torch.randint(0, 128, (4, 16))

    last_summary = None
    for step in range(6):
        x = torch.randint(0, 128, (4, 16))
        y = torch.randint(0, 128, (4, 16))

        loss_d = m_diag(x, y)
        loss_d.backward()
        if step in (3, 5):
            mod.collect_probe_signals(
                model=m_diag,
                soap_params=soap_list,
                probe_inputs=probe_x,
                probe_targets=probe_y,
                mbs=2,
                train_batch_size=4 * 16,
            )
            opt_diag.collect_diag = True
        opt_diag.step()
        opt_diag.collect_diag = False
        aux_diag.step()
        m_diag.zero_grad(set_to_none=True)

        if step == 5:
            assert len(opt_diag.last_matrix_diagnostics) == len(soap_list)
            last_summary = diag_mod.aggregate_step_diagnostics(
                opt_diag.last_matrix_diagnostics,
                run_id="unit-test",
                step=step + 1,
                train_loss=float(loss_d.item() / (4 * 16)),
                lr=0.0375,
                mu=0.95,
                step_ms=10.0,
            )

        loss_c = m_clean(x, y)
        loss_c.backward()
        opt_clean.step()
        aux_clean.step()
        m_clean.zero_grad(set_to_none=True)

    # Bit-for-bit zero perturbation check
    max_diff = max(
        (p1.float() - p2.float()).abs().max().item()
        for p1, p2 in zip(m_diag.parameters(), m_clean.parameters())
    )
    assert max_diff == 0.0, f"Probe diagnostics perturbed training weights! max_diff={max_diff}"

    # Verify every single scalar summary metric and SNR decile vector is populated and finite
    assert last_summary is not None
    missing = []
    for k in diag_mod.SCALAR_SUMMARY_KEYS:
        val = last_summary.get(f"med_{k}")
        if val is None or not math.isfinite(val):
            missing.append(k)
    assert not missing, f"Missing or non-finite diagnostic metrics: {missing}"
    assert last_summary["mean_snr_decile_energy"] is not None
    assert len(last_summary["mean_snr_decile_energy"]) == 10
    assert abs(sum(last_summary["mean_snr_decile_energy"]) - 1.0) < 1e-5
    for rec in opt_diag.last_matrix_diagnostics:
        assert rec["row_spectrum_norm"] is not None and len(rec["row_spectrum_norm"]) > 0
        assert rec["col_spectrum_norm"] is not None and len(rec["col_spectrum_norm"]) > 0
        assert rec["row_cond_number"] is not None and math.isfinite(rec["row_cond_number"])
        assert rec["col_cond_number"] is not None and math.isfinite(rec["col_cond_number"])

    print(
        f"[PASS] zero-perturbation probe (max_diff={max_diff:.1e}) & all {len(diag_mod.SCALAR_SUMMARY_KEYS)} "
        f"summary metrics + spectra + SNR deciles populated "
        f"(indepCos={last_summary['med_soap_indep_grad_cosine']:.3f}, "
        f"dAct={last_summary['med_rel_activation_change']:.3e}, "
        f"er_r={last_summary['med_row_eff_rank']:.1f})"
    )


if __name__ == "__main__":
    test_exact_track3_44_parity()
    test_boxed_rule_algebra_and_s_source()
    test_diagnostic_identities()
    test_denoising_subspace_recovery()
    test_zero_perturbation_and_all_33_metrics()
    print("ALL UNIT TESTS PASSED")
