"""
diagnostics.py

Comprehensive 33-metric diagnostic suite for comparing SOAP basis variants
(standard G_t G_t^T SOAP vs. Slow-EMA H_t H_t^T SOAP vs. Activation SOAP):

Categories covered:
  1. Performance:        val_loss, train_loss (logged by trainer)
  2. Basis stability:    eigenvector_rotation, topk_subspace_drift, gram_perturbation,
                         relative_eigengaps, second_moment_inconsistency
  3. Signal conc.:       diag_momentum_energy, diag_grad_energy, diag_slow_momentum_energy,
                         topk_coord_energy, indep_grad_alignment
  4. Rank collapse:      gram_eig_spectrum, eff_rank (Shannon entropy), numerical_rank,
                         condition_number
  5. Noise suppression:  coord_snr_proxy, update_energy_by_snr_decile, offdiag_update_energy,
                         damping_dominated_frac, precond_amplification, update_stable_rank
  6. Non-stationarity:   slow_momentum_norm, fast_momentum_norm, slow_fast_alignment,
                         slow_grad_alignment
  7. Optimization:       weight_norm, grad_norm, weight_stable_rank, rel_update_mag,
                         radial_update_alignment, rel_activation_change, descent_efficiency
"""

import math
import statistics
from typing import Optional

import torch
from torch import Tensor


SUBSPACE_KS = (8, 32, 128)
COORD_TOP_KS = (64, 256, 1024)
SPECTRUM_NUM_POINTS = 16


def _safe_cosine(a: Tensor, b: Tensor, eps: float = 1e-12) -> Optional[float]:
    a_f = a.float()
    b_f = b.float()
    denom = float((a_f.norm() * b_f.norm()).item())
    if denom <= eps or not math.isfinite(denom):
        return None
    return float(((a_f * b_f).sum().item()) / denom)


def _stable_rank(mat: Tensor, eps: float = 1e-12) -> Optional[float]:
    """||M||_F^2 / ||M||_op^2."""
    m = mat.float()
    frob_sq = float((m * m).sum().item())
    if frob_sq <= eps * eps:
        return None
    op = float(torch.linalg.matrix_norm(m, ord=2).item())
    if op <= eps or not math.isfinite(op):
        return None
    return frob_sq / (op * op)


def _diag_energy_fraction(mat_rot: Tensor, eps: float = 1e-30) -> Optional[float]:
    """||diag(M_tilde)||_2^2 / ||M_tilde||_F^2."""
    m = mat_rot.float()
    total = float((m * m).sum().item())
    if total <= eps:
        return None
    diag = torch.diagonal(m)
    return float((diag * diag).sum().item() / total)


def _topk_coord_energy(mat_rot: Tensor, eps: float = 1e-30) -> dict:
    """Energy fraction in the largest k entries (and top 1% / 5%) of M_tilde."""
    sq = mat_rot.float().square().reshape(-1)
    total = float(sq.sum().item())
    n = sq.numel()
    if total <= eps or n == 0:
        return {
            **{f"k{k}": None for k in COORD_TOP_KS},
            "top_1pct": None,
            "top_5pct": None,
        }
    k_1pct = max(1, int(round(0.01 * n)))
    k_5pct = max(1, int(round(0.05 * n)))
    max_k = min(n, max(*COORD_TOP_KS, k_1pct, k_5pct))
    vals, _ = torch.topk(sq, max_k, largest=True, sorted=True)
    csum = torch.cumsum(vals, dim=0)
    out = {}
    for k in COORD_TOP_KS:
        kk = min(k, max_k)
        out[f"k{k}"] = float(csum[kk - 1].item() / total)
    out["top_1pct"] = float(csum[min(k_1pct, max_k) - 1].item() / total)
    out["top_5pct"] = float(csum[min(k_5pct, max_k) - 1].item() / total)
    return out


def compute_gram_spectrum_metrics(mat: Tensor, eps: float = 1e-30) -> dict:
    """Exact eigenvalue spectrum, Shannon entropy effective rank, numerical rank,
    condition number, and relative eigengaps for PSD Gram matrix M."""
    m = mat.float()
    d = m.size(0)
    m_sym = 0.5 * (m + m.T)
    try:
        eigs = torch.linalg.eigvalsh(m_sym)
    except RuntimeError:
        eigs = torch.linalg.eigvalsh(m_sym.double()).float()
    eigs = torch.flip(eigs, [0]).clamp_min(0.0)  # descending: lambda_1 >= ... >= lambda_d >= 0
    lam_max = float(eigs[0].item())
    if lam_max <= eps:
        return dict(
            eff_rank=0.0,
            eff_rank_frac=0.0,
            numerical_rank_frac=0.0,
            cond_number=None,
            log10_cond_number=None,
            eigengap_top1=None,
            eigengap_top8_mean=None,
            eigengap_top32_mean=None,
            eigengap_median=None,
            spectrum_norm=None,
        )

    # Shannon entropy effective rank: exp(-sum p_i log p_i)
    lam_sum = float(eigs.sum().item())
    p = eigs / max(lam_sum, eps)
    pos = p[p > 0.0]
    entropy = float(-(pos * pos.log()).sum().item())
    eff_rank = float(math.exp(entropy))

    # Numerical rank: fraction of eigenvalues > 1e-6 * lambda_max
    num_rank_frac = float((eigs > (1e-6 * lam_max)).float().mean().item())

    # Condition number: lambda_max / lambda_min
    lam_min = float(eigs[-1].item())
    cond = lam_max / max(lam_min, eps)
    log10_cond = math.log10(cond)

    # Relative eigengaps: (lambda_i - lambda_{i+1}) / lambda_1
    gaps = (eigs[:-1] - eigs[1:]) / lam_max
    g_top1 = float(gaps[0].item()) if gaps.numel() >= 1 else None
    g_top8 = float(gaps[: min(8, gaps.numel())].mean().item()) if gaps.numel() >= 1 else None
    g_top32 = float(gaps[: min(32, gaps.numel())].mean().item()) if gaps.numel() >= 1 else None
    g_med = float(gaps.median().item()) if gaps.numel() >= 1 else None

    # Compact 16-point log-spaced normalized spectrum lambda_i / lambda_max
    idx = torch.unique(
        torch.round(
            torch.logspace(0.0, math.log10(float(d)), steps=min(SPECTRUM_NUM_POINTS, d), base=10.0)
        ).long()
        - 1
    ).clamp(0, d - 1)
    spectrum_norm = [float((eigs[i] / lam_max).item()) for i in idx.tolist()]

    return dict(
        eff_rank=eff_rank,
        eff_rank_frac=eff_rank / d,
        numerical_rank_frac=num_rank_frac,
        cond_number=cond,
        log10_cond_number=log10_cond,
        eigengap_top1=g_top1,
        eigengap_top8_mean=g_top8,
        eigengap_top32_mean=g_top32,
        eigengap_median=g_med,
        spectrum_norm=spectrum_norm,
    )


def compute_basis_change_metrics(
    q_prev_sorted: Optional[Tensor],
    q_new: Tensor,
) -> dict:
    """Eigenvector rotation 1 - (u_{i,t}^T u_{i,t-1})^2 and top-k subspace drift."""
    if q_prev_sorted is None:
        return dict(
            eigvec_rot_mean=None,
            eigvec_rot_median=None,
            eigvec_rot_top16_mean=None,
            subspace_drift={f"k{k}": None for k in SUBSPACE_KS},
        )
    qp = q_prev_sorted.float()
    qn = q_new.float()
    d = qn.size(0)

    # Eigenvector rotation: 1 - (u_{i,t}^T u_{i,t-1})^2
    dot_sq = (qp * qn).sum(dim=0).square().clamp(0.0, 1.0)
    rot = 1.0 - dot_sq
    rot_mean = float(rot.mean().item())
    rot_med = float(rot.median().item())
    rot_top16 = float(rot[: min(16, d)].mean().item())

    # Top-k subspace drift: ||U_{k,t} U_{k,t}^T - U_{k,t-1} U_{k,t-1}^T||_F / sqrt(2k)
    # Exact identity: sqrt(max(0, 1 - ||U_{k,t}^T U_{k,t-1}||_F^2 / k))
    drifts = {}
    for k in SUBSPACE_KS:
        kk = min(k, d)
        overlap = qn[:, :kk].T @ qp[:, :kk]
        val = max(0.0, 1.0 - float((overlap * overlap).sum().item()) / kk)
        drifts[f"k{k}"] = math.sqrt(val)

    return dict(
        eigvec_rot_mean=rot_mean,
        eigvec_rot_median=rot_med,
        eigvec_rot_top16_mean=rot_top16,
        subspace_drift=drifts,
    )


def compute_second_moment_inconsistency(
    q_row_prev_sorted: Optional[Tensor],
    q_col_prev_sorted: Optional[Tensor],
    q_row_new: Tensor,
    q_col_new: Tensor,
    s_prev_sorted: Tensor,
    eps: float = 1e-30,
) -> Optional[float]:
    """||T_t(S_{t-1}) - S_{t-1}||_F / ||S_{t-1}||_F.

    Under SOAP's diagonal-variance assumption in (U_{t-1}, V_{t-1}), rotating to
    (U_t, V_t) via P_U = U_t^T U_{t-1}, P_V = V_t^T V_{t-1} transforms S_{t-1} to:
        T_t(S_{t-1}) = (P_U^{odot 2}) @ S_{t-1} @ (P_V^{odot 2})^T
    """
    if q_row_prev_sorted is None or q_col_prev_sorted is None:
        return None
    s = s_prev_sorted.float()
    s_norm = float(s.norm().item())
    if s_norm <= eps:
        return None
    p_u_sq = (q_row_new.float().T @ q_row_prev_sorted.float()).square()
    p_v_sq = (q_col_new.float().T @ q_col_prev_sorted.float()).square()
    s_transformed = p_u_sq @ s @ p_v_sq.T
    return float((s_transformed - s).norm().item() / s_norm)


def compute_noise_suppression_metrics(
    projected_m: Optional[Tensor],
    s_t: Optional[Tensor],
    denom: Optional[Tensor],
    v_gamma: float,
    eps: float = 1e-8,
) -> dict:
    """All 6 noise-suppression metrics computed in the active SOAP eigenbasis."""
    if projected_m is None or s_t is None or denom is None:
        return dict(
            snr_mean=None,
            snr_median=None,
            snr_p90=None,
            snr_decile_energy=None,
            offdiag_update_energy=None,
            damping_dominated_frac=None,
            precond_amp_max_over_median=None,
            precond_amp_p99_over_median=None,
            soap_update_stable_rank=None,
        )

    m_t = projected_m.float()
    s = s_t.float()
    den = denom.float()
    d_tilde = m_t / den

    # Coordinate SNR proxy: M_tilde_{ij}^2 / (S_{ij} + eps^2)
    snr = m_t.square() / (s + eps * eps)
    snr_flat = snr.reshape(-1)
    snr_mean = float(snr_flat.mean().item())
    snr_med = float(snr_flat.median().item())
    snr_p90 = float(torch.quantile(snr_flat, 0.90).item())

    # Update energy by SNR decile (10 bins, decile 0 = lowest SNR, decile 9 = highest SNR)
    d_sq_flat = d_tilde.square().reshape(-1)
    d_total = float(d_sq_flat.sum().item())
    if d_total > 1e-30:
        order = torch.argsort(snr_flat, descending=False)
        d_sq_sorted = d_sq_flat.index_select(0, order)
        n = d_sq_sorted.numel()
        deciles = []
        for b in range(10):
            lo = (b * n) // 10
            hi = ((b + 1) * n) // 10
            deciles.append(float(d_sq_sorted[lo:hi].sum().item() / d_total))
    else:
        deciles = None

    # Off-diagonal update energy: 1 - ||diag(D_tilde)||_2^2 / ||D_tilde||_F^2
    diag_d_frac = _diag_energy_fraction(d_tilde)
    offdiag_d = (1.0 - diag_d_frac) if diag_d_frac is not None else None

    # Damping-dominated fraction: frac(S_{ij} < gamma * mean(S_t))
    if v_gamma > 0.0:
        s_bar = s.mean()
        damp_frac = float((s < (v_gamma * s_bar)).float().mean().item())
    else:
        damp_frac = 0.0

    # Preconditioner amplification: max / median of (S_t + gamma S_bar + eps^2)^(-1/2)
    inv_den = (1.0 / den.clamp_min(1e-30)).reshape(-1)
    inv_med = float(inv_den.median().item())
    if inv_med > 1e-30:
        amp_max_med = float(inv_den.max().item() / inv_med)
        amp_p99_med = float(torch.quantile(inv_den, 0.99).item() / inv_med)
    else:
        amp_max_med = None
        amp_p99_med = None

    # Update stable rank: ||D_t||_F^2 / ||D_t||_op^2 (invariant to orthogonal rotation & scaling)
    d_srank = _stable_rank(d_tilde)

    return dict(
        snr_mean=snr_mean,
        snr_median=snr_med,
        snr_p90=snr_p90,
        snr_decile_energy=deciles,
        offdiag_update_energy=offdiag_d,
        damping_dominated_frac=damp_frac,
        precond_amp_max_over_median=amp_max_med,
        precond_amp_p99_over_median=amp_p99_med,
        soap_update_stable_rank=d_srank,
    )


def compute_relative_activation_change(
    w_before: Tensor,
    delta_w: Tensor,
    act_cov: Optional[Tensor],
    eps: float = 1e-30,
) -> Optional[float]:
    """Exact ||delta_W X^T||_F / ||W X^T||_F via input Gram C_X = X^T X / N."""
    if act_cov is None:
        return None
    w = w_before.float()
    dw = delta_w.float()
    cx = act_cov.float()
    num_sq = float(((dw @ cx) * dw).sum().item())
    den_sq = float(((w @ cx) * w).sum().item())
    if den_sq <= eps:
        return None
    return math.sqrt(max(0.0, num_sq) / den_sq)


def compute_matrix_diagnostics(
    *,
    name: str,
    step: int,
    lr: float,
    w_before: Tensor,
    delta_w: Tensor,
    grad: Tensor,
    fast_m: Tensor,
    slow_h: Tensor,
    soap_d: Optional[Tensor],
    q_row: Tensor,
    q_col: Tensor,
    row_gg: Tensor,
    col_gg: Tensor,
    basis_diag: dict,
    noise_diag: dict,
    indep_grad: Optional[Tensor] = None,
    probe_act_cov: Optional[Tensor] = None,
    trust_gate_val: Optional[float] = None,
    soap_raw_cosine: Optional[float] = None,
) -> dict:
    """Assemble all per-matrix diagnostic metrics for one hidden 2D weight matrix."""
    w_f = w_before.float()
    dw_f = delta_w.float()
    g_f = grad.float()
    m_f = fast_m.float()
    h_f = slow_h.float()
    q_r = q_row.float()
    q_c = q_col.float()

    # Actual effective update direction D_eff = -delta_w / lr (points along +G for descent)
    actual_d = -dw_f / max(lr, 1e-30)

    # Signal concentration in (U_t, V_t)
    m_tilde = q_r.T @ m_f @ q_c
    g_tilde = q_r.T @ g_f @ q_c
    h_tilde = q_r.T @ h_f @ q_c

    diag_m = _diag_energy_fraction(m_tilde)
    diag_g = _diag_energy_fraction(g_tilde)
    diag_h = _diag_energy_fraction(h_tilde)
    topk_m = _topk_coord_energy(m_tilde)

    # Independent gradient alignment
    soap_indep_cos = _safe_cosine(soap_d, indep_grad) if (soap_d is not None and indep_grad is not None) else None
    actual_indep_cos = _safe_cosine(actual_d, indep_grad) if indep_grad is not None else None

    # Rank collapse (exact eigvalsh on L_t and R_t)
    row_spec = compute_gram_spectrum_metrics(row_gg)
    col_spec = compute_gram_spectrum_metrics(col_gg)

    # Non-stationarity
    h_norm = float(h_f.norm().item())
    m_norm = float(m_f.norm().item())
    h_m_cos = _safe_cosine(h_f, m_f)
    h_g_cos = _safe_cosine(h_f, g_f)

    # Optimization metrics
    w_norm = float(w_f.norm().item())
    g_norm = float(g_f.norm().item())
    w_srank = _stable_rank(w_f)
    dw_norm = float(dw_f.norm().item())
    rel_upd_mag = (dw_norm / w_norm) if w_norm > 1e-12 else None
    soap_rel_upd_mag = (
        (lr * float(soap_d.float().norm().item()) / w_norm)
        if (soap_d is not None and w_norm > 1e-12)
        else None
    )
    soap_radial_cos = _safe_cosine(w_f, soap_d) if soap_d is not None else None
    actual_radial_cos = _safe_cosine(w_f, actual_d)
    rel_act_change = compute_relative_activation_change(w_f, dw_f, probe_act_cov)

    # Descent efficiency: <G_t, D_t>_F / ||D_t||_F
    if soap_d is not None:
        sd_f = soap_d.float()
        sd_norm = float(sd_f.norm().item())
        soap_desc_eff = float((g_f * sd_f).sum().item() / sd_norm) if sd_norm > 1e-12 else None
        soap_indep_desc_eff = (
            float((indep_grad.float() * sd_f).sum().item() / sd_norm)
            if (indep_grad is not None and sd_norm > 1e-12)
            else None
        )
    else:
        soap_desc_eff = None
        soap_indep_desc_eff = None

    ad_norm = float(actual_d.norm().item())
    actual_desc_eff = float((g_f * actual_d).sum().item() / ad_norm) if ad_norm > 1e-12 else None
    actual_indep_desc_eff = (
        float((indep_grad.float() * actual_d).sum().item() / ad_norm)
        if (indep_grad is not None and ad_norm > 1e-12)
        else None
    )

    return dict(
        step=int(step),
        name=name,
        shape=list(w_f.shape),
        # Basis stability
        row_eigvec_rot_mean=basis_diag["row_change"]["eigvec_rot_mean"],
        row_eigvec_rot_median=basis_diag["row_change"]["eigvec_rot_median"],
        row_eigvec_rot_top16_mean=basis_diag["row_change"]["eigvec_rot_top16_mean"],
        col_eigvec_rot_mean=basis_diag["col_change"]["eigvec_rot_mean"],
        col_eigvec_rot_median=basis_diag["col_change"]["eigvec_rot_median"],
        col_eigvec_rot_top16_mean=basis_diag["col_change"]["eigvec_rot_top16_mean"],
        row_subspace_drift_k8=basis_diag["row_change"]["subspace_drift"]["k8"],
        row_subspace_drift_k32=basis_diag["row_change"]["subspace_drift"]["k32"],
        row_subspace_drift_k128=basis_diag["row_change"]["subspace_drift"]["k128"],
        col_subspace_drift_k8=basis_diag["col_change"]["subspace_drift"]["k8"],
        col_subspace_drift_k32=basis_diag["col_change"]["subspace_drift"]["k32"],
        col_subspace_drift_k128=basis_diag["col_change"]["subspace_drift"]["k128"],
        row_gram_perturbation=basis_diag["row_gram_perturbation"],
        col_gram_perturbation=basis_diag["col_gram_perturbation"],
        row_eigengap_top1=row_spec["eigengap_top1"],
        row_eigengap_top8_mean=row_spec["eigengap_top8_mean"],
        row_eigengap_top32_mean=row_spec["eigengap_top32_mean"],
        row_eigengap_median=row_spec["eigengap_median"],
        col_eigengap_top1=col_spec["eigengap_top1"],
        col_eigengap_top8_mean=col_spec["eigengap_top8_mean"],
        col_eigengap_top32_mean=col_spec["eigengap_top32_mean"],
        col_eigengap_median=col_spec["eigengap_median"],
        second_moment_inconsistency=basis_diag["second_moment_inconsistency"],
        # Signal concentration
        diag_momentum_energy=diag_m,
        diag_grad_energy=diag_g,
        diag_slow_momentum_energy=diag_h,
        topk_coord_energy_k64=topk_m["k64"],
        topk_coord_energy_k256=topk_m["k256"],
        topk_coord_energy_k1024=topk_m["k1024"],
        topk_coord_energy_1pct=topk_m["top_1pct"],
        topk_coord_energy_5pct=topk_m["top_5pct"],
        soap_indep_grad_cosine=soap_indep_cos,
        actual_indep_grad_cosine=actual_indep_cos,
        # Rank collapse
        row_eff_rank=row_spec["eff_rank"],
        row_eff_rank_frac=row_spec["eff_rank_frac"],
        col_eff_rank=col_spec["eff_rank"],
        col_eff_rank_frac=col_spec["eff_rank_frac"],
        row_numerical_rank_frac=row_spec["numerical_rank_frac"],
        col_numerical_rank_frac=col_spec["numerical_rank_frac"],
        row_cond_number=row_spec["cond_number"],
        row_log10_cond_number=row_spec["log10_cond_number"],
        col_cond_number=col_spec["cond_number"],
        col_log10_cond_number=col_spec["log10_cond_number"],
        row_spectrum_norm=row_spec["spectrum_norm"],
        col_spectrum_norm=col_spec["spectrum_norm"],
        # Noise suppression
        snr_mean=noise_diag["snr_mean"],
        snr_median=noise_diag["snr_median"],
        snr_p90=noise_diag["snr_p90"],
        snr_decile_energy=noise_diag["snr_decile_energy"],
        offdiag_update_energy=noise_diag["offdiag_update_energy"],
        damping_dominated_frac=noise_diag["damping_dominated_frac"],
        precond_amp_max_over_median=noise_diag["precond_amp_max_over_median"],
        precond_amp_p99_over_median=noise_diag["precond_amp_p99_over_median"],
        soap_update_stable_rank=noise_diag["soap_update_stable_rank"],
        # Non-stationarity
        slow_momentum_norm=h_norm,
        fast_momentum_norm=m_norm,
        slow_fast_alignment=h_m_cos,
        slow_grad_alignment=h_g_cos,
        # Optimization
        weight_norm=w_norm,
        grad_norm=g_norm,
        weight_stable_rank=w_srank,
        rel_update_mag=rel_upd_mag,
        soap_rel_update_mag=soap_rel_upd_mag,
        soap_radial_alignment=soap_radial_cos,
        actual_radial_alignment=actual_radial_cos,
        rel_activation_change=rel_act_change,
        soap_descent_eff=soap_desc_eff,
        actual_descent_eff=actual_desc_eff,
        soap_indep_descent_eff=soap_indep_desc_eff,
        actual_indep_descent_eff=actual_indep_desc_eff,
        # Track 3 #44 auxiliary
        trust_gate=trust_gate_val,
        soap_raw_cosine=soap_raw_cosine,
    )


SCALAR_SUMMARY_KEYS = (
    # Basis stability
    "row_eigvec_rot_mean",
    "row_eigvec_rot_median",
    "row_eigvec_rot_top16_mean",
    "col_eigvec_rot_mean",
    "col_eigvec_rot_median",
    "col_eigvec_rot_top16_mean",
    "row_subspace_drift_k8",
    "row_subspace_drift_k32",
    "row_subspace_drift_k128",
    "col_subspace_drift_k8",
    "col_subspace_drift_k32",
    "col_subspace_drift_k128",
    "row_gram_perturbation",
    "col_gram_perturbation",
    "row_eigengap_top1",
    "row_eigengap_top8_mean",
    "row_eigengap_top32_mean",
    "row_eigengap_median",
    "col_eigengap_top1",
    "col_eigengap_top8_mean",
    "col_eigengap_top32_mean",
    "col_eigengap_median",
    "second_moment_inconsistency",
    # Signal concentration
    "diag_momentum_energy",
    "diag_grad_energy",
    "diag_slow_momentum_energy",
    "topk_coord_energy_k64",
    "topk_coord_energy_k256",
    "topk_coord_energy_k1024",
    "topk_coord_energy_1pct",
    "topk_coord_energy_5pct",
    "soap_indep_grad_cosine",
    "actual_indep_grad_cosine",
    # Rank collapse
    "row_eff_rank",
    "row_eff_rank_frac",
    "col_eff_rank",
    "col_eff_rank_frac",
    "row_numerical_rank_frac",
    "col_numerical_rank_frac",
    "row_log10_cond_number",
    "col_log10_cond_number",
    # Noise suppression
    "snr_mean",
    "snr_median",
    "snr_p90",
    "offdiag_update_energy",
    "damping_dominated_frac",
    "precond_amp_max_over_median",
    "precond_amp_p99_over_median",
    "soap_update_stable_rank",
    # Non-stationarity
    "slow_momentum_norm",
    "fast_momentum_norm",
    "slow_fast_alignment",
    "slow_grad_alignment",
    # Optimization
    "weight_norm",
    "grad_norm",
    "weight_stable_rank",
    "rel_update_mag",
    "soap_rel_update_mag",
    "soap_radial_alignment",
    "actual_radial_alignment",
    "rel_activation_change",
    "soap_descent_eff",
    "actual_descent_eff",
    "soap_indep_descent_eff",
    "actual_indep_descent_eff",
    # Track 3 #44 auxiliary
    "trust_gate",
    "soap_raw_cosine",
)


def aggregate_step_diagnostics(
    matrix_records: list[dict],
    *,
    run_id: str,
    step: int,
    train_loss: float,
    lr: float,
    mu: float,
    step_ms: float,
) -> dict:
    """Aggregate per-matrix diagnostics into a step-level summary dict."""
    summary = dict(
        run_id=run_id,
        step=int(step),
        num_matrices=len(matrix_records),
        train_loss=float(train_loss),
        lr=float(lr),
        mu=float(mu),
        step_ms=float(step_ms),
    )
    for key in SCALAR_SUMMARY_KEYS:
        vals = [r[key] for r in matrix_records if r.get(key) is not None and math.isfinite(r[key])]
        summary[f"med_{key}"] = float(statistics.median(vals)) if vals else None

    # Mean SNR decile distribution across matrices
    decile_lists = [r["snr_decile_energy"] for r in matrix_records if r.get("snr_decile_energy") is not None]
    if decile_lists:
        summary["mean_snr_decile_energy"] = [
            float(sum(d[i] for d in decile_lists) / len(decile_lists)) for i in range(10)
        ]
    else:
        summary["mean_snr_decile_energy"] = None

    return summary
