"""CPU unit tests for PR #302 SOAPH surgical swap + 33-metric diagnostics."""

import copy
import math
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_soaph_pr302 as mod
import diagnostics as diag_mod


def _init_pr302_model(model: mod.GPT):
    for module in model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    for name, p in model.named_parameters():
        if name.endswith("gains"):
            p.data.fill_(1)
        elif name.endswith(".attn.proj.weight"):
            p.data.mul_(1.25)
        elif name.endswith(".mlp.proj.weight"):
            p.data.mul_(3.0)
        elif name.endswith(".mlp.fc.weight"):
            p.data.mul_(1.5)
        elif name == "proj.weight":
            p.data.zero_()
        elif "proj" in name:
            p.data.zero_()


def _pr302_reference_step(p, state, lr=0.018, momentum=0.95, ema_beta=0.90, eps=1e-8, hyperball_eps=1e-10):
    """Literal PR #302 SOAPH._step_param reference for parity testing."""
    grad = p.grad
    if len(state) == 0:
        m, n = p.shape
        state["step"] = 0
        state["momentum_buffer"] = torch.zeros_like(p)
        state["square_buffer"] = torch.zeros_like(p)
        state["left_buffer"] = torch.zeros((m, m), dtype=p.dtype, device=p.device)
        state["right_buffer"] = torch.zeros((n, n), dtype=p.dtype, device=p.device)
        state["Q_left"] = mod._initial_orthogonal_matrix(grad @ grad.T)
        state["Q_right"] = mod._initial_orthogonal_matrix(grad.T @ grad)

    state["step"] += 1
    state["momentum_buffer"].lerp_(grad, 1.0 - momentum)
    M = state["momentum_buffer"]
    state["left_buffer"].mul_(ema_beta).addmm_(grad, grad.T, beta=1.0, alpha=1.0 - ema_beta)
    state["right_buffer"].mul_(ema_beta).addmm_(grad.T, grad, beta=1.0, alpha=1.0 - ema_beta)
    M_eigen = state["Q_left"].T @ M @ state["Q_right"]
    G_eigen = state["Q_left"].T @ grad @ state["Q_right"]
    state["square_buffer"].mul_(ema_beta).addcmul_(G_eigen, G_eigen, value=1.0 - ema_beta)
    U_eigen = M_eigen / state["square_buffer"].sqrt().add(eps)
    U = state["Q_left"] @ U_eigen @ state["Q_right"].T

    Q_left, _ = torch.linalg.qr(state["left_buffer"].float() @ state["Q_left"].float(), mode="reduced")
    Q_right, _ = torch.linalg.qr(state["right_buffer"].float() @ state["Q_right"].float(), mode="reduced")
    state["Q_left"].copy_(Q_left.to(dtype=state["Q_left"].dtype))
    state["Q_right"].copy_(Q_right.to(dtype=state["Q_right"].dtype))
    mod.scale_invariant_update_(p, U, lr, hyperball_eps)


def test_pr302_exact_parity():
    torch.manual_seed(1)
    m_new = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    _init_pr302_model(m_new)
    m_ref = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    m_ref.load_state_dict(copy.deepcopy(m_new.state_dict()))

    named_new = [(n, p) for n, p in m_new.named_parameters() if n.startswith("blocks.") and p.ndim >= 2]
    opt_new = mod.SOAPH(
        named_new,
        lr=0.018,
        momentum=0.95,
        beta_s=0.0,
        beta_l=0.90,
        beta_r=0.90,
        beta2=0.90,
        v_gamma=0.0,
        denom_mode="pr302",
        compile_step=False,
    )
    aux_new = torch.optim.AdamW(
        [m_new.embed.weight, m_new.proj.weight, *[p for p in m_new.parameters() if p.ndim < 2]], lr=0.01
    )
    aux_ref = torch.optim.AdamW(
        [m_ref.embed.weight, m_ref.proj.weight, *[p for p in m_ref.parameters() if p.ndim < 2]], lr=0.01
    )
    ref_blocks = [p for n, p in m_ref.named_parameters() if n.startswith("blocks.") and p.ndim >= 2]
    ref_states = {p: {} for p in ref_blocks}

    init_fc = m_new.blocks[0].mlp.fc.weight.detach().clone()
    for _ in range(6):
        x = torch.randint(0, 128, (4, 16))
        y = torch.randint(0, 128, (4, 16))
        m_new(x, y).backward()
        m_ref(x, y).backward()
        opt_new.step()
        aux_new.step()
        with torch.no_grad():
            for p in ref_blocks:
                _pr302_reference_step(p, ref_states[p])
        aux_ref.step()
        m_new.zero_grad(set_to_none=True)
        m_ref.zero_grad(set_to_none=True)

    fc_moved = (m_new.blocks[0].mlp.fc.weight.detach() - init_fc).abs().max().item()
    assert fc_moved > 0.0
    max_diff = max(
        (p1.float() - p2.float()).abs().max().item()
        for p1, p2 in zip(m_new.parameters(), m_ref.parameters())
    )
    assert max_diff == 0.0, f"Expected exact PR #302 parity, got max_diff={max_diff}"
    print(f"[PASS] exact PR #302 parity (fc_moved={fc_moved:.3e}, max_param_diff={max_diff:.1e})")


def test_zero_perturbation_and_all_metrics():
    torch.manual_seed(1)
    m_diag = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    _init_pr302_model(m_diag)
    m_clean = mod.GPT(vocab_size=128, num_layers=2, model_dim=128)
    m_clean.load_state_dict(copy.deepcopy(m_diag.state_dict()))

    def make_opts(model):
        named_block = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim >= 2]
        qkv = [(n, p) for n, p in named_block if n.endswith((".q.weight", ".k.weight", ".v.weight"))]
        fc = [(n, p) for n, p in named_block if n.endswith(".mlp.fc.weight")]
        aproj = [(n, p) for n, p in named_block if n.endswith(".attn.proj.weight")]
        mproj = [(n, p) for n, p in named_block if n.endswith(".mlp.proj.weight")]
        kw = dict(
            lr=0.018, momentum=0.95, beta_s=0.90, beta_l=0.95, beta_r=0.95,
            beta2=0.90, v_gamma=0.01, denom_mode="boxed", compile_step=False,
        )
        sopts = [mod.SOAPH(g, **kw) for g in (qkv, fc, aproj, mproj)]
        plist = []
        for o in sopts:
            for grp in o.param_groups:
                for p in grp["params"]:
                    p.owner = 0
                    plist.append(p)
        aux = torch.optim.AdamW(
            [model.embed.weight, model.proj.weight, *[p for p in model.parameters() if p.ndim < 2]], lr=0.01
        )
        return sopts, aux, plist

    sopts_d, aux_d, plist_d = make_opts(m_diag)
    sopts_c, aux_c, _ = make_opts(m_clean)

    probe_x = torch.randint(0, 128, (4, 16))
    probe_y = torch.randint(0, 128, (4, 16))
    last_summary = None
    last_recs = None

    for step in range(6):
        x = torch.randint(0, 128, (4, 16))
        y = torch.randint(0, 128, (4, 16))

        loss_d = m_diag(x, y)
        loss_d.backward()
        if step in (2, 5):
            mod.collect_probe_signals(m_diag, plist_d, probe_x, probe_y, mbs=2, train_batch_size=4 * 16)
            for o in sopts_d:
                o.collect_diag = True
        for o in sopts_d:
            o.step()
            o.collect_diag = False
        aux_d.step()
        m_diag.zero_grad(set_to_none=True)

        if step == 5:
            last_recs = [r for o in sopts_d for r in o.last_matrix_diagnostics]
            assert len(last_recs) == len(plist_d)
            last_summary = diag_mod.aggregate_step_diagnostics(
                last_recs, run_id="pr302-unit", step=step + 1,
                train_loss=float(loss_d.item() / (4 * 16)), lr=0.018, mu=0.95, step_ms=10.0,
            )

        m_clean(x, y).backward()
        for o in sopts_c:
            o.step()
        aux_c.step()
        m_clean.zero_grad(set_to_none=True)

    max_diff = max(
        (p1.float() - p2.float()).abs().max().item()
        for p1, p2 in zip(m_diag.parameters(), m_clean.parameters())
    )
    assert max_diff < 1e-6, f"Diagnostic pass perturbed weights: max_diff={max_diff}"

    # All summary keys except Track 3 #44's trust_gate must be populated and finite
    expected_keys = [k for k in diag_mod.SCALAR_SUMMARY_KEYS if k != "trust_gate"]
    missing = [k for k in expected_keys if last_summary.get(f"med_{k}") is None or not math.isfinite(last_summary[f"med_{k}"])]
    assert not missing, f"Missing metrics: {missing}"
    assert abs(sum(last_summary["mean_snr_decile_energy"]) - 1.0) < 1e-5
    print(
        f"[PASS] PR #302 zero-perturbation (max_diff={max_diff:.1e}) & all {len(expected_keys)} "
        f"PR #302 summary metrics + SNR deciles + spectra populated "
        f"(rot_r={last_summary['med_row_eigvec_rot_mean']:.4f}, "
        f"er_r={last_summary['med_row_eff_rank']:.1f}, "
        f"dAct={last_summary['med_rel_activation_change']:.3e})"
    )


if __name__ == "__main__":
    test_pr302_exact_parity()
    test_zero_perturbation_and_all_metrics()
    print("ALL PR #302 UNIT TESTS PASSED")
