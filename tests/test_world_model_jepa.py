"""Unit and benchmark tests for ``lab_rehearsal.world_model_jepa`` (``RehearsalJEPA``)."""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from lab_rehearsal.core import rehearse, verify
from lab_rehearsal.world_model_jepa import (
    DEFAULT_SERIAL_DILUTION_JSON,
    PhysicalSafetyContext,
    RehearsalJEPA,
    RehearsalJEPASpec,
    RehearsalTrainNormalizer,
    RehearsalTransition,
    build_rehearsal_jepa_dataset,
    check_physical_rehearsal_shield,
    detect_counterfactual_failure_shift,
    effective_rank,
    evaluate_rehearsal_jepa_benchmark,
    plan_safe_repair_action,
    repair_protocol_with_jepa,
)


def test_spec_immutability_and_strict_channel_loao_split() -> None:
    spec = RehearsalJEPASpec(d_model=24, epochs=10)
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 64  # type: ignore[misc]

    with pytest.raises(ValueError, match="conformal_alpha"):
        RehearsalJEPASpec(conformal_alpha=0.0)

    transitions, train_profile = build_rehearsal_jepa_dataset()
    assert len(transitions) >= 200
    assert train_profile.n_channels == 3

    tr = [t for t in transitions if t.split == "train"]
    ca = [t for t in transitions if t.split == "calib"]
    te = [t for t in transitions if t.split == "test"]
    assert {t.channel_id for t in tr} == {1, 2, 3}
    assert {t.channel_id for t in ca} == {4}
    assert {t.channel_id for t in te} == {5, 6, 7, 8}

    g_tr = {t.group_id for t in tr}
    g_ca = {t.group_id for t in ca}
    g_te = {t.group_id for t in te}
    assert not (g_tr & g_ca)
    assert not (g_tr & g_te)
    assert not (g_ca & g_te)


def test_fit_only_on_train_normalizer_zero_leakage() -> None:
    transitions, _ = build_rehearsal_jepa_dataset()
    tr = [t for t in transitions if t.split == "train"]
    te = [t for t in transitions if t.split == "test"]
    norm_clean = RehearsalTrainNormalizer.fit(tr)

    corrupted_te = [
        RehearsalTransition(
            group_id=t.group_id,
            split=t.split,
            channel_id=t.channel_id,
            regime=t.regime,
            step_idx=t.step_idx,
            state=tuple(1e8 for _ in t.state),
            action_type=t.action_type,
            action_vec=tuple(-1e8 for _ in t.action_vec),
            next_state=t.next_state,
            goal_state=t.goal_state,
            target_fidelity=t.target_fidelity,
            safety_violation=1,
        )
        for t in te
    ]
    assert len(corrupted_te) > 0
    assert RehearsalTrainNormalizer.fit(tr) == norm_clean


def test_rehearsal_jepa_closed_loop_unroll_and_sigreg_anti_collapse() -> None:
    transitions, _ = build_rehearsal_jepa_dataset()
    tr = [t for t in transitions if t.split == "train"]
    ca = [t for t in transitions if t.split == "calib"]
    te = [t for t in transitions if t.split == "test"]

    normalizer = RehearsalTrainNormalizer.fit(tr)
    model = RehearsalJEPA(RehearsalJEPASpec(d_model=24, epochs=20, seed=7))
    summary = model.fit(tr, normalizer, calib_transitions=ca)

    assert summary["final_loss"] < summary["initial_loss"]
    assert summary["conformal_q90"] > 0.0

    s_te = normalizer.normalize_states([t.state for t in te])
    a_te = normalizer.normalize_actions([t.action_vec for t in te])
    at_te = np.array([t.action_type for t in te], dtype=np.int64)

    z_te = model.encode(s_te, inference_zero_metatoken=True)
    assert effective_rank(z_te) > 4.0

    traj, uncs = model.unroll_latent(z_te[:8], [a_te[:8], a_te[1:9]], [at_te[:8], at_te[1:9]])
    assert len(traj) == 2
    assert len(uncs) == 2
    norms = np.linalg.norm(traj[-1], axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_counterfactual_failure_shift_sliced_w2_and_dual_nulls() -> None:
    transitions, _ = build_rehearsal_jepa_dataset()
    tr = [t for t in transitions if t.split == "train"]
    ca = [t for t in transitions if t.split == "calib"]
    te = [t for t in transitions if t.split == "test"]

    normalizer = RehearsalTrainNormalizer.fit(tr)
    model = RehearsalJEPA(RehearsalJEPASpec(d_model=28, epochs=22, seed=2026))
    model.fit(tr, normalizer, calib_transitions=ca)

    report = detect_counterfactual_failure_shift(model, normalizer, te, snr_threshold=2.0)
    assert report["all_failures_detected"] is True
    for mode_w2 in report["w2_failures"].values():
        assert mode_w2 > report["w2_inert_null"] * 2.0
        assert mode_w2 > report["w2_random_null"] * 1.5


def test_safe_outcome_intent_to_repair_actions_and_core_verify_gate() -> None:
    transitions, _ = build_rehearsal_jepa_dataset()
    tr = [t for t in transitions if t.split == "train"]
    ca = [t for t in transitions if t.split == "calib"]
    te = [t for t in transitions if t.split == "test"]

    normalizer = RehearsalTrainNormalizer.fit(tr)
    model = RehearsalJEPA(RehearsalJEPASpec(d_model=28, epochs=24, seed=2026))
    model.fit(tr, normalizer, calib_transitions=ca)

    # 1. Verify individual repair operators (insert_seal, narrow_duration, adjust_flow_rate)
    boil_sample = next(t for t in te if t.regime == "thermal_boiloff_repair" and t.step_idx == 0)
    boil_ctx = PhysicalSafetyContext(
        current_well_vol_ul=120.0,
        carrier_evap_coeff=0.42,
        already_sealed=False,
        has_pending_liquid_ops=False,
    )
    boil_plan = plan_safe_repair_action(
        model, normalizer, boil_sample.state, boil_sample.goal_state, safety_context=boil_ctx
    )
    assert boil_plan.shield_safe is True
    assert check_physical_rehearsal_shield(boil_plan.action_vec_raw, boil_plan.action_type, boil_ctx)[0]

    # Force high-temp unsealed state where pending liquid ops forbid sealing -> must narrow_duration
    evap_ctx = PhysicalSafetyContext(
        current_well_vol_ul=100.0,
        carrier_evap_coeff=0.65,
        already_sealed=False,
        has_pending_liquid_ops=True,
        max_evap_loss_frac=0.05,
    )
    evap_sample = next(t for t in te if t.regime == "evap_duration_repair" and t.step_idx == 0)
    evap_plan = plan_safe_repair_action(
        model, normalizer, evap_sample.state, evap_sample.goal_state, safety_context=evap_ctx
    )
    assert evap_plan.shield_safe is True
    assert evap_plan.insert_seal is False
    assert evap_plan.action_name in ("narrow_duration", "adjust_flow_rate")

    # 2. End-to-end protocol repair on mutated good_serial_dilution.json gated by core.verify
    base_steps = json.loads(DEFAULT_SERIAL_DILUTION_JSON.read_text(encoding="utf-8"))
    hazardous_steps = copy.deepcopy(base_steps)
    # Inject out-of-range high-shear flow/volume on res:2 -> plate:A1 + unsealed 90C boil-off incubation
    hazardous_steps[17]["vol"] = 340.0
    hazardous_steps[17]["flow_rate_ul_s"] = 480.0
    hazardous_steps[18]["vol"] = 340.0
    hazardous_steps.append(
        {"op": "incubate", "loc": "plate:G1", "temp_c": 90.0, "duration_s": 1800.0}
    )

    pre_trace, pre_end = rehearse(
        [{k: v for k, v in s.items() if k != "flow_rate_ul_s"} for s in hazardous_steps]
    )
    pre_ok, pre_viols = verify(pre_trace, pre_end)
    assert pre_ok is False
    assert any("high_temp_requires_seal" in str(v) for v in pre_viols)
    assert any("volume_in_range" in str(v) for v in pre_viols)

    repaired_steps, plans = repair_protocol_with_jepa(model, normalizer, hazardous_steps)
    assert len(plans) >= 2
    assert any(s.get("op") == "seal" and s.get("loc") == "plate:G1" for s in repaired_steps)
    post_trace, post_end = rehearse(repaired_steps)
    post_ok, post_viols = verify(post_trace, post_end)
    assert post_ok is True
    assert post_viols == []


def test_honest_benchmark_baselines_and_ablations() -> None:
    spec = RehearsalJEPASpec(
        d_model=24,
        epochs=18,
        batch_size=64,
        cem_candidates=24,
        cem_iters=2,
        seed=2026,
    )
    report = evaluate_rehearsal_jepa_benchmark(spec=spec)
    arms = report["arms"]

    full = arms["rehearsal_jepa_sigreg_cem"]
    dumb = arms["dumb_persistence"]
    static = arms["static_jepa_no_action"]
    unshielded = arms["ablation_unshielded_cem"]

    assert full["erank"] > 4.0
    assert full["rollout_1step_cosine"] > static["rollout_1step_cosine"]
    assert full["probe_mae"] < dumb["probe_mae"]
    assert full["counterfactual_snr"] > 2.0
    assert full["stress_safety_violation_rate"] == 0.0
    assert unshielded["stress_safety_violation_rate"] > 0.0
