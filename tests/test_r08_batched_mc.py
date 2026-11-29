"""Round 08 (R08) unit tests for vectorized NumPy & PyTorch batched Monte Carlo wet-lab rehearsal."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal import (  # noqa: E402
    DEFAULT_DECK_SPEC,
    DeckSpec,
    MonteCarloPhysicsConfig,
    antoine_evaporation_rate_ul_per_min,
    antoine_vapor_pressure_mmhg,
    clopper_pearson_upper_bound,
    compile_protocol_plan,
    compute_upper_cvar,
    regularized_incomplete_beta,
    rehearse,
    rehearse_batched_monte_carlo,
    stroke_random_cv,
    verify,
    wilson_upper_bound,
)


def _binomial_cdf_exact(k: int, n: int, p: float) -> float:
    """Exact log-space binomial CDF sum_{j=0..k} C(n, j) p^j (1-p)^(n-j) for unit verification."""
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1.0)
    terms = []
    for j in range(k + 1):
        lg_comb = lg_n1 - math.lgamma(j + 1.0) - math.lgamma(n - j + 1.0)
        terms.append(math.exp(lg_comb + j * log_p + (n - j) * log_q))
    return math.fsum(terms)


# ---------------------------------------------------------------------------
# 1. Zero-Noise (sigma = 0) Exact Float Parity Against Deterministic `core.py`
# ---------------------------------------------------------------------------


def test_r08_zero_noise_exact_float_parity_serial_dilution_and_thermal() -> None:
    # A. 43-step 8-well 1:2 serial dilution (`good_serial_dilution.json`)
    serial_steps = json.loads(
        (REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json").read_text(encoding="utf-8")
    )
    det_trace, det_end = rehearse(serial_steps, spec=DEFAULT_DECK_SPEC)
    det_ok, det_viols = verify(det_trace, det_end)
    assert det_ok is True and det_viols == []

    zero_cfg = MonteCarloPhysicsConfig.zero_noise(evap_model="core_linear")
    mc = rehearse_batched_monte_carlo(
        serial_steps,
        n_worlds=128,
        seed=7,
        spec=DEFAULT_DECK_SPEC,
        config=zero_cfg,
        backend="numpy",
        dtype="float64",
        return_world_tensors=True,
    )
    assert mc["deterministic_approved"] is True
    assert mc["hardware_gate_approved"] is True
    assert mc["failure_counts"] == {
        "aspirate_starvation": 0,
        "well_overflow": 0,
        "concentration_drift": 0,
        "thermal_denaturation": 0,
        "any_failure": 0,
    }
    world_vols = mc["world_well_volumes"]
    assert world_vols.shape == (128, mc["n_wells"])

    # Every single world and every single deck container matches deterministic core.py to < 1e-12!
    for w_idx, w_name in enumerate(mc["well_names"]):
        expected_v = float(det_end["deck"][w_name]["vol"])
        max_diff = float(np.max(np.abs(world_vols[:, w_idx] - expected_v)))
        assert max_diff < 1e-12, f"{w_name}: max_diff={max_diff} vs expected {expected_v}"

    # Verify exact 1:2^k solute concentrations in A1..H1 across all 128 worlds
    act_names = mc["active_well_names"]
    reag_names = mc["reagent_names"]
    samp_idx = reag_names.index("sample")
    act_amts = mc["active_well_amounts"]  # [M, N_active, R]
    for row_idx, r_ch in enumerate("ABCDEFGH"):
        wn = f"plate:{r_ch}1"
        a_pos = act_names.index(wn)
        expected_conc = 1.0 if row_idx == 0 else (0.5 ** row_idx)
        world_conc = act_amts[:, a_pos, samp_idx] / 100.0
        assert float(np.max(np.abs(world_conc - expected_conc))) < 1e-13

    # B. Multi-reagent open-well thermal evaporation + seal + thaw parity against core.py
    evap_spec = DeckSpec(
        pip_min=10.0,
        frozen_locs=frozenset({"res:2"}),
        start={
            "res:1": (5000.0, "ethanol_70pct"),
            "res:2": (2000.0, "sample"),
        },
        diluents=frozenset({"ethanol_70pct", "buffer"}),
    )
    evap_steps = [
        {"op": "thaw", "loc": "res:2"},
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 50.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 50.0},
        {"op": "aspirate", "loc": "res:1", "vol": 50.0},
        {"op": "dispense", "loc": "plate:A2", "vol": 50.0},
        {"op": "drop_tip"},
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:2", "vol": 10.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 10.0, "air_dispense": True},
        {"op": "aspirate", "loc": "res:2", "vol": 10.0},
        {"op": "dispense", "loc": "plate:A2", "vol": 10.0, "air_dispense": True},
        {"op": "drop_tip"},
        {"op": "seal", "loc": "plate:A2"},
        {"op": "incubate", "loc": "plate:A1", "temp_c": 72.0, "duration_s": 1500.0},
        {"op": "incubate", "loc": "plate:A2", "temp_c": 90.0, "duration_s": 600.0},
    ]
    t_ev, e_ev = rehearse(evap_steps, spec=evap_spec)
    ok_ev, v_ev = verify(t_ev, e_ev)
    assert ok_ev is True, v_ev

    mc_ev = rehearse_batched_monte_carlo(
        evap_steps,
        n_worlds=64,
        seed=99,
        spec=evap_spec,
        config=zero_cfg,
        backend="numpy",
        dtype="float64",
        return_world_tensors=True,
    )
    for w_idx, w_name in enumerate(mc_ev["well_names"]):
        expected_v = float(e_ev["deck"][w_name]["vol"])
        assert float(np.max(np.abs(mc_ev["world_well_volumes"][:, w_idx] - expected_v))) < 1e-8
    # Sealed A2 lost 0.0 uL at 90 C while unsealed A1 lost 40.833333 uL at 72 C
    assert mc_ev["mean_plate_volumes"]["plate:A2"] == pytest.approx(60.0, abs=1e-9)
    assert mc_ev["mean_plate_volumes"]["plate:A1"] == pytest.approx(
        e_ev["deck"]["plate:A1"]["vol"], abs=1e-7
    )

    # C. 8-channel manifold shared-trough -> column & column -> column parity
    spec_8 = DeckSpec(
        channels=8,
        start={
            "res:1": (10000.0, "buffer"),
            "plate:A1": (100.0, "sample"),
            "plate:B1": (100.0, "sample"),
            "plate:C1": (100.0, "sample"),
            "plate:D1": (100.0, "sample"),
            "plate:E1": (100.0, "sample"),
            "plate:F1": (100.0, "sample"),
            "plate:G1": (100.0, "sample"),
            "plate:H1": (100.0, "sample"),
        },
    )
    steps_8 = [
        {"op": "pick_up_tip", "channels": 8},
        {"op": "aspirate", "loc": "res:1", "vol": 100.0, "channels": 8},
        {"op": "dispense", "loc": "plate:A2", "vol": 100.0, "channels": 8},
        {"op": "drop_tip", "channels": 8},
        {"op": "pick_up_tip", "channels": 8},
        {"op": "aspirate", "loc": "plate:A1", "vol": 50.0, "channels": 8},
        {"op": "dispense", "loc": "plate:A2", "vol": 50.0, "channels": 8},
        {"op": "mix", "loc": "plate:A2", "vol": 60.0, "reps": 2, "channels": 8},
        {"op": "drop_tip", "channels": 8},
    ]
    _, e_8 = rehearse(steps_8, spec=spec_8)
    mc_8 = rehearse_batched_monte_carlo(
        steps_8,
        n_worlds=64,
        spec=spec_8,
        config=zero_cfg,
        backend="numpy",
        dtype="float64",
        return_world_tensors=True,
    )
    for w_idx, w_name in enumerate(mc_8["well_names"]):
        expected_v = float(e_8["deck"][w_name]["vol"])
        assert float(np.max(np.abs(mc_8["world_well_volumes"][:, w_idx] - expected_v))) < 1e-12


# ---------------------------------------------------------------------------
# 2. Physical Monotonicity: Antoine Evaporation, Dwell Time, Pipette CV, Peltier
# ---------------------------------------------------------------------------


def test_r08_antoine_temperature_dwell_and_volatility_monotonicity() -> None:
    solvents = ("acetone", "acetonitrile", "ethanol", "water", "dmso")
    temps_c = (20.0, 35.0, 50.0, 68.0)

    # 1. Vapor pressure & evaporation rate strictly increase with temperature for all 5 solvents
    for solv in solvents:
        vp_vals = [float(antoine_vapor_pressure_mmhg(solv, t)) for t in temps_c]
        rate_vals = [float(antoine_evaporation_rate_ul_per_min(solv, t)) for t in temps_c]
        for i in range(len(temps_c) - 1):
            assert vp_vals[i + 1] > vp_vals[i], f"{solv} vapor pressure not monotonic: {vp_vals}"
            assert rate_vals[i + 1] > rate_vals[i], f"{solv} evap rate not monotonic: {rate_vals}"

    # 2. Volatility ordering at 25 C: acetone > acetonitrile > ethanol > water > dmso
    rates_25c = {s: float(antoine_evaporation_rate_ul_per_min(s, 25.0)) for s in solvents}
    assert (
        rates_25c["acetone"]
        > rates_25c["acetonitrile"]
        > rates_25c["ethanol"]
        > rates_25c["water"]
        > rates_25c["dmso"]
    )

    # 3. Full batched trajectory monotonicity over temperature AND open-plate dwell time
    spec = DeckSpec(
        pip_min=5.0,
        start={
            "res:1": (5000.0, "ethanol"),
            "res:2": (1000.0, "sample"),
        },
        diluents=frozenset({"ethanol", "buffer"}),
    )

    def _make_incubate_steps(temp_c: float, dur_s: float, sealed: bool = False):
        st = [
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:1", "vol": 80.0},
            {"op": "dispense", "loc": "plate:A1", "vol": 80.0},
            {"op": "drop_tip"},
            {"op": "pick_up_tip"},
            {"op": "aspirate", "loc": "res:2", "vol": 20.0},
            {"op": "dispense", "loc": "plate:A1", "vol": 20.0, "air_dispense": True},
            {"op": "drop_tip"},
        ]
        if sealed:
            st.append({"op": "seal", "loc": "plate:A1"})
        st.append({"op": "incubate", "loc": "plate:A1", "temp_c": temp_c, "duration_s": dur_s})
        return st

    cfg = MonteCarloPhysicsConfig(open_dwell_s_per_step=0.0)
    losses_by_temp = [
        rehearse_batched_monte_carlo(
            _make_incubate_steps(tc, 600.0), n_worlds=256, seed=11, spec=spec, config=cfg
        )["mean_total_evap_loss_ul"]
        for tc in (22.0, 37.0, 52.0, 68.0)
    ]
    assert losses_by_temp[0] < losses_by_temp[1] < losses_by_temp[2] < losses_by_temp[3]

    losses_by_dwell = []
    drift_probs_by_dwell = []
    for dur in (60.0, 300.0, 900.0, 1800.0):
        res_d = rehearse_batched_monte_carlo(
            _make_incubate_steps(45.0, dur), n_worlds=256, seed=11, spec=spec, config=cfg
        )
        losses_by_dwell.append(res_d["mean_total_evap_loss_ul"])
        drift_probs_by_dwell.append(res_d["failure_probabilities"]["concentration_drift"])
    assert losses_by_dwell[0] < losses_by_dwell[1] < losses_by_dwell[2] < losses_by_dwell[3]
    assert drift_probs_by_dwell[-1] > drift_probs_by_dwell[0]

    # Sealing plate:A1 completely blocks evaporation loss
    sealed_res = rehearse_batched_monte_carlo(
        _make_incubate_steps(68.0, 1200.0, sealed=True),
        n_worlds=128,
        seed=11,
        spec=spec,
        config=cfg,
    )
    assert sealed_res["mean_total_evap_loss_ul"] == 0.0


def test_r08_low_volume_cv_meniscus_carryover_and_peltier_denaturation() -> None:
    cfg = MonteCarloPhysicsConfig()
    # Sub-5 uL random CV is >= 2.0% and strictly larger than 100 uL random CV
    cv_2ul = stroke_random_cv(2.0, cfg)
    cv_5ul = stroke_random_cv(5.0, cfg)
    cv_100ul = stroke_random_cv(100.0, cfg)
    assert cv_2ul > cv_5ul >= 0.020 > cv_100ul

    # Meniscus carryover across 8-well serial dilution strictly increases H1 concentration drift
    serial_steps = json.loads(
        (REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json").read_text(encoding="utf-8")
    )
    cfg_no_carry = MonteCarloPhysicsConfig.zero_noise(evap_model="antoine")
    cfg_with_carry = MonteCarloPhysicsConfig(
        systematic_cv=0.0,
        random_cv_high_vol=0.0,
        random_cv_low_vol=0.0,
        open_dwell_s_per_step=0.0,
        evap_rate_cv=0.0,
        dead_vol_cv=0.0,
        meniscus_carryover_mean_ul=1.6,
        meniscus_carryover_cv=0.0,
    )
    r_clean = rehearse_batched_monte_carlo(serial_steps, n_worlds=64, config=cfg_no_carry)
    r_carry = rehearse_batched_monte_carlo(serial_steps, n_worlds=64, config=cfg_with_carry)
    assert r_clean["cvar"]["rel_conc_drift"] == pytest.approx(0.0, abs=1e-9)
    assert r_carry["cvar"]["rel_conc_drift"] > 0.05
    assert r_carry["failure_probabilities"]["concentration_drift"] == 1.0

    # Peltier overshoot thermal denaturation detection near enzyme T_denat = 65 C
    enz_spec = DeckSpec(start={"res:1": (5000.0, "buffer"), "res:2": (1000.0, "enzyme")})
    enz_steps_safe = [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:2", "vol": 100.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 100.0},
        {"op": "drop_tip"},
        {"op": "seal", "loc": "plate:A1"},
        {"op": "incubate", "loc": "plate:A1", "temp_c": 37.0, "duration_s": 300.0},
    ]
    enz_steps_hot = enz_steps_safe[:-1] + [
        {"op": "incubate", "loc": "plate:A1", "temp_c": 64.5, "duration_s": 300.0}
    ]
    p_safe = rehearse_batched_monte_carlo(
        enz_steps_safe, n_worlds=512, seed=42, spec=enz_spec, config=cfg
    )["failure_probabilities"]["thermal_denaturation"]
    p_hot = rehearse_batched_monte_carlo(
        enz_steps_hot, n_worlds=512, seed=42, spec=enz_spec, config=cfg
    )["failure_probabilities"]["thermal_denaturation"]
    assert p_safe == 0.0
    assert p_hot > 0.25


# ---------------------------------------------------------------------------
# 3. Dead-Volume Starvation Detection (V-Bottom vs U-Bottom vs Flat-Bottom)
# ---------------------------------------------------------------------------


def test_r08_dead_volume_starvation_v_bottom_vs_flat_bottom() -> None:
    # 65 uL stock in plate:A1, aspirate 56 uL:
    # Deterministic core.py (5 uL dead_vol -> 60 uL usable >= 56 uL) PASSES,
    # V-bottom (mean 2.5 uL dead_vol) PASSES safely,
    # Flat-bottom (mean 13.5 uL dead_vol -> ~51.5 uL usable < 56 uL) STARVES & BLOCKS!
    spec = DeckSpec(
        pip_min=5.0,
        plate_dead_vol=5.0,
        start={"plate:A1": (65.0, "sample"), "res:1": (5000.0, "buffer")},
    )
    steps = [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "plate:A1", "vol": 56.0},
        {"op": "dispense", "loc": "plate:B1", "vol": 56.0},
        {"op": "drop_tip"},
    ]
    t_det, e_det = rehearse(steps, spec=spec)
    ok_det, _ = verify(t_det, e_det)
    assert ok_det is True

    res_v = rehearse_batched_monte_carlo(
        steps,
        n_worlds=1024,
        seed=42,
        spec=spec,
        config=MonteCarloPhysicsConfig(plate_geometry="v_bottom", open_dwell_s_per_step=0.0),
    )
    res_u = rehearse_batched_monte_carlo(
        steps,
        n_worlds=1024,
        seed=42,
        spec=spec,
        config=MonteCarloPhysicsConfig(plate_geometry="u_bottom", open_dwell_s_per_step=0.0),
    )
    res_flat = rehearse_batched_monte_carlo(
        steps,
        n_worlds=1024,
        seed=42,
        spec=spec,
        config=MonteCarloPhysicsConfig(plate_geometry="flat_bottom", open_dwell_s_per_step=0.0),
    )

    p_v = res_v["failure_probabilities"]["aspirate_starvation"]
    p_u = res_u["failure_probabilities"]["aspirate_starvation"]
    p_flat = res_flat["failure_probabilities"]["aspirate_starvation"]
    assert p_v < p_u < p_flat
    assert p_v == 0.0
    assert p_flat > 0.90
    assert res_v["hardware_gate_approved"] is True
    assert res_flat["hardware_gate_approved"] is False

    # Reservoir V-trough (180 uL dead vol) vs Flat-trough (680 uL dead vol) on 750 uL stock, 200 uL draw
    res_spec = DeckSpec(res_dead_vol=150.0, start={"res:1": (750.0, "buffer")})
    res_steps = [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 200.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 200.0},
        {"op": "drop_tip"},
    ]
    rv_trough = rehearse_batched_monte_carlo(
        res_steps,
        n_worlds=512,
        seed=7,
        spec=res_spec,
        config=MonteCarloPhysicsConfig(reservoir_geometry="v_bottom", open_dwell_s_per_step=0.0),
    )
    rflat_trough = rehearse_batched_monte_carlo(
        res_steps,
        n_worlds=512,
        seed=7,
        spec=res_spec,
        config=MonteCarloPhysicsConfig(reservoir_geometry="flat_bottom", open_dwell_s_per_step=0.0),
    )
    assert rv_trough["failure_probabilities"]["aspirate_starvation"] == 0.0
    assert rflat_trough["failure_probabilities"]["aspirate_starvation"] > 0.85


def test_r08_multi_dispense_without_disposal_volume_vs_reverse_pipetting() -> None:
    # Aspirating exact 300 uL for 3 x 100 uL multi-dispense (zero reverse-pipetting excess)
    # passes deterministically, but starves the 3rd well in ~50%+ of stochastic worlds!
    exact_multi = [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 300.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 100.0, "air_dispense": True},
        {"op": "dispense", "loc": "plate:A2", "vol": 100.0, "air_dispense": True},
        {"op": "dispense", "loc": "plate:A3", "vol": 100.0, "air_dispense": True},
        {"op": "drop_tip"},
    ]
    # Reverse-pipetting 280 uL + 20 uL disposal buffer for 3 x 90 uL aliquots + wet drop
    buffered_multi = [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 290.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 90.0, "air_dispense": True},
        {"op": "dispense", "loc": "plate:A2", "vol": 90.0, "air_dispense": True},
        {"op": "dispense", "loc": "plate:A3", "vol": 90.0, "air_dispense": True},
        {"op": "dispense", "loc": "res:12", "vol": 20.0, "air_dispense": True},
        {"op": "drop_tip", "allow_wet_drop": True},
    ]
    r_exact = rehearse_batched_monte_carlo(exact_multi, n_worlds=512, seed=42)
    r_buf = rehearse_batched_monte_carlo(
        buffered_multi[:-2] + [{"op": "drop_tip", "allow_wet_drop": True}],
        n_worlds=512,
        seed=42,
    )
    assert r_exact["deterministic_approved"] is True
    assert r_exact["failure_probabilities"]["aspirate_starvation"] > 0.35
    assert r_buf["deterministic_approved"] is True
    assert r_buf["failure_probabilities"]["aspirate_starvation"] == 0.0


# ---------------------------------------------------------------------------
# 4. Exact Clopper-Pearson & Wilson Confidence Bounds + CVaR Verification
# ---------------------------------------------------------------------------


def test_r08_clopper_pearson_wilson_and_cvar_exactness() -> None:
    # k = 0 analytical bound: 1 - alpha^(1/n)
    cp_0 = clopper_pearson_upper_bound(0, 1024, confidence=0.95)
    assert cp_0 == pytest.approx(1.0 - (0.05 ** (1.0 / 1024.0)), rel=1e-13)
    assert cp_0 < 0.003

    # Exact binomial tail equation: Pr(Binom(n, p_cp) <= k) == 1 - confidence
    for n in (100, 1024):
        for k in (1, 5, 25, 80):
            for conf in (0.90, 0.95, 0.99):
                p_cp = clopper_pearson_upper_bound(k, n, confidence=conf)
                p_w = wilson_upper_bound(k, n, confidence=conf)
                assert k / n < p_cp <= 1.0
                assert k / n < p_w <= 1.0
                assert abs(p_w - p_cp) < 0.03
                surv = _binomial_cdf_exact(k, n, p_cp)
                assert surv == pytest.approx(1.0 - conf, abs=1e-11)
                assert regularized_incomplete_beta(p_cp, k + 1, n - k) == pytest.approx(conf, abs=1e-12)

    assert clopper_pearson_upper_bound(1024, 1024, 0.95) == 1.0
    assert wilson_upper_bound(1024, 1024, 0.95) == 1.0

    # CVaR_95 equals exact mean of top 5% worst values
    arr = np.arange(1, 101, dtype=np.float64)
    assert compute_upper_cvar(arr, alpha=0.95) == pytest.approx(np.mean([96, 97, 98, 99, 100]))


# ---------------------------------------------------------------------------
# 5. PyTorch CPU / Device Compatibility & Exact Parity Against NumPy SIMD
# ---------------------------------------------------------------------------


def test_r08_pytorch_device_compatibility_and_numpy_tensor_parity() -> None:
    torch = pytest.importorskip("torch")

    serial_steps = json.loads(
        (REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json").read_text(encoding="utf-8")
    )
    # Also include thermal + volatile step to exercise every kernel branch on both backends
    mixed_spec = DeckSpec(
        pip_min=10.0,
        start={
            "res:1": (10000.0, "ethanol"),
            "res:2": (2000.0, "sample"),
        },
        diluents=frozenset({"ethanol", "buffer"}),
    )
    mixed_steps = serial_steps + [
        {"op": "incubate", "loc": "plate:B1", "temp_c": 48.0, "duration_s": 300.0},
        {"op": "seal", "loc": "plate:C1"},
        {"op": "incubate", "loc": "plate:C1", "temp_c": 85.0, "duration_s": 180.0},
    ]
    plan = compile_protocol_plan(mixed_steps, spec=mixed_spec)
    n_worlds = 256
    n_globals = plan.num_mounts * (8 if plan.uses_8ch else 1) + len(plan.active_well_names) + 3
    total_draws = n_globals + plan.total_rand_slots
    shared_z = np.random.default_rng(2026).standard_normal((total_draws, n_worlds))

    cfg = MonteCarloPhysicsConfig(denaturation_temp_c=84.0)
    res_np = rehearse_batched_monte_carlo(
        plan,
        n_worlds=n_worlds,
        config=cfg,
        backend="numpy",
        dtype="float64",
        return_world_tensors=True,
        external_normals=shared_z,
    )
    devices_to_test = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices_to_test:
        res_th = rehearse_batched_monte_carlo(
            plan,
            n_worlds=n_worlds,
            config=cfg,
            backend="torch",
            device=dev,
            dtype="float64",
            return_world_tensors=True,
            external_normals=shared_z,
        )
        assert isinstance(res_th["world_well_volumes"], torch.Tensor)
        assert res_th["world_well_volumes"].device.type == dev
        assert tuple(res_th["world_well_volumes"].shape) == (n_worlds, plan.well_names.__len__())

        th_vols = res_th["world_well_volumes"].cpu().numpy()
        th_evap = res_th["world_well_evap_loss"].cpu().numpy()
        th_amts = res_th["active_well_amounts"].cpu().numpy()

        assert np.max(np.abs(th_vols - res_np["world_well_volumes"])) < 1e-10
        assert np.max(np.abs(th_evap - res_np["world_well_evap_loss"])) < 1e-10
        assert np.max(np.abs(th_amts - res_np["active_well_amounts"])) < 1e-10
        assert res_th["failure_counts"] == res_np["failure_counts"]
        assert res_th["clopper_pearson_ucb"] == pytest.approx(res_np["clopper_pearson_ucb"])


# ---------------------------------------------------------------------------
# 6. CLI Integration & Benchmark Receipt Validation (`r08_monte_carlo_squeeze.json`)
# ---------------------------------------------------------------------------


def test_r08_cli_batched_backend_and_squeeze_receipt_integrity(tmp_path: Path) -> None:
    proto = REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json"
    mem = tmp_path / "runs.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "demo" / "rehearse.py"),
            str(proto),
            "--memory",
            str(mem),
            "--monte-carlo",
            "1024",
            "--mc-backend",
            "batched",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert len(payload) == 1
    mc_block = payload[0]["monte_carlo"]
    assert mc_block["n_worlds"] == 1024
    assert "clopper_pearson_ucb" in mc_block
    assert "wilson_ucb" in mc_block
    assert "cvar" in mc_block

    receipt_path = REPO_ROOT / "results" / "r08_monte_carlo_squeeze.json"
    assert receipt_path.is_file(), "results/r08_monte_carlo_squeeze.json must exist"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["round"] == "R08"
    assert receipt["n_worlds"] == 1024
    assert receipt["target_met_sub_5ms"] is True
    bva = receipt["before_vs_after_serial_dilution_43step"]
    assert bva["r08_batched_numpy_float32_precompiled"]["p50_ms"] < 5.0
    assert bva["speedup_vs_origin_main_numpy_f32_x"] >= 20.0
    assert bva["speedup_vs_optimized_scalar_numpy_f32_x"] >= 20.0
