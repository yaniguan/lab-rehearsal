"""Issue #43: pipetting noise profiles fitted from a (synthetic) gravimetric log."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal import (  # noqa: E402
    DEFAULT_MC_PHYSICS_CONFIG,
    MonteCarloPhysicsConfig,
    rehearse_batched_monte_carlo,
)
from lab_rehearsal.noise_calibration import (  # noqa: E402
    CALIBRATE_CHANNELS,
    HOLDOUT_CHANNELS,
    NoiseProfile,
    fit_noise_profile,
    generate_synthetic_gravimetric_log,
    iso8655_fallback_profile,
    read_log_csv,
    relative_errors,
    score_holdout_channels,
    synthetic_truth_profile,
    wasserstein1_to_normal,
)

FIXTURE = REPO_ROOT / "demo" / "calibration" / "synthetic_gravimetric_log.csv"


def _rows() -> list[dict]:
    return read_log_csv(FIXTURE)


def test_shipped_fixture_matches_deterministic_generator() -> None:
    shipped = _rows()
    regen = generate_synthetic_gravimetric_log()
    assert len(shipped) == len(regen) == 8 * 8 * 48
    assert shipped == regen
    assert {r["channel_id"] for r in shipped} == set(CALIBRATE_CHANNELS) | set(HOLDOUT_CHANNELS)


def test_calibrator_recovers_bias_and_cv_within_ten_percent() -> None:
    rows = _rows()
    truth = synthetic_truth_profile()
    for chans in (CALIBRATE_CHANNELS, HOLDOUT_CHANNELS):
        err = relative_errors(fit_noise_profile(rows, channels=chans), truth)
        assert err["bias"] < 0.10
        assert err["random_cv_high_vol"] < 0.10
        assert err["random_cv_low_vol"] < 0.10
    fitted = fit_noise_profile(rows, channels=CALIBRATE_CHANNELS)
    assert abs(fitted.lag1_rho - truth.lag1_rho) < 0.1
    assert fitted.n_channels == 4


def test_holdout_gates_fitted_beats_mean_only_baseline() -> None:
    rows = _rows()
    fitted = fit_noise_profile(rows, channels=CALIBRATE_CHANNELS)
    score = score_holdout_channels(rows, fitted, channels=HOLDOUT_CHANNELS)
    assert score["n_gates"] == 8
    assert score["mean_only_pass"] == 0
    assert score["profile_pass"] > score["n_gates"] // 2
    for g in score["gates"]:
        assert g["w1_profile_uL"] < g["w1_mean_only_uL"]


def test_wasserstein_to_point_mass_is_mean_absolute_deviation() -> None:
    xs = [1.0, 2.0, 4.0]
    assert abs(wasserstein1_to_normal(xs, 2.0, 0.0) - 1.0) < 1e-12
    rng = np.random.default_rng(0)
    sample = rng.normal(10.0, 1.0, 4000).tolist()
    assert wasserstein1_to_normal(sample, 10.0, 1.0) < 0.05
    assert wasserstein1_to_normal(sample, 10.0, 0.0) > 0.7


def test_profile_round_trip_and_mc_config_mapping() -> None:
    fitted = fit_noise_profile(_rows(), channels=CALIBRATE_CHANNELS, profile_id="p1")
    back = NoiseProfile.from_dict(json.loads(json.dumps(fitted.to_dict())))
    assert back == fitted
    cfg = fitted.to_mc_config()
    assert cfg.systematic_bias_shift == fitted.bias
    assert cfg.systematic_cv == fitted.channel_sd
    assert cfg.random_cv_low_vol == fitted.random_cv_low_vol
    # Non-pipette physics is untouched, and the engine default is not changed.
    assert cfg.dead_vol_cv == DEFAULT_MC_PHYSICS_CONFIG.dead_vol_cv
    assert DEFAULT_MC_PHYSICS_CONFIG == MonteCarloPhysicsConfig()
    iso = iso8655_fallback_profile()
    assert iso.to_mc_config() == DEFAULT_MC_PHYSICS_CONFIG
    assert len(fitted.version) == 12


def test_serial_dilution_replay_under_fitted_profile_conserves_volume() -> None:
    steps = json.loads((REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json").read_text(encoding="utf-8"))
    fitted = fit_noise_profile(_rows(), channels=CALIBRATE_CHANNELS)
    from dataclasses import replace

    cfg = replace(
        fitted.to_mc_config(),
        evap_model="core_linear",
        open_dwell_s_per_step=0.0,
        meniscus_carryover_mean_ul=0.0,
        meniscus_carryover_cv=0.0,
    )
    out = rehearse_batched_monte_carlo(
        steps, n_worlds=256, seed=7, config=cfg, backend="numpy", dtype="float64", return_world_tensors=True
    )
    assert out["deterministic_approved"] is True
    totals = np.asarray(out["world_well_volumes"]).sum(axis=1)
    assert float(np.max(np.abs(totals - 12000.0))) <= 1e-7


def test_published_noise_profile_receipt_is_consistent() -> None:
    rep = json.loads((REPO_ROOT / "results" / "noise_profile_calibration.json").read_text(encoding="utf-8"))
    gates = rep["holdout_w1_gates"]["fitted_profile"]
    assert gates["mean_only_pass"] == 0
    assert gates["profile_pass"] > gates["n_gates"] // 2
    for prof in rep["serial_dilution_1024_replay"].values():
        assert prof["deterministic_core_approved"] is True
    assert rep["volume_conservation"]["within_1e-7_uL"] is True
    assert rep["sensitivity_flat_bottom_starvation"][0]["pipette_related"] is True
