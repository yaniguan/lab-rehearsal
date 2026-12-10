"""Fit a pipetting noise profile from the synthetic gravimetric fixture and replay MC (issue #43).

Writes:
  * `demo/calibration/synthetic_gravimetric_log.csv` (public synthetic fixture, regenerated
    deterministically from `noise_calibration.SYNTHETIC_TRUTH`),
  * `results/noise_profile_calibration.json` with parameter recovery, held-out 1-Wasserstein
    gates (fitted profile vs mean-only baseline vs ISO 8655 fallback), the 1024-world
    serial-dilution replay under both profiles (p50 latency, deterministic verdict), the
    flat-bottom vs V-bottom starvation gate under both profiles, a volume-conservation check
    and a one-at-a-time sensitivity ranking of stochastic parameters.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402

from lab_rehearsal import DEFAULT_DECK_SPEC, DeckSpec, MonteCarloPhysicsConfig, compile_protocol_plan, rehearse_batched_monte_carlo  # noqa: E402
from lab_rehearsal.noise_calibration import (  # noqa: E402
    CALIBRATE_CHANNELS,
    HOLDOUT_CHANNELS,
    fit_noise_profile,
    generate_synthetic_gravimetric_log,
    iso8655_fallback_profile,
    read_log_csv,
    relative_errors,
    score_holdout_channels,
    synthetic_truth_profile,
    write_log_csv,
)

FIXTURE_PATH = REPO_ROOT / "demo" / "calibration" / "synthetic_gravimetric_log.csv"
OUT_PATH = REPO_ROOT / "results" / "noise_profile_calibration.json"

# Same marginal dead-volume workload as `bench_r08_monte_carlo_squeeze.py` (65 uL stock, 55 uL draw).
DEADVOL_SPEC = DeckSpec(
    pip_min=5.0,
    pip_max=300.0,
    plate_dead_vol=5.0,
    start={"plate:A1": (65.0, "sample"), "res:1": (5000.0, "buffer")},
)
DEADVOL_STEPS = [
    {"op": "pick_up_tip"},
    {"op": "aspirate", "loc": "plate:A1", "vol": 55.0},
    {"op": "dispense", "loc": "plate:B1", "vol": 55.0},
    {"op": "drop_tip"},
    {"op": "pick_up_tip"},
    {"op": "aspirate", "loc": "res:1", "vol": 55.0},
    {"op": "dispense", "loc": "plate:B1", "vol": 55.0, "air_dispense": True},
    {"op": "mix", "loc": "plate:B1", "vol": 50.0, "reps": 3},
    {"op": "drop_tip"},
]
PIPETTE_PARAMS = ("systematic_bias_shift", "systematic_cv", "random_cv_high_vol", "random_cv_low_vol")


def _p50_ms(fn: Callable[[], Any], repeats: int = 50, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(samples), 4)


def _starvation(cfg: MonteCarloPhysicsConfig, n_worlds: int) -> dict[str, Any]:
    out = rehearse_batched_monte_carlo(
        DEADVOL_STEPS, n_worlds=n_worlds, seed=42, spec=DEADVOL_SPEC, config=cfg, backend="numpy"
    )
    return {
        "deterministic_core_approved": out["deterministic_approved"],
        "p_aspirate_starvation": round(out["failure_probabilities"]["aspirate_starvation"], 6),
        "clopper_pearson_95_ucb": round(out["clopper_pearson_ucb"]["aspirate_starvation"], 6),
        "hardware_gate_approved": out["hardware_gate_approved"],
    }


def _sensitivity(base: MonteCarloPhysicsConfig, n_worlds: int) -> list[dict[str, Any]]:
    """Double each stochastic parameter (bias: +0.015 absolute) and rank by |delta p_starvation|."""
    p0 = _starvation(base, n_worlds)["p_aspirate_starvation"]
    params = (*PIPETTE_PARAMS, "dead_vol_cv", "meniscus_carryover_mean_ul", "meniscus_carryover_cv", "evap_rate_cv")
    rows = []
    for name in params:
        val = getattr(base, name)
        new = val + 0.015 if name == "systematic_bias_shift" else val * 2.0
        p1 = _starvation(replace(base, **{name: new}), n_worlds)["p_aspirate_starvation"]
        rows.append(
            {
                "parameter": name,
                "pipette_related": name in PIPETTE_PARAMS,
                "base": round(val, 9),
                "perturbed": round(new, 9),
                "delta_p_aspirate_starvation": round(p1 - p0, 6),
            }
        )
    rows.sort(key=lambda r: -abs(r["delta_p_aspirate_starvation"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def run_benchmark(n_worlds: int = 1024) -> dict[str, Any]:
    rows = generate_synthetic_gravimetric_log()
    write_log_csv(rows, FIXTURE_PATH)
    rows = read_log_csv(FIXTURE_PATH)

    truth = synthetic_truth_profile()
    fitted = fit_noise_profile(
        rows, channels=CALIBRATE_CHANNELS, profile_id="synthetic_fixture_ch1_4", source=str(FIXTURE_PATH.relative_to(REPO_ROOT))
    )
    holdout_fit = fit_noise_profile(rows, channels=HOLDOUT_CHANNELS, profile_id="synthetic_fixture_ch5_8")
    iso = iso8655_fallback_profile()

    serial = json.loads((REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json").read_text(encoding="utf-8"))
    plan = compile_protocol_plan(serial)
    replay: dict[str, Any] = {}
    starvation: dict[str, Any] = {}
    for prof in (iso, fitted):
        cfg = prof.to_mc_config()
        out = rehearse_batched_monte_carlo(plan, n_worlds=n_worlds, seed=42, config=cfg, backend="numpy", dtype="float32")
        replay[prof.profile_id] = {
            "profile_version": prof.version,
            "deterministic_core_approved": out["deterministic_approved"],
            "hardware_gate_approved": out["hardware_gate_approved"],
            "failure_probabilities": {k: round(v, 6) for k, v in out["failure_probabilities"].items()},
            "numpy_float32_p50_ms": _p50_ms(
                lambda cfg=cfg: rehearse_batched_monte_carlo(
                    plan, n_worlds=n_worlds, seed=42, config=cfg, backend="numpy", dtype="float32"
                )
            ),
        }
        starvation[prof.profile_id] = {
            "v_bottom": _starvation(replace(cfg, plate_geometry="v_bottom"), n_worlds),
            "flat_bottom": _starvation(replace(cfg, plate_geometry="flat_bottom"), n_worlds),
        }

    cons_cfg = replace(
        fitted.to_mc_config(), evap_model="core_linear", open_dwell_s_per_step=0.0, meniscus_carryover_mean_ul=0.0,
        meniscus_carryover_cv=0.0,
    )
    cons = rehearse_batched_monte_carlo(
        plan, n_worlds=n_worlds, seed=42, config=cons_cfg, backend="numpy", dtype="float64", return_world_tensors=True
    )
    initial_total = float(sum(v for v, _ in DEFAULT_DECK_SPEC.start.values()))
    max_abs_err = float(np.max(np.abs(np.asarray(cons["world_well_volumes"]).sum(axis=1) - initial_total)))

    return {
        "benchmark": "noise_profile_calibration",
        "environment": {"python_version": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "fixture": {
            "path": str(FIXTURE_PATH.relative_to(REPO_ROOT)),
            "n_rows": len(rows),
            "calibrate_channels": list(CALIBRATE_CHANNELS),
            "holdout_channels": list(HOLDOUT_CHANNELS),
        },
        "profiles": {p.profile_id: p.to_dict() for p in (truth, fitted, holdout_fit, iso)},
        "recovery_rel_error": {
            "calibrate_fit_vs_truth": relative_errors(fitted, truth),
            "holdout_fit_vs_truth": relative_errors(holdout_fit, truth),
        },
        "holdout_w1_gates": {
            "fitted_profile": score_holdout_channels(rows, fitted),
            "iso8655_fallback": score_holdout_channels(rows, iso),
        },
        "serial_dilution_1024_replay": replay,
        "starvation_gate_by_profile": starvation,
        "volume_conservation": {
            "profile": fitted.profile_id,
            "dtype": "float64",
            "evaporation_and_carryover": "disabled",
            "initial_total_uL": initial_total,
            "max_abs_error_uL": max_abs_err,
            "within_1e-7_uL": max_abs_err <= 1e-7,
        },
        "sensitivity_flat_bottom_starvation": _sensitivity(
            replace(fitted.to_mc_config(), plate_geometry="flat_bottom"), n_worlds
        ),
    }


def main() -> int:
    report = run_benchmark()
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    g = report["holdout_w1_gates"]
    print(
        f"Saved {OUT_PATH}\n"
        f"  held-out gates: fitted {g['fitted_profile']['profile_pass']}/{g['fitted_profile']['n_gates']}, "
        f"mean-only {g['fitted_profile']['mean_only_pass']}/{g['fitted_profile']['n_gates']}, "
        f"iso fallback {g['iso8655_fallback']['profile_pass']}/{g['iso8655_fallback']['n_gates']}\n"
        f"  recovery: {report['recovery_rel_error']['calibrate_fit_vs_truth']}\n"
        f"  serial replay p50 ms: "
        + ", ".join(f"{k}={v['numpy_float32_p50_ms']}" for k, v in report["serial_dilution_1024_replay"].items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
