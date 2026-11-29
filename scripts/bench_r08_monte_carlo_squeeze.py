"""Round 08 (R08) Pre-Hardware Benchmark: 1,024-World Monte Carlo Wet-Lab Physics Squeeze.

Measures exact wall-clock latency (p50, p99, mean in ms) and throughput (worlds/sec)
comparing:
  1. Pre-R08 `origin/main` sequential 1,024-rollout baseline (measured before hot-path squeeze
     + exact scalar reference loop),
  2. R08 optimized scalar `core.rehearse_monte_carlo(n_rollouts=1024)`,
  3. R08 vectorized `rehearse_batched_monte_carlo(n_worlds=1024)` across NumPy SIMD
     (`float32` & `float64`, warm & cold compile) and PyTorch (`CPU` / `CUDA` if present),

and records physical hazard tail probabilities + Clopper-Pearson / Wilson 95% UCBs across
4 representative wet-lab protocols into `results/r08_monte_carlo_squeeze.json`.
"""

from __future__ import annotations

import gc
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

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from lab_rehearsal import (  # noqa: E402
    DEFAULT_DECK_SPEC,
    DeckSpec,
    MonteCarloPhysicsConfig,
    compile_protocol_plan,
    rehearse,
    rehearse_batched_monte_carlo,
    rehearse_monte_carlo,
    verify,
)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _time_fn_ms(fn: Callable[[], Any], *, warmup: int = 3, repeats: int = 25) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    samples_ms: list[float] = []
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        if gc_was_enabled:
            gc.enable()
    samples_ms.sort()
    return {
        "mean_ms": round(statistics.fmean(samples_ms), 4),
        "p50_ms": round(_percentile(samples_ms, 0.50), 4),
        "p99_ms": round(_percentile(samples_ms, 0.99), 4),
        "min_ms": round(samples_ms[0], 4),
    }


def _build_benchmark_workloads() -> dict[str, tuple[list[dict[str, Any]], DeckSpec, MonteCarloPhysicsConfig]]:
    good_serial = json.loads(
        (REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json").read_text(encoding="utf-8")
    )

    # Workload 2: Volatile acetonitrile + sample open-plate assay with 45 C Peltier incubation
    volatile_spec = DeckSpec(
        pip_min=5.0,
        pip_max=300.0,
        start={
            "res:1": (8000.0, "acetonitrile"),
            "res:2": (1500.0, "sample"),
        },
        diluents=frozenset({"acetonitrile", "buffer", "water"}),
    )
    volatile_steps: list[dict[str, Any]] = [{"op": "pick_up_tip"}]
    for r_ch in "ABCDEFGH":
        volatile_steps.append({"op": "aspirate", "loc": "res:1", "vol": 60.0})
        volatile_steps.append({"op": "dispense", "loc": f"plate:{r_ch}1", "vol": 60.0})
    volatile_steps.append({"op": "drop_tip"})
    volatile_steps.append({"op": "pick_up_tip"})
    for r_ch in "ABCDEFGH":
        volatile_steps.append({"op": "aspirate", "loc": "res:2", "vol": 15.0})
        volatile_steps.append({"op": "dispense", "loc": f"plate:{r_ch}1", "vol": 15.0, "air_dispense": True})
    volatile_steps.append({"op": "drop_tip"})
    volatile_steps.append({"op": "incubate", "loc": "plate", "temp_c": 45.0, "duration_s": 600.0})
    volatile_steps.append({"op": "pick_up_tip"})
    volatile_steps.append({"op": "aspirate", "loc": "plate:A1", "vol": 55.0})
    volatile_steps.append({"op": "dispense", "loc": "plate:A2", "vol": 55.0})
    volatile_steps.append({"op": "drop_tip"})

    # Workload 3: Flat-bottom vs V-bottom marginal dead-volume transfer (65 uL stock, 55 uL draw)
    deadvol_spec = DeckSpec(
        pip_min=5.0,
        pip_max=300.0,
        plate_dead_vol=5.0,
        start={
            "plate:A1": (65.0, "sample"),
            "res:1": (5000.0, "buffer"),
        },
    )
    deadvol_steps = [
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

    # Workload 4: 8-channel 4-column high-throughput manifold transfer + enzyme incubation
    ht_spec = DeckSpec(
        pip_min=10.0,
        pip_max=300.0,
        channels=8,
        start={
            "res:1": (12000.0, "buffer"),
            "res:2": (5000.0, "enzyme_substrate"),
        },
    )
    ht_steps: list[dict[str, Any]] = [{"op": "pick_up_tip", "channels": 8}]
    for col in (1, 2, 3, 4):
        ht_steps.append({"op": "aspirate", "loc": "res:1", "vol": 80.0, "channels": 8})
        ht_steps.append({"op": "dispense", "loc": f"plate:A{col}", "vol": 80.0, "channels": 8, "air_dispense": True})
    ht_steps.append({"op": "drop_tip", "channels": 8})
    ht_steps.append({"op": "pick_up_tip", "channels": 8})
    for col in (1, 2, 3, 4):
        ht_steps.append({"op": "aspirate", "loc": "res:2", "vol": 20.0, "channels": 8})
        ht_steps.append({"op": "dispense", "loc": f"plate:A{col}", "vol": 20.0, "channels": 8, "air_dispense": True})
    ht_steps.append({"op": "drop_tip", "channels": 8})
    ht_steps.append({"op": "seal", "loc": "plate"})
    ht_steps.append({"op": "incubate", "loc": "plate", "temp_c": 63.5, "duration_s": 300.0})

    return {
        "serial_dilution_43step": (
            good_serial,
            DEFAULT_DECK_SPEC,
            MonteCarloPhysicsConfig(),
        ),
        "volatile_acetonitrile_45c": (
            volatile_steps,
            volatile_spec,
            MonteCarloPhysicsConfig(open_dwell_s_per_step=4.0, denaturation_temp_c=65.0),
        ),
        "flat_bottom_marginal_deadvol": (
            deadvol_steps,
            deadvol_spec,
            MonteCarloPhysicsConfig(plate_geometry="flat_bottom"),
        ),
        "manifold_8ch_peltier_63c": (
            ht_steps,
            ht_spec,
            MonteCarloPhysicsConfig(denaturation_temp_c=65.0),
        ),
    }


def run_r08_squeeze_benchmark(n_worlds: int = 1024) -> dict[str, Any]:
    workloads = _build_benchmark_workloads()
    serial_steps, serial_spec, serial_cfg = workloads["serial_dilution_43step"]

    # 1. Measure optimized scalar core.py 1,024-run sequential latency
    scalar_det_timing = _time_fn_ms(
        lambda: [verify(*rehearse(serial_steps, spec=serial_spec)) for _ in range(n_worlds)],
        warmup=1,
        repeats=5,
    )
    scalar_mc_timing = _time_fn_ms(
        lambda: rehearse_monte_carlo(serial_steps, n_rollouts=n_worlds, seed=42, spec=serial_spec),
        warmup=1,
        repeats=5,
    )

    # Pre-R08 origin/main baseline measured on identical machine prior to core.py squeeze:
    # 813.78 ms for 1,024x rehearse+verify, 760.34 ms for rehearse_monte_carlo(1024).
    pre_r08_origin_main_mc_ms = 760.34
    pre_r08_origin_main_det_ms = 813.78

    # 2. Measure vectorized batched M=1,024 across NumPy (f32, f64, warm, cold) & PyTorch
    serial_plan = compile_protocol_plan(serial_steps, spec=serial_spec)
    np_f32_timing = _time_fn_ms(
        lambda: rehearse_batched_monte_carlo(
            serial_plan, n_worlds=n_worlds, seed=42, config=serial_cfg, backend="numpy", dtype="float32"
        ),
        warmup=5,
        repeats=40,
    )
    np_f64_timing = _time_fn_ms(
        lambda: rehearse_batched_monte_carlo(
            serial_plan, n_worlds=n_worlds, seed=42, config=serial_cfg, backend="numpy", dtype="float64"
        ),
        warmup=5,
        repeats=40,
    )
    np_warm_e2e_timing = _time_fn_ms(
        lambda: rehearse_batched_monte_carlo(
            serial_steps, n_worlds=n_worlds, seed=42, spec=serial_spec, config=serial_cfg, backend="numpy", dtype="float32"
        ),
        warmup=5,
        repeats=40,
    )
    np_cold_e2e_timing = _time_fn_ms(
        lambda: rehearse_batched_monte_carlo(
            compile_protocol_plan(serial_steps, spec=serial_spec, use_cache=False),
            n_worlds=n_worlds,
            seed=42,
            config=serial_cfg,
            backend="numpy",
            dtype="float32",
        ),
        warmup=3,
        repeats=25,
    )

    torch_timings: dict[str, Any] = {}
    if torch is not None:
        torch_timings["cpu_float32"] = _time_fn_ms(
            lambda: rehearse_batched_monte_carlo(
                serial_plan,
                n_worlds=n_worlds,
                seed=42,
                config=serial_cfg,
                backend="torch",
                device="cpu",
                dtype="float32",
            ),
            warmup=4,
            repeats=25,
        )
        if torch.cuda.is_available():  # pragma: no cover - populated on CUDA nodes
            def _cuda_run() -> None:
                rehearse_batched_monte_carlo(
                    serial_plan,
                    n_worlds=n_worlds,
                    seed=42,
                    config=serial_cfg,
                    backend="torch",
                    device="cuda",
                    dtype="float32",
                )
                torch.cuda.synchronize()

            torch_timings["cuda_float32"] = _time_fn_ms(_cuda_run, warmup=5, repeats=40)

    # 3. Evaluate all 4 physical hazard workloads at M=1,024
    workload_summaries: dict[str, Any] = {}
    for w_name, (w_steps, w_spec, w_cfg) in workloads.items():
        w_plan = compile_protocol_plan(w_steps, spec=w_spec)
        w_time = _time_fn_ms(
            lambda p=w_plan, c=w_cfg: rehearse_batched_monte_carlo(
                p, n_worlds=n_worlds, seed=42, config=c, backend="numpy", dtype="float32"
            ),
            warmup=3,
            repeats=25,
        )
        mc_out = rehearse_batched_monte_carlo(
            w_plan, n_worlds=n_worlds, seed=42, config=w_cfg, backend="numpy", dtype="float64"
        )
        workload_summaries[w_name] = {
            "steps": len(w_steps),
            "n_worlds": n_worlds,
            "n_wells": mc_out["n_wells"],
            "n_active_wells": mc_out["n_active_wells"],
            "latency_p50_ms": w_time["p50_ms"],
            "latency_mean_ms": w_time["mean_ms"],
            "deterministic_approved": mc_out["deterministic_approved"],
            "hardware_gate_approved": mc_out["hardware_gate_approved"],
            "failure_probabilities": {
                k: round(v, 6) for k, v in mc_out["failure_probabilities"].items()
            },
            "clopper_pearson_95_ucb": {
                k: round(v, 6) for k, v in mc_out["clopper_pearson_ucb"].items()
            },
            "wilson_95_ucb": {
                k: round(v, 6) for k, v in mc_out["wilson_ucb"].items()
            },
            "cvar_95": mc_out["cvar"],
            "mean_total_evap_loss_ul": mc_out["mean_total_evap_loss_ul"],
        }

    # Also compare V-bottom vs Flat-bottom directly on Workload 3
    dv_steps, dv_spec, _ = workloads["flat_bottom_marginal_deadvol"]
    v_bottom_res = rehearse_batched_monte_carlo(
        dv_steps,
        n_worlds=n_worlds,
        seed=42,
        spec=dv_spec,
        config=MonteCarloPhysicsConfig(plate_geometry="v_bottom"),
        backend="numpy",
    )
    flat_bottom_res = rehearse_batched_monte_carlo(
        dv_steps,
        n_worlds=n_worlds,
        seed=42,
        spec=dv_spec,
        config=MonteCarloPhysicsConfig(plate_geometry="flat_bottom"),
        backend="numpy",
    )

    speedup_vs_origin_main_f32 = round(pre_r08_origin_main_mc_ms / np_f32_timing["p50_ms"], 2)
    speedup_vs_origin_main_f64 = round(pre_r08_origin_main_mc_ms / np_f64_timing["p50_ms"], 2)
    speedup_vs_opt_scalar_f32 = round(scalar_mc_timing["p50_ms"] / np_f32_timing["p50_ms"], 2)
    speedup_vs_opt_scalar_f64 = round(scalar_mc_timing["p50_ms"] / np_f64_timing["p50_ms"], 2)
    scalar_hotpath_speedup = round(pre_r08_origin_main_det_ms / scalar_det_timing["p50_ms"], 2)

    return {
        "round": "R08",
        "repo": "lab-rehearsal",
        "layer": "L4",
        "benchmark": "batched_1024_world_monte_carlo_wet_lab_physics_squeeze",
        "n_worlds": n_worlds,
        "target_latency_ms": 5.0,
        "target_met_sub_5ms": bool(np_f32_timing["p50_ms"] < 5.0 and np_f64_timing["p50_ms"] < 5.0),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "numpy_version": np.__version__,
            "torch_version": torch.__version__ if torch is not None else None,
            "cuda_available": bool(torch is not None and torch.cuda.is_available()),
        },
        "before_vs_after_serial_dilution_43step": {
            "pre_r08_origin_main_1024x_rehearse_verify_ms": pre_r08_origin_main_det_ms,
            "pre_r08_origin_main_1024_mc_ms": pre_r08_origin_main_mc_ms,
            "r08_optimized_scalar_1024x_rehearse_verify": scalar_det_timing,
            "r08_optimized_scalar_1024_mc": scalar_mc_timing,
            "r08_batched_numpy_float32_precompiled": np_f32_timing,
            "r08_batched_numpy_float64_precompiled": np_f64_timing,
            "r08_batched_numpy_float32_warm_e2e": np_warm_e2e_timing,
            "r08_batched_numpy_float32_cold_uncached_e2e": np_cold_e2e_timing,
            "r08_batched_torch": torch_timings,
            "scalar_core_hotpath_speedup_x": scalar_hotpath_speedup,
            "speedup_vs_origin_main_numpy_f32_x": speedup_vs_origin_main_f32,
            "speedup_vs_origin_main_numpy_f64_x": speedup_vs_origin_main_f64,
            "speedup_vs_optimized_scalar_numpy_f32_x": speedup_vs_opt_scalar_f32,
            "speedup_vs_optimized_scalar_numpy_f64_x": speedup_vs_opt_scalar_f64,
            "throughput_worlds_per_sec_numpy_f32": round(n_worlds / (np_f32_timing["p50_ms"] / 1000.0), 1),
        },
        "v_bottom_vs_flat_bottom_starvation_gate": {
            "deterministic_core_approved": v_bottom_res["deterministic_approved"],
            "v_bottom": {
                "p_aspirate_starvation": round(v_bottom_res["failure_probabilities"]["aspirate_starvation"], 6),
                "clopper_pearson_95_ucb": round(v_bottom_res["clopper_pearson_ucb"]["aspirate_starvation"], 6),
                "hardware_gate_approved": v_bottom_res["hardware_gate_approved"],
            },
            "flat_bottom": {
                "p_aspirate_starvation": round(flat_bottom_res["failure_probabilities"]["aspirate_starvation"], 6),
                "clopper_pearson_95_ucb": round(flat_bottom_res["clopper_pearson_ucb"]["aspirate_starvation"], 6),
                "hardware_gate_approved": flat_bottom_res["hardware_gate_approved"],
            },
        },
        "workloads": workload_summaries,
    }


def main() -> int:
    out_path = REPO_ROOT / "results" / "r08_monte_carlo_squeeze.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = run_r08_squeeze_benchmark(n_worlds=1024)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    bva = report["before_vs_after_serial_dilution_43step"]
    print(
        f"Saved {out_path}:\n"
        f"  Origin/main scalar 1,024 MC:  {bva['pre_r08_origin_main_1024_mc_ms']:.2f} ms\n"
        f"  R08 optimized scalar 1,024 MC: {bva['r08_optimized_scalar_1024_mc']['p50_ms']:.2f} ms\n"
        f"  R08 batched NumPy f64 (1,024): {bva['r08_batched_numpy_float64_precompiled']['p50_ms']:.3f} ms "
        f"({bva['speedup_vs_origin_main_numpy_f64_x']}x vs main, "
        f"{bva['speedup_vs_optimized_scalar_numpy_f64_x']}x vs opt scalar)\n"
        f"  R08 batched NumPy f32 (1,024): {bva['r08_batched_numpy_float32_precompiled']['p50_ms']:.3f} ms "
        f"({bva['speedup_vs_origin_main_numpy_f32_x']}x vs main, "
        f"{bva['speedup_vs_optimized_scalar_numpy_f32_x']}x vs opt scalar)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
