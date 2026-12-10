"""Score the deck collision / reachability gate (issue #44) and measure its latency overhead.

Writes `results/deck_collision_suite.json` with:
  * planted suite (20 collisions + 20 clean) confusion matrix,
  * mutation suite (>= 50 cases labeled by the independent dense-sampling oracle or by the
    documented deck-conflict rules) confusion matrix, recall and precision,
  * serial-dilution verdict with and without the deck gate,
  * p50 latency of `rehearse + verify` vs `rehearse_with_deck_gate` on the 43-step protocol.
"""

from __future__ import annotations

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

from lab_rehearsal.core import rehearse, verify  # noqa: E402
from lab_rehearsal.deck_collision import (  # noqa: E402
    DECK_RULES_VERSION,
    default_serial_dilution_layout,
    gated_batched_monte_carlo,
    rehearse_with_deck_gate,
)
from lab_rehearsal.deck_collision_suite import (  # noqa: E402
    build_mutation_suite,
    build_planted_suite,
    load_serial_dilution,
    score_twin,
)


def _p50_ms(fn: Callable[[], Any], repeats: int = 200, warmup: int = 10) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(samples), 4)


def run_benchmark(repeats: int = 200) -> dict[str, Any]:
    steps = load_serial_dilution()
    layout = default_serial_dilution_layout()
    planted = build_planted_suite()
    mutation = build_mutation_suite()

    core_ok, _ = verify(*rehearse(steps))
    gated = rehearse_with_deck_gate(steps, layout)

    core_ms = _p50_ms(lambda: verify(*rehearse(steps)), repeats)
    gated_ms = _p50_ms(lambda: rehearse_with_deck_gate(steps, layout), repeats)

    collide = next(c for c in planted if c["label"])
    mc_skip = gated_batched_monte_carlo(collide["steps"], collide["layout"], n_worlds=64, backend="numpy")

    return {
        "benchmark": "deck_collision_reachability_gate",
        "deck_rules_version": DECK_RULES_VERSION,
        "environment": {"python_version": platform.python_version(), "platform": platform.platform()},
        "planted_suite": score_twin(planted),
        "mutation_suite": score_twin(mutation),
        "mutation_label_sources": sorted({c["label_source"] for c in mutation}),
        "serial_dilution": {
            "core_deterministic_approved": core_ok,
            "deck_gate_approved": gated["deck_approved"],
            "combined_approved": gated["approved"],
        },
        "latency_p50_ms": {
            "repeats": repeats,
            "rehearse_verify": core_ms,
            "rehearse_verify_plus_deck_gate": gated_ms,
            "overhead_pct": round(100.0 * (gated_ms - core_ms) / core_ms, 2),
        },
        "monte_carlo_behind_gate": {
            "case": collide["id"],
            "monte_carlo_skipped": mc_skip["monte_carlo_skipped"],
            "skip_reason": mc_skip.get("skip_reason"),
        },
    }


def main() -> int:
    out_path = REPO_ROOT / "results" / "deck_collision_suite.json"
    report = run_benchmark()
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    m = report["mutation_suite"]
    lat = report["latency_p50_ms"]
    print(
        f"Saved {out_path}\n"
        f"  planted: tp={report['planted_suite']['tp']} fp={report['planted_suite']['fp']} "
        f"tn={report['planted_suite']['tn']} fn={report['planted_suite']['fn']}\n"
        f"  mutation ({m['n_cases']} cases): recall={m['recall']} precision={m['precision']}\n"
        f"  latency p50: core {lat['rehearse_verify']} ms, +deck gate {lat['rehearse_verify_plus_deck_gate']} ms "
        f"({lat['overhead_pct']}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
