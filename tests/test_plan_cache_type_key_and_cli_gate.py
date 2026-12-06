"""Regression tests: plan-cache keys distinguish value types; the CLI honours the hardware gate."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal import (  # noqa: E402
    DEFAULT_DECK_SPEC,
    DeckSpec,
    compile_protocol_plan,
    rehearse_batched_monte_carlo,
)


def _base() -> list[dict[str, Any]]:
    return [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 50},
        {"op": "dispense", "loc": "plate:A1", "vol": 50},
        {"op": "mix", "loc": "plate:A1", "vol": 20, "reps": 1},
        {"op": "drop_tip"},
    ]


def _with(idx: int, key: str, value: Any) -> list[dict[str, Any]]:
    steps = _base()
    steps[idx][key] = value
    return steps


@pytest.mark.parametrize(
    ("idx", "key", "good", "bad", "spec"),
    [
        (3, "reps", 1, True, DEFAULT_DECK_SPEC),
        (4, "allow_wet_drop", True, 1, DEFAULT_DECK_SPEC),
        (2, "air_dispense", False, 0, DEFAULT_DECK_SPEC),
        (1, "channels", 8, 8.0, DeckSpec(channels=8)),
    ],
    ids=["reps_true", "allow_wet_drop_1", "air_dispense_0", "channels_8.0"],
)
def test_plan_cache_does_not_reuse_verdict_across_equal_but_differently_typed_values(
    idx: int, key: str, good: Any, bad: Any, spec: DeckSpec
) -> None:
    good_steps = _with(idx, key, good)
    bad_steps = _with(idx, key, bad)

    uncached = compile_protocol_plan(bad_steps, spec, use_cache=False)
    assert uncached.deterministic_approved is False
    assert any(v["rule"] == "schema_valid" for v in uncached.deterministic_violations)

    warm = rehearse_batched_monte_carlo(good_steps, n_worlds=64, seed=0, spec=spec)
    assert warm["deterministic_approved"] is True

    res = rehearse_batched_monte_carlo(bad_steps, n_worlds=64, seed=0, spec=spec)
    assert res["deterministic_approved"] is False
    assert res["hardware_gate_approved"] is False
    assert any(v["rule"] == "schema_valid" for v in res["deterministic_violations"])

    # The valid protocol keeps hitting its own cache entry.
    assert compile_protocol_plan(good_steps, spec).deterministic_approved is True


_EXACT_MULTI = [
    {"op": "pick_up_tip"},
    {"op": "aspirate", "loc": "res:1", "vol": 300.0},
    {"op": "dispense", "loc": "plate:A1", "vol": 100.0, "air_dispense": True},
    {"op": "dispense", "loc": "plate:A2", "vol": 100.0, "air_dispense": True},
    {"op": "dispense", "loc": "plate:A3", "vol": 100.0, "air_dispense": True},
    {"op": "drop_tip"},
]


def _run_cli(tmp_path: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    proto = tmp_path / "exact_multi.json"
    proto.write_text(json.dumps(_EXACT_MULTI), encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "demo" / "rehearse.py"),
            str(proto),
            "--memory",
            str(tmp_path / "runs.jsonl"),
            "--monte-carlo",
            "512",
            "--seed",
            "42",
            "--mc-backend",
            "batched",
            *extra,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_batched_exits_nonzero_when_hardware_gate_rejects(tmp_path: Path) -> None:
    proc = _run_cli(tmp_path, "--json")
    assert proc.returncode != 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload[0]["approved"] is True
    assert payload[0]["monte_carlo"]["hardware_gate_approved"] is False


def test_cli_batched_text_mode_reports_gate_failure(tmp_path: Path) -> None:
    proc = _run_cli(tmp_path)
    assert proc.returncode != 0, proc.stderr
    assert "VERIFY:   PASS" in proc.stdout
    assert "GATE:     FAIL" in proc.stdout
