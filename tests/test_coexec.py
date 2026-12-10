"""Duty cycle, time padding and rehearsed co-execution."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal.coexec import (  # noqa: E402
    TRAJECTORY_SCHEMA,
    atomic_blocks,
    coexecute,
    duty_cycle,
    well_conflicts,
)


def _assay(wells: list[str], incubate_s: float, stop_s: float = 120.0) -> list[dict]:
    steps: list[dict] = []
    for w in wells:
        steps += [{"op": "pick_up_tip"}, {"op": "aspirate", "loc": "res:1", "vol": 100.0},
                  {"op": "dispense", "loc": w, "vol": 100.0}, {"op": "drop_tip"}]
    steps.append({"op": "incubate", "loc": wells[0], "temp_c": 37.0, "duration_s": incubate_s})
    for w in wells:
        steps += [{"op": "pick_up_tip"}, {"op": "aspirate", "loc": "res:2", "vol": 50.0},
                  {"op": "dispense", "loc": w, "vol": 50.0}, {"op": "mix", "loc": w, "vol": 50.0, "reps": 3},
                  {"op": "drop_tip"}]
    steps.append({"op": "incubate", "loc": wells[0], "temp_c": 25.0, "duration_s": stop_s})
    steps += [{"op": "pick_up_tip"}, {"op": "aspirate", "loc": wells[0], "vol": 20.0},
              {"op": "dispense", "loc": "res:12", "vol": 20.0}, {"op": "drop_tip"}]
    return steps


def test_duty_cycle_and_atomic_tip_blocks() -> None:
    steps = _assay(["plate:A1", "plate:A2"], 1800)
    d = duty_cycle(steps)
    assert d["passive_s"] == 1920 and d["duty_cycle"] < 0.1
    blocks = atomic_blocks("p", steps)
    for b in blocks:
        ops = [s["op"] for s in b.steps]
        if b.kind == "active":
            assert ops[0] == "pick_up_tip" and ops[-1] == "drop_tip"
    pads = [b.pad_class for b in blocks if b.kind == "hold"]
    assert pads == ["flexible_hold", "tight_window"]


def test_well_conflicts() -> None:
    a = _assay(["plate:A1"], 600)
    b = _assay(["plate:B1"], 600)
    assert well_conflicts({"a": a, "b": b}) == []  # shared reservoirs are only aspirated
    clash = well_conflicts({"a": a, "c": _assay(["plate:A1"], 600)})
    assert clash and clash[0].startswith("plate:A1")
    with pytest.raises(ValueError, match="share wells"):
        coexecute({"a": a, "c": _assay(["plate:A1"], 600)})


def test_interleaved_trajectory_is_faster_and_rehearses_clean() -> None:
    protos = {
        "elisa_a": _assay(["plate:A1", "plate:A2"], 1800),
        "elisa_b": _assay(["plate:B1", "plate:B2"], 1500),
        "elisa_c": _assay(["plate:C1", "plate:C2"], 1200),
    }
    res = coexecute(protos)
    m = res.metrics
    assert res.ok, res.violations
    assert m["speedup_vs_serial"] > 2.0
    assert m["pipette_utilization"] > 2 * m["pipette_utilization_serial"]
    assert m["n_tight_windows"] == 3
    # every tight hold is followed immediately by its protocol's next block
    for pid in protos:
        mine = sorted((b for b in res.blocks if b.protocol_id == pid), key=lambda b: b.start_s)
        for prev, cur in zip(mine, mine[1:]):
            assert cur.start_s >= prev.end_s - 1e-9
            if prev.kind == "hold" and prev.pad_class == "tight_window":
                assert cur.start_s == pytest.approx(prev.end_s)
    # the pipette never holds two tips: tip cycles are never interleaved
    depth = 0
    for s in res.merged_steps:
        depth += {"pick_up_tip": 1, "drop_tip": -1}.get(s["op"], 0)
        assert depth in (0, 1)
    assert len(res.merged_steps) == sum(len(v) for v in protos.values())

    d = res.to_dict()
    assert d["schema"] == TRAJECTORY_SCHEMA and "rehearsal_ok=True" in d["text"]
    json.dumps(d)


def test_rehearsal_catches_shared_reservoir_overdraw() -> None:
    big = [{"op": "pick_up_tip"}] + [
        x for w in range(1, 13) for x in (
            {"op": "aspirate", "loc": "res:2", "vol": 200.0},
            {"op": "dispense", "loc": f"plate:D{w}", "vol": 200.0},
        )
    ] + [{"op": "drop_tip"}]
    other = [{"op": "pick_up_tip"}] + [
        x for w in range(1, 3) for x in (
            {"op": "aspirate", "loc": "res:2", "vol": 200.0},
            {"op": "dispense", "loc": f"plate:E{w}", "vol": 200.0},
        )
    ] + [{"op": "drop_tip"}]
    res = coexecute({"big": big, "other": other})
    assert not res.ok and res.metrics["n_violations"] > 0
