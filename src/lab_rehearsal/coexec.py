"""Duty cycle, time padding and rehearsed co-execution of several op-level protocols.

One op-level protocol (``pick_up_tip`` / ``aspirate`` / ``dispense`` / ``mix`` / ``drop_tip`` /
``incubate`` / ``seal`` / ``thaw``) keeps the pipette busy only between incubations. This module:

* times every op with a documented ``TimingModel`` and reports the robot duty cycle;
* splits a protocol into atomic blocks that may not be interleaved with another protocol: a tip
  cycle (``pick_up_tip`` ... ``drop_tip``) is one block, so a different protocol never runs while
  a tip is mounted;
* classifies incubations as ``tight_window`` (<= ``tight_max_s``; the next block is coupled to
  the end of the hold, reserving the pipette at the deadline) or ``flexible_hold``;
* interleaves several protocols on one pipette, rejecting write/write and read-after-write well
  conflicts between protocols, and re-runs the full ``rehearse`` + ``verify`` physical checks on
  the merged step stream, so tips, volumes and contamination are validated for the interleaved
  trajectory itself;
* exports a ``protocol-trajectory/v1`` record for sequence-model training.

Durations are estimates, not measured robot times.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

from lab_rehearsal.core import DEFAULT_DECK_SPEC, DeckSpec, rehearse, verify

TRAJECTORY_SCHEMA = "protocol-trajectory/v1"
_WRITE_OPS = frozenset({"dispense", "mix"})
_READ_OPS = frozenset({"aspirate", "mix"})


@dataclass(frozen=True)
class TimingModel:
    move_s: float = 3.0
    tip_s: float = 4.0
    flow_ul_per_s: float = 92.86
    seal_s: float = 20.0
    thaw_s: float = 300.0
    tight_max_s: float = 600.0


def op_seconds(step: Mapping[str, Any], timing: TimingModel = TimingModel()) -> float:
    """Pipette-busy seconds of one op (incubations are passive and return 0)."""
    op = step.get("op")
    if op in ("pick_up_tip", "drop_tip"):
        return timing.tip_s
    vol = float(step.get("vol") or 0.0)
    if op in ("aspirate", "dispense"):
        return timing.move_s + vol / timing.flow_ul_per_s
    if op == "mix":
        return timing.move_s + int(step.get("reps") or 1) * 2 * vol / timing.flow_ul_per_s
    if op == "seal":
        return timing.seal_s
    return 0.0


def passive_seconds(step: Mapping[str, Any], timing: TimingModel = TimingModel()) -> float:
    if step.get("op") == "incubate":
        return float(step.get("duration_s") or 0.0)
    if step.get("op") == "thaw":
        return timing.thaw_s
    return 0.0


@dataclass
class Block:
    protocol_id: str
    first: int
    steps: list[dict[str, Any]]
    kind: str  # active | hold
    duration_s: float
    pad_class: str | None = None
    start_s: float = math.nan

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


def atomic_blocks(
    protocol_id: str, steps: Sequence[Mapping[str, Any]], timing: TimingModel = TimingModel()
) -> list[Block]:
    """Split a protocol into non-interleavable blocks (tip cycles, holds, stray ops)."""
    blocks: list[Block] = []
    cur: list[dict[str, Any]] = []
    cur_first = 0
    tip_on = False

    def flush() -> None:
        nonlocal cur
        if cur:
            blocks.append(Block(protocol_id, cur_first, cur, "active",
                                round(sum(op_seconds(s, timing) for s in cur), 3)))
            cur = []

    for i, raw in enumerate(steps):
        step = dict(raw)
        passive = passive_seconds(step, timing)
        if passive > 0 and not tip_on:
            flush()
            pad = "tight_window" if passive <= timing.tight_max_s else "flexible_hold"
            blocks.append(Block(protocol_id, i, [step], "hold", passive, pad))
            continue
        if not cur:
            cur_first = i
        cur.append(step)
        if step.get("op") == "pick_up_tip":
            tip_on = True
        elif step.get("op") == "drop_tip":
            tip_on = False
            flush()
    flush()
    return blocks


def duty_cycle(steps: Sequence[Mapping[str, Any]], timing: TimingModel = TimingModel()) -> dict[str, float]:
    active = sum(op_seconds(s, timing) for s in steps)
    passive = sum(passive_seconds(s, timing) for s in steps)
    span = active + passive
    return {
        "active_s": round(active, 3),
        "passive_s": round(passive, 3),
        "span_s": round(span, 3),
        "duty_cycle": round(active / span, 4) if span else 0.0,
    }


def well_conflicts(
    protocols: Mapping[str, Sequence[Mapping[str, Any]]], spec: DeckSpec = DEFAULT_DECK_SPEC
) -> list[str]:
    """Wells written by one protocol and written or read by another.

    Shared reservoirs that are only aspirated from and waste locations are allowed; ``verify``
    still checks reservoir volume on the merged stream."""
    writes: dict[str, set[str]] = {}
    reads: dict[str, set[str]] = {}
    for pid, steps in protocols.items():
        for s in steps:
            loc = s.get("loc")
            if not isinstance(loc, str) or loc in spec.waste_locs:
                continue
            if s.get("op") in _WRITE_OPS:
                writes.setdefault(loc, set()).add(pid)
            if s.get("op") in _READ_OPS:
                reads.setdefault(loc, set()).add(pid)
    out: list[str] = []
    for loc, writers in sorted(writes.items()):
        others = (writers | reads.get(loc, set()))
        if len(others) > 1:
            out.append(f"{loc}: written by {sorted(writers)}, used by {sorted(others)}")
    return out


@dataclass
class CoexecResult:
    trajectory_id: str
    protocol_ids: list[str]
    blocks: list[Block]
    merged_steps: list[dict[str, Any]]
    ok: bool
    violations: list[Any]
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        alias = {pid: f"P{i + 1}" for i, pid in enumerate(self.protocol_ids)}
        events = []
        lines = [
            f"<trajectory id={self.trajectory_id} protocols={len(self.protocol_ids)} "
            f"makespan_s={self.metrics.get('makespan_s', 0):g} rehearsal_ok={self.ok}>"
        ]
        lines += [f"{alias[p]} = {p}" for p in self.protocol_ids]
        for n, b in enumerate(sorted(self.blocks, key=lambda b: (b.start_s, b.protocol_id, b.first))):
            text = "; ".join(_op_text(s) for s in b.steps)
            resource = "pipette" if b.kind == "active" else str(b.steps[0].get("loc", "bench"))
            events.append({
                "t_start": round(b.start_s, 3), "t_end": round(b.end_s, 3), "protocol_id": b.protocol_id,
                "op_index": n, "step_index": b.first, "kind": b.kind, "resource": resource,
                "text": text, "pad_class": b.pad_class,
            })
            pad = f" pad={b.pad_class}" if b.pad_class else ""
            lines.append(f"[{b.start_s:.0f}-{b.end_s:.0f}] {alias[b.protocol_id]} {b.kind.upper()} "
                         f"{resource}{pad} | {text}")
        return {
            "schema": TRAJECTORY_SCHEMA,
            "trajectory_id": self.trajectory_id,
            "protocol_ids": self.protocol_ids,
            "time_unit": "s",
            "deck_slots": None,
            "capacities": {"pipette": 1},
            "events": events,
            "metrics": self.metrics,
            "text": "\n".join(lines),
        }


def _op_text(step: Mapping[str, Any]) -> str:
    parts = [str(step.get("op"))]
    for key in ("loc", "vol", "reps", "temp_c", "duration_s"):
        if key in step:
            parts.append(f"{key}={step[key]}")
    return " ".join(parts)


def _units(blocks: list[Block]) -> list[list[Block]]:
    units: list[list[Block]] = []
    i = 0
    while i < len(blocks):
        b = blocks[i]
        if b.pad_class == "tight_window" and i + 1 < len(blocks) and blocks[i + 1].kind == "active":
            blocks[i + 1].pad_class = "tight_window"
            units.append([b, blocks[i + 1]])
            i += 2
        else:
            units.append([b])
            i += 1
    return units


def _free(busy: list[tuple[float, float]], s: float, e: float) -> bool:
    return e <= s or all(e <= a or s >= b for a, b in busy)


def coexecute(
    protocols: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    spec: DeckSpec = DEFAULT_DECK_SPEC,
    timing: TimingModel = TimingModel(),
    trajectory_id: str = "traj_0",
    allow_conflicts: bool = False,
) -> CoexecResult:
    """Interleave protocols on one pipette and rehearse the merged step stream."""
    conflicts = well_conflicts(protocols, spec)
    if conflicts and not allow_conflicts:
        raise ValueError("protocols share wells: " + "; ".join(conflicts[:5]))
    units = {pid: _units(atomic_blocks(pid, steps, timing)) for pid, steps in protocols.items()}
    nxt = {pid: 0 for pid in units}
    ready = {pid: 0.0 for pid in units}
    busy: list[tuple[float, float]] = []
    placed: list[Block] = []
    while any(nxt[p] < len(units[p]) for p in units):
        best: tuple[float, float, str] | None = None
        for pid, us in units.items():
            if nxt[pid] >= len(us):
                continue
            unit = us[nxt[pid]]
            offs, t = [], 0.0
            for b in unit:
                offs.append(t)
                t += b.duration_s
            act = [(o, b) for o, b in zip(offs, unit) if b.kind == "active"]
            cands = sorted({ready[pid]} | {e - o for _, e in busy for o, _ in act if e - o > ready[pid]})
            start = next(c for c in cands if all(_free(busy, c + o, c + o + b.duration_s) for o, b in act))
            remaining = sum(b.duration_s for u in us[nxt[pid]:] for b in u)
            key = (start, -remaining, pid)
            if best is None or key < best:
                best = key
        assert best is not None
        start, _, pid = best
        t = start
        for b in units[pid][nxt[pid]]:
            b.start_s = t
            if b.kind == "active" and b.duration_s > 0:
                busy.append((b.start_s, b.end_s))
            placed.append(b)
            t = b.end_s
        ready[pid] = t
        nxt[pid] += 1
    order = sorted(placed, key=lambda b: (b.start_s, b.kind != "hold", b.protocol_id, b.first))
    merged = [s for b in order for s in b.steps]
    trace, end = rehearse(merged, spec=spec)
    ok, violations = verify(trace, end)
    makespan = max((b.end_s for b in placed), default=0.0)
    per = {pid: duty_cycle(steps, timing) for pid, steps in protocols.items()}
    serial = sum(v["span_s"] for v in per.values())
    active = sum(v["active_s"] for v in per.values())
    metrics: dict[str, Any] = {
        "n_protocols": len(protocols),
        "makespan_s": round(makespan, 3),
        "serial_makespan_s": round(serial, 3),
        "speedup_vs_serial": round(serial / makespan, 4) if makespan else 1.0,
        "pipette_utilization": round(active / makespan, 4) if makespan else 0.0,
        "pipette_utilization_serial": round(active / serial, 4) if serial else 0.0,
        "n_tight_windows": sum(1 for b in placed if b.kind == "hold" and b.pad_class == "tight_window"),
        "well_conflicts": conflicts,
        "rehearsal_ok": ok,
        "n_violations": len(violations),
        "per_protocol": per,
    }
    return CoexecResult(trajectory_id, list(protocols), placed, merged, ok, list(violations), metrics)


__all__ = [
    "Block",
    "CoexecResult",
    "TRAJECTORY_SCHEMA",
    "TimingModel",
    "atomic_blocks",
    "coexecute",
    "duty_cycle",
    "op_seconds",
    "passive_seconds",
    "well_conflicts",
]
