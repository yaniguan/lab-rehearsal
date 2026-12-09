"""Planted and mutation-derived collision cases plus an independent labeler (issue #44).

Labels never come from `deck_collision.check_deck` itself:

* motion cases are labeled by `oracle_motion_collides`, a dense point-sampling check that
  walks every horizontal travel leg in 0.5 mm increments and tests each nozzle/tip sample
  point against every obstacle box (no Liang-Barsky slab test, no Minkowski expansion);
* static and reach cases carry a label fixed by construction from the documented Opentrons
  deck-conflict rules (thermocycler-covered slots, Heater-Shaker adjacency and 53 mm limit,
  8-channel east/west of Heater-Shaker) and the arc out-of-bounds rule.

Labeling with `opentrons.simulate` is not done here (the package is not a dependency); the
case dicts carry the layout and steps needed to replay them through it later.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .deck_collision import (
    ARC_GENERAL_MARGIN_MM,
    ARC_IN_LABWARE_MARGIN_MM,
    MINIMUM_Z_MARGIN_MM,
    MULTICHANNEL_SPAN_Y_MM,
    TIP_RADIUS_MM,
    DeckModel,
    _loc_to_labware_well,
    build_deck_model,
    default_serial_dilution_layout,
)
from .core import TIPRACK_COORDS

REPO_ROOT = Path(__file__).resolve().parents[2]
SERIAL_DILUTION_PATH = REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json"


def _sample_offsets(channels: int) -> list[tuple[float, float]]:
    offs: list[tuple[float, float]] = []
    nozzles = range(8) if channels == 8 else range(1)
    for n in nozzles:
        for k in range(8):
            ang = 2.0 * math.pi * k / 8.0
            offs.append((TIP_RADIUS_MM * math.cos(ang), -9.0 * n + TIP_RADIUS_MM * math.sin(ang)))
        offs.append((0.0, -9.0 * n))
    return offs


def oracle_motion_collides(steps: Sequence[Mapping[str, Any]], model: DeckModel, step_mm: float = 0.5) -> bool:
    """Independent labeler: sample travel legs and test sample points against taller obstacles."""
    offsets = _sample_offsets(model.channels)
    prev: tuple[float, float, str] | None = None
    tip_on = False
    tip_i = 0
    nozzle_max = model.robot.max_nozzle_z_mm.get(model.channels)
    highest = max(o.top_z for o in model.obstacles)
    for step in steps:
        op = step.get("op")
        if op not in ("pick_up_tip", "drop_tip", "aspirate", "dispense", "mix"):
            continue
        if op == "pick_up_tip":
            loc = step.get("loc") or TIPRACK_COORDS[tip_i]
            tip_i += 1
        elif op == "drop_tip":
            loc = "trash:1"
        else:
            loc = step["loc"]
        lw_id, well = _loc_to_labware_well(loc)
        lw = model.labware[lw_id]
        dest = lw.well_xy(well)
        if prev is not None:
            reach = None if nozzle_max is None else nozzle_max - (model.tip_length_mm if tip_on else 0.0)
            if "travel_z" in step:
                tz = float(step["travel_z"])
            else:
                floor = lw.top_z if prev[2] == lw_id else highest
                margin = ARC_IN_LABWARE_MARGIN_MM if prev[2] == lw_id else ARC_GENERAL_MARGIN_MM
                if reach is not None and floor + MINIMUM_Z_MARGIN_MM > reach:
                    return True
                tz = floor + margin if reach is None else min(reach - MINIMUM_Z_MARGIN_MM, floor + margin)
            dist = math.hypot(dest[0] - prev[0], dest[1] - prev[1])
            n = max(1, int(math.ceil(dist / step_mm)))
            for j in range(n + 1):
                t = j / n
                cx = prev[0] + t * (dest[0] - prev[0])
                cy = prev[1] + t * (dest[1] - prev[1])
                for ox, oy in offsets:
                    px, py = cx + ox, cy + oy
                    for ob in model.obstacles:
                        if ob.top_z > tz and ob.x0 <= px <= ob.x1 and ob.y0 <= py <= ob.y1:
                            return True
        if op == "pick_up_tip":
            tip_on = True
        elif op == "drop_tip":
            tip_on = False
        prev = (dest[0], dest[1], lw_id)
    return False


def load_serial_dilution() -> list[dict[str, Any]]:
    return json.loads(SERIAL_DILUTION_PATH.read_text(encoding="utf-8"))


def _force_z(steps: list[dict[str, Any]], z: float, ops: tuple[str, ...] = ("aspirate", "dispense")) -> list[dict[str, Any]]:
    out = copy.deepcopy(steps)
    for s in out:
        if s.get("op") in ops:
            s["travel_z"] = z
    return out


def _layout(slots: Mapping[str, str], extra: Mapping[str, Mapping[str, Any]] | None = None, **kw: Any) -> dict[str, Any]:
    lay = default_serial_dilution_layout("OT-2")
    for lw_id, slot in slots.items():
        lay["labware"][lw_id]["slot"] = slot
    for k, v in (extra or {}).items():
        lay["labware"][k] = dict(v)
    lay.update(kw)
    return lay


def _case(case_id: str, family: str, steps: list[dict[str, Any]], layout: dict[str, Any], label: bool | None, source: str) -> dict[str, Any]:
    return {"id": case_id, "family": family, "steps": steps, "layout": layout, "label": label, "label_source": source}


def _label_motion(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for c in cases:
        if c["label"] is None:
            c["label"] = oracle_motion_collides(c["steps"], build_deck_model(c["layout"]))
            c["label_source"] = "dense_sampling_oracle"
    return cases


def build_planted_suite() -> list[dict[str, Any]]:
    """20 cases with planted travel collisions and 20 matching clean cases."""
    base = load_serial_dilution()
    cases: list[dict[str, Any]] = []
    # Reservoir in slot 3, plate in slot 1: every res->plate leg crosses slot 2.
    blockers = [
        ("opentrons_15_tuberack_falcon_15ml_conical", 124.35),
        ("opentrons_6_tuberack_falcon_50ml_conical", 120.3),
        ("opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap", 79.85),
        ("opentrons_96_tiprack_1000ul", 97.47),
        ("opentrons_96_tiprack_300ul", 64.49),
    ]
    k = 0
    for load_name, height in blockers:
        for frac in (0.35, 0.55, 0.75, 0.95):
            z = round(max(40.0, height * frac), 2)  # above reservoir (31.4) and tip rack row, below blocker
            if z >= height:
                z = height - 1.0
            lay = _layout({"plate": "1", "res": "3", "tiprack": "4"}, {"blocker": {"slot": "2", "load_name": load_name}})
            cases.append(_case(f"planted_collide_{k:02d}", "planted_collide", _force_z(base, z), lay, True, "planted"))
            # Same z, blocker moved off the path to slot 8.
            lay_clean = _layout({"plate": "1", "res": "3", "tiprack": "4"}, {"blocker": {"slot": "8", "load_name": load_name}})
            z_clean = max(z, 65.0)  # clears the tip rack in slot 4 on tip pickup moves (not forced here)
            cases.append(_case(f"planted_clean_{k:02d}", "planted_clean", _force_z(base, z_clean), lay_clean, False, "planted"))
            k += 1
    return cases


def build_mutation_suite() -> list[dict[str, Any]]:
    """Mutation-derived cases over the serial dilution: tall racks, thermocycler, low travel_z, long tips."""
    base = load_serial_dilution()
    cases: list[dict[str, Any]] = []

    # 1. Tall tube rack swapped into each free slot, forced travel at 60 mm (motion oracle labels).
    for slot in ("2", "4", "5", "6", "7", "8", "9", "10", "11"):
        lay = _layout({"plate": "1", "res": "3", "tiprack": "2" if slot != "2" else "6"},
                      {"tubes": {"slot": slot, "load_name": "opentrons_15_tuberack_falcon_15ml_conical"}})
        cases.append(_case(f"tall_rack_slot{slot}_z60", "tall_rack", _force_z(base, 66.0), lay, None, ""))

    # 2. Forced low travel_z sweep across the default layout (tip rack in slot 3 is 64.49 mm).
    for z in (10.0, 14.0, 16.0, 25.0, 31.0, 33.0, 50.0, 64.0, 66.0, 80.0):
        lay = _layout({"plate": "1", "res": "2", "tiprack": "3"})
        cases.append(_case(f"low_z_{z:g}", "low_travel_z", _force_z(base, z), lay, None, ""))
    for z in (20.0, 40.0, 70.0):
        lay = _layout({"plate": "1", "res": "3", "tiprack": "2"})
        cases.append(_case(f"low_z_tips_between_{z:g}", "low_travel_z", _force_z(base, z, ("aspirate", "dispense", "drop_tip")), lay, None, ""))

    # 3. Thermocycler added in slot 7 (covers 7, 8, 10, 11) with labware in a covered slot or not.
    for slot, collide in (("8", True), ("10", True), ("11", True), ("9", False), ("5", False), ("6", False)):
        lay = _layout({"plate": "1", "res": "2", "tiprack": "3"},
                      {"pcr": {"slot": "7", "load_name": "nest_96_wellplate_100ul_pcr_full_skirt", "module": "thermocyclerModuleV1"},
                       "tubes": {"slot": slot, "load_name": "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap"}})
        cases.append(_case(f"thermocycler_with_slot{slot}", "thermocycler", copy.deepcopy(base), lay, collide, "deck_conflict_rule"))
    # Thermocycler plate as a destination with forced low travel: motion oracle.
    for z in (60.0, 120.0):
        lay = _layout({"plate": "1", "res": "2", "tiprack": "3"},
                      {"pcr": {"slot": "7", "load_name": "nest_96_wellplate_100ul_pcr_full_skirt", "module": "thermocyclerModuleV1"}})
        steps = copy.deepcopy(base)
        steps.insert(-1, {"op": "aspirate", "loc": "res:1", "vol": 50})
        steps.insert(-1, {"op": "dispense", "loc": "pcr:A1", "vol": 50, "travel_z": z})
        cases.append(_case(f"thermocycler_dest_z{z:g}", "thermocycler", steps, lay, None, ""))

    # 4. Long tips with tall stacks: arc out of bounds when the tip-end ceiling drops below the stack.
    stacks = [
        ("opentrons_6_tuberack_falcon_50ml_conical", "temperatureModuleV2"),   # 200.39 mm
        ("opentrons_15_tuberack_falcon_15ml_conical", "temperatureModuleV2"),  # 204.44 mm
        ("opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap", "temperatureModuleV2"),  # 159.94 mm
        ("opentrons_15_tuberack_falcon_15ml_conical", None),                   # 124.35 mm
    ]
    tips = [("opentrons_96_tiprack_20ul", 216.5), ("opentrons_96_tiprack_300ul", 195.62), ("opentrons_96_tiprack_1000ul", 167.4)]
    for load_name, module in stacks:
        top = (80.09 if module else 0.0) + {"opentrons_6_tuberack_falcon_50ml_conical": 120.3,
                                            "opentrons_15_tuberack_falcon_15ml_conical": 124.35,
                                            "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap": 79.85}[load_name]
        for tip_name, reach in tips:
            lay = _layout({"plate": "1", "res": "2", "tiprack": "3"},
                          {"tubes": {"slot": "9", "load_name": load_name, **({"module": module} if module else {})}})
            lay["labware"]["tiprack"]["load_name"] = tip_name
            label = top + MINIMUM_Z_MARGIN_MM > reach
            cases.append(_case(f"long_tips_{tip_name.split('_')[-1]}_{load_name}_{'mod' if module else 'deck'}",
                               "long_tips", copy.deepcopy(base), lay, label, "arc_out_of_bounds_rule"))

    # 5. Heater-shaker deck-conflict and 8-channel access rules.
    hs = {"slot": "5", "load_name": "corning_96_wellplate_360ul_flat", "module": "heaterShakerModuleV1"}
    for slot, load_name, label in (
        ("4", "opentrons_15_tuberack_falcon_15ml_conical", True),
        ("6", "opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap", True),
        ("6", "opentrons_96_tiprack_300ul", False),
        ("8", "opentrons_15_tuberack_falcon_15ml_conical", False),
        ("6", "corning_96_wellplate_360ul_flat", False),
    ):
        lay = _layout({"plate": "1", "res": "2", "tiprack": "3"}, {"hs": hs, "side": {"slot": slot, "load_name": load_name}})
        cases.append(_case(f"hs_adjacent_slot{slot}_{load_name}", "heater_shaker", copy.deepcopy(base), lay, label, "deck_conflict_rule"))
    lay = _layout({"plate": "1", "res": "2", "tiprack": "3"}, {"hs": hs, "tc_like": {"slot": "2", "load_name": "nest_12_reservoir_15ml", "module": "temperatureModuleV2"}})
    lay["labware"]["res"]["slot"] = "9"
    cases.append(_case("hs_adjacent_module", "heater_shaker", copy.deepcopy(base), lay, True, "deck_conflict_rule"))

    eight = [{"op": "pick_up_tip", "channels": 8, "loc": "tiprack:A1"},
             {"op": "aspirate", "loc": "res:1", "vol": 50, "channels": 8},
             {"op": "dispense", "loc": "plate:A1", "vol": 50, "channels": 8},
             {"op": "drop_tip", "channels": 8}]
    for plate_slot, label in (("4", True), ("6", True), ("1", False), ("8", False)):
        lay = _layout({"plate": plate_slot, "res": "2" if plate_slot != "2" else "9", "tiprack": "3"}, {"hs": hs}, channels=8)
        if plate_slot == "6":
            lay["labware"]["tiprack"]["slot"] = "9"
        cases.append(_case(f"8ch_plate_slot{plate_slot}_hs5", "multichannel_hs", copy.deepcopy(eight), lay, label, "deck_conflict_rule"))
    for row, label in (("A", False), ("B", True)):
        steps = copy.deepcopy(eight)
        steps[2]["loc"] = f"plate:{row}1"
        lay = _layout({"plate": "1", "res": "2", "tiprack": "3"}, channels=8)
        cases.append(_case(f"8ch_overhang_row{row}", "multichannel_overhang", steps, lay, label, "nozzle_footprint_rule"))
    return _label_motion(cases)


def score_twin(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare `check_deck` deny decisions against the independent labels."""
    from .deck_collision import check_deck

    tp = fp = tn = fn = 0
    by_family: dict[str, dict[str, int]] = {}
    mismatches: list[str] = []
    for c in cases:
        denied = bool(check_deck(c["steps"], c["layout"]))
        lab = bool(c["label"])
        fam = by_family.setdefault(c["family"], {"n": 0, "positives": 0, "agree": 0})
        fam["n"] += 1
        fam["positives"] += int(lab)
        fam["agree"] += int(denied == lab)
        if denied and lab:
            tp += 1
        elif denied and not lab:
            fp += 1
            mismatches.append(c["id"])
        elif lab:
            fn += 1
            mismatches.append(c["id"])
        else:
            tn += 1
    return {
        "n_cases": len(cases),
        "n_positive": tp + fn,
        "n_negative": tn + fp,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": round(tp / (tp + fn), 6) if tp + fn else None,
        "precision": round(tp / (tp + fp), 6) if tp + fp else None,
        "by_family": by_family,
        "mismatches": mismatches,
    }
