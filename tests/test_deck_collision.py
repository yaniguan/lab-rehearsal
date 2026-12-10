"""Issue #44: AABB deck occupancy, travel-height collision and reachability gate."""

from __future__ import annotations

import copy
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal import rehearse, verify  # noqa: E402
from lab_rehearsal.deck_collision import (  # noqa: E402
    DECK_RULE_NAMES,
    LabwareGeometry,
    build_deck_model,
    check_deck,
    default_serial_dilution_layout,
    gated_batched_monte_carlo,
    rehearse_with_deck_gate,
    segment_hits_box,
    strip_motion_keys,
)
from lab_rehearsal.deck_collision_suite import (  # noqa: E402
    build_mutation_suite,
    build_planted_suite,
    load_serial_dilution,
    oracle_motion_collides,
    score_twin,
)


def test_segment_hits_box_basic_cases() -> None:
    box = (10.0, 10.0, 20.0, 20.0)
    assert segment_hits_box((0.0, 15.0), (30.0, 15.0), box)
    assert not segment_hits_box((0.0, 0.0), (30.0, 5.0), box)
    assert segment_hits_box((12.0, 12.0), (12.0, 12.0), box)
    assert not segment_hits_box((0.0, 25.0), (30.0, 25.0), box)


def test_serial_dilution_verdict_unchanged_by_deck_gate() -> None:
    steps = load_serial_dilution()
    core_ok, core_viol = verify(*rehearse(steps))
    for robot in ("OT-2", "Flex"):
        out = rehearse_with_deck_gate(steps, default_serial_dilution_layout(robot))
        assert out["core_approved"] is core_ok is True
        assert out["deck_approved"] is True
        assert out["approved"] is True
        assert out["violations"] == core_viol == []


def test_travel_z_is_stripped_before_core() -> None:
    steps = [{"op": "pick_up_tip", "travel_z": 90.0}, {"op": "drop_tip"}]
    assert strip_motion_keys(steps) == [{"op": "pick_up_tip"}, {"op": "drop_tip"}]
    assert steps[0]["travel_z"] == 90.0


def test_planted_suite_twenty_collisions_twenty_clean() -> None:
    cases = build_planted_suite()
    assert sum(1 for c in cases if c["label"]) == 20
    assert sum(1 for c in cases if not c["label"]) == 20
    score = score_twin(cases)
    assert (score["tp"], score["fp"], score["tn"], score["fn"]) == (20, 0, 20, 0)


def test_mutation_suite_recall_precision_against_independent_labels() -> None:
    cases = build_mutation_suite()
    assert len(cases) >= 50
    assert all(c["label_source"] for c in cases)
    score = score_twin(cases)
    assert score["recall"] >= 0.95
    assert score["precision"] >= 0.95


def test_deny_reasons_are_structured_with_known_rule_names() -> None:
    case = next(c for c in build_planted_suite() if c["label"])
    viol = check_deck(case["steps"], case["layout"])
    assert viol
    assert {v["rule"] for v in viol} <= set(DECK_RULE_NAMES)
    assert all(v["step"] > 0 for v in viol if v["rule"] == "no_collision")
    assert any("blocker (124.35 mm)" in v["message"] for v in viol)


def test_low_forced_travel_over_tiprack_collides_and_arc_default_is_clean() -> None:
    steps = load_serial_dilution()
    layout = default_serial_dilution_layout()
    lay = copy.deepcopy(layout)
    lay["labware"]["res"]["slot"] = "3"
    lay["labware"]["tiprack"]["slot"] = "2"
    low = copy.deepcopy(steps)
    for s in low:
        if s["op"] in ("aspirate", "dispense"):
            s["travel_z"] = 40.0
    assert any(v["rule"] == "no_collision" for v in check_deck(low, lay))
    assert oracle_motion_collides(low, build_deck_model(lay))
    assert check_deck(steps, lay) == []


def test_thermocycler_covered_slot_is_deck_conflict() -> None:
    lay = default_serial_dilution_layout()
    lay["labware"]["pcr"] = {
        "slot": "7",
        "load_name": "nest_96_wellplate_100ul_pcr_full_skirt",
        "module": "thermocyclerModuleV1",
    }
    lay["labware"]["tubes"] = {"slot": "10", "load_name": "opentrons_15_tuberack_falcon_15ml_conical"}
    viol = check_deck(load_serial_dilution(), lay)
    assert any(v["rule"] == "deck_conflict" and "covered by the thermocycler" in v["message"] for v in viol)


def test_long_tip_arc_out_of_bounds_is_unreachable() -> None:
    lay = default_serial_dilution_layout()
    lay["labware"]["tiprack"]["load_name"] = "opentrons_96_tiprack_1000ul"
    lay["labware"]["tubes"] = {
        "slot": "9",
        "load_name": "opentrons_15_tuberack_falcon_15ml_conical",
        "module": "temperatureModuleV2",
    }
    viol = check_deck(load_serial_dilution(), lay)
    assert any(v["rule"] == "deck_reachable" and "arc out of bounds" in v["message"] for v in viol)


def test_labware_geometry_from_opentrons_definition() -> None:
    defn = {
        "parameters": {"loadName": "custom_tall_rack", "tipLength": None},
        "metadata": {"displayCategory": "tubeRack"},
        "dimensions": {"xDimension": 127.76, "yDimension": 85.48, "zDimension": 150.0},
        "wells": {"A1": {"x": 20.0, "y": 60.0, "z": 5.0}},
    }
    geom = LabwareGeometry.from_opentrons_definition(defn)
    assert geom.load_name == "custom_tall_rack"
    assert geom.z_dim == 150.0
    assert geom.wells["A1"] == (20.0, 60.0)
    lay = default_serial_dilution_layout()
    lay["labware"]["res"]["slot"] = "3"
    lay["labware"]["tiprack"]["slot"] = "4"
    lay["labware"]["tall"] = {"slot": "2", "definition": defn}
    steps = load_serial_dilution()
    for s in steps:
        if s["op"] in ("aspirate", "dispense"):
            s["travel_z"] = 100.0
    assert any(v["rule"] == "no_collision" for v in check_deck(steps, lay))


def test_monte_carlo_is_skipped_behind_deck_gate() -> None:
    case = next(c for c in build_planted_suite() if c["label"])
    out = gated_batched_monte_carlo(case["steps"], case["layout"], n_worlds=8, backend="numpy")
    assert out["monte_carlo_skipped"] is True
    assert out["skip_reason"] == "deck_gate_denied"
    clean = gated_batched_monte_carlo(
        load_serial_dilution(), default_serial_dilution_layout(), n_worlds=8, backend="numpy"
    )
    assert clean["monte_carlo_skipped"] is False
    assert clean["deterministic_approved"] is True
