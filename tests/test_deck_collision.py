"""Issue #44: AABB deck occupancy, travel-height collision and reachability gate."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal import rehearse, verify  # noqa: E402
from lab_rehearsal.deck_collision import (  # noqa: E402
    DECK_RULES_VERSION,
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


# ---------------------------------------------------------------------------
# Issue #48: the deck gate runs on the wire node and the CLI approval path
# ---------------------------------------------------------------------------


def _wire_module():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import autolab_wire

    return autolab_wire


def test_issue_48_layout_from_compiled_wire_deck_mapping() -> None:
    """The gate layout must mirror the labware the compiled protocol actually loads."""
    from lab_rehearsal.adapters import wire_deck_mapping
    from lab_rehearsal.deck_collision import layout_from_deck_mapping

    layout = layout_from_deck_mapping(wire_deck_mapping("p300_single_gen2"), channels=1)
    assert layout["tip_labware"] == "tiprack"
    assert layout["labware"]["tiprack"] == {
        "load_name": "opentrons_96_tiprack_300ul",
        "slot": "1",
    }
    assert layout["labware"]["res"]["load_name"] == "nest_12_reservoir_15ml"
    assert layout["labware"]["plate"]["load_name"] == "corning_96_wellplate_360ul_flat"

    # Tip rack load name follows the pipette model, as it does in the compiled protocol.
    for model, tiprack in (
        ("p20_single_gen2", "opentrons_96_tiprack_20ul"),
        ("p1000_single_gen2", "opentrons_96_tiprack_1000ul"),
    ):
        lay = layout_from_deck_mapping(wire_deck_mapping(model), channels=1)
        assert lay["labware"]["tiprack"]["load_name"] == tiprack

    # The stepbot dialect (`labware` + numeric `slot`) and module keys are both accepted.
    stepbot_like = layout_from_deck_mapping(
        {
            "plate": {"labware": "corning_96_wellplate_360ul_flat", "slot": 1},
            "res": {"labware": "nest_12_reservoir_15ml", "slot": 2, "module": "temperatureModuleV2"},
            "tips": {"labware": "opentrons_96_tiprack_300ul", "slot": 3},
        }
    )
    assert stepbot_like["labware"]["plate"]["slot"] == "1"
    assert stepbot_like["labware"]["res"]["module"] == "temperatureModuleV2"


def test_issue_48_wire_packet_runs_the_deck_gate_and_reports_its_verdict(tmp_path: Path) -> None:
    """A default wire packet stays approved but now carries the gate verdict."""
    autolab_wire = _wire_module()
    res = autolab_wire.process_packet(
        {
            "parsed_spans": {"volume_ul": 250.0},
            "memory_path": str(tmp_path / "mem.jsonl"),
        }
    )
    assert res["halted"] is False
    assert res["rehearsal"]["deck_approved"] is True
    assert res["rehearsal"]["deck_rules_version"] == DECK_RULES_VERSION
    # The compiled deck is exactly the layout the gate was handed.
    assert res["rehearsal"]["protocol_yaml_dict"]["deck"] == {
        "1": {"load_name": "opentrons_96_tiprack_300ul"},
        "2": {"load_name": "nest_12_reservoir_15ml"},
        "3": {"load_name": "corning_96_wellplate_360ul_flat"},
    }


def test_issue_48_wire_packet_halts_on_planted_heater_shaker_conflict(tmp_path: Path) -> None:
    """A Heater-Shaker adjacency conflict must halt the wire node, not reach hardware."""
    autolab_wire = _wire_module()
    res = autolab_wire.process_packet(
        {
            "parsed_spans": {"volume_ul": 250.0},
            "memory_path": str(tmp_path / "mem.jsonl"),
            "deck_layout": {
                "robot": "OT-2",
                "channels": 1,
                "deck": {
                    "1": {"load_name": "opentrons_96_tiprack_300ul"},
                    "2": {
                        "load_name": "nest_12_reservoir_15ml",
                        "module": "heaterShakerModuleV1",
                    },
                    "3": {
                        "load_name": "corning_96_wellplate_360ul_flat",
                        "module": "temperatureModuleV2",
                    },
                },
            },
        }
    )
    assert res["halted"] is True
    assert res["halt_reason"] == "L4_REHEARSAL_BLOCK"
    assert res["rehearsal"]["deck_approved"] is False
    assert res["rehearsal"]["protocol_yaml_dict"] is None
    assert "deck_conflict" in {v["rule"] for v in res["rehearsal"]["violations"]}


def test_issue_48_wire_packet_halts_on_low_travel_z(tmp_path: Path) -> None:
    """A planted low `travel_z` must halt with `no_collision` and never compile."""
    autolab_wire = _wire_module()
    steps = [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 100.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 100.0, "travel_z": 20.0},
        {"op": "drop_tip"},
    ]
    res = autolab_wire.process_packet(
        {
            "rehearsal_steps": copy.deepcopy(steps),
            "memory_path": str(tmp_path / "mem.jsonl"),
        }
    )
    assert res["halted"] is True
    assert res["halt_reason"] == "L4_REHEARSAL_BLOCK"
    assert res["rehearsal"]["deck_approved"] is False
    assert "no_collision" in {v["rule"] for v in res["rehearsal"]["violations"]}

    # Raising the travel height over the 31.4 mm reservoir clears the gate, and `travel_z`
    # never reaches the unchanged core step schema.
    high = copy.deepcopy(steps)
    high[2]["travel_z"] = 60.0
    ok = autolab_wire.process_packet(
        {
            "rehearsal_steps": high,
            "memory_path": str(tmp_path / "mem2.jsonl"),
        }
    )
    assert ok["rehearsal"]["deck_approved"] is True
    assert "schema_valid" not in {v["rule"] for v in ok["rehearsal"]["violations"]}


def test_issue_48_wire_rejects_unusable_deck_layout(tmp_path: Path) -> None:
    """An unresolvable layout denies the packet rather than leaving it silently ungated."""
    autolab_wire = _wire_module()
    for bad in ("nonsense", {"deck": {"1": {"load_name": "no_such_labware_v1"}}}):
        res = autolab_wire.process_packet(
            {
                "parsed_spans": {"volume_ul": 250.0},
                "memory_path": str(tmp_path / f"mem_{abs(hash(str(bad)))}.jsonl"),
                "deck_layout": bad,
            }
        )
        assert res["halted"] is True, bad
        assert res["rehearsal"]["deck_approved"] is False, bad
        assert "deck_conflict" in {v["rule"] for v in res["rehearsal"]["violations"]}, bad


def test_issue_48_process_packet_matches_check_deck_on_the_whole_suite(tmp_path: Path) -> None:
    """Every planted and mutation case gets the same deck verdict through the wire node."""
    autolab_wire = _wire_module()
    cases = [*build_planted_suite(), *build_mutation_suite()]
    assert len(cases) == 94

    mem = tmp_path / "suite.jsonl"
    disagreements: list[str] = []
    for case in cases:
        expected_denied = bool(check_deck(case["steps"], case["layout"]))
        res = autolab_wire.process_packet(
            {
                "rehearsal_steps": copy.deepcopy(case["steps"]),
                "memory_path": str(mem),
                "deck_layout": case["layout"],
            }
        )
        if bool(res["rehearsal"]["deck_approved"]) != (not expected_denied):
            disagreements.append(case["id"])
    assert disagreements == []


def test_issue_48_cli_deck_layout_gates_monte_carlo(tmp_path: Path, capsys) -> None:
    """`--deck-layout` denies infeasible plans and withholds the Monte Carlo risk number."""
    from lab_rehearsal import cli

    steps = [
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 100.0},
        {"op": "dispense", "loc": "plate:A1", "vol": 100.0, "travel_z": 20.0},
        {"op": "drop_tip"},
    ]
    proto = tmp_path / "proto.json"
    proto.write_text(json.dumps(steps))
    layout = tmp_path / "layout.json"
    layout.write_text(
        json.dumps(
            {
                "robot": "OT-2",
                "channels": 1,
                "deck": {
                    "1": {"load_name": "opentrons_96_tiprack_300ul"},
                    "2": {"load_name": "nest_12_reservoir_15ml"},
                    "3": {"load_name": "corning_96_wellplate_360ul_flat"},
                },
            }
        )
    )

    for backend in ("scalar", "batched"):
        rc = cli.main(
            [
                str(proto),
                "--deck-layout",
                str(layout),
                "--monte-carlo",
                "32",
                "--mc-backend",
                backend,
                "--json",
                "--memory",
                str(tmp_path / f"mem_{backend}.jsonl"),
            ]
        )
        out = capsys.readouterr().out
        payload = json.loads(out[out.index("[") :])
        assert rc == 1, backend
        assert payload[0]["deck_gate"]["approved"] is False, backend
        assert payload[0]["deck_gate"]["violations"][0]["rule"] == "no_collision", backend
        # No risk number is produced for a deck-infeasible plan on either backend.
        assert payload[0]["monte_carlo"]["monte_carlo_skipped"] is True, backend
        assert payload[0]["monte_carlo"]["skip_reason"] == "deck_gate_denied", backend

    # A feasible travel height clears the gate and the Monte Carlo runs normally.
    steps[2]["travel_z"] = 60.0
    proto.write_text(json.dumps(steps))
    rc_ok = cli.main(
        [
            str(proto),
            "--deck-layout",
            str(layout),
            "--monte-carlo",
            "32",
            "--json",
            "--memory",
            str(tmp_path / "mem_ok.jsonl"),
        ]
    )
    out_ok = capsys.readouterr().out
    payload_ok = json.loads(out_ok[out_ok.index("[") :])
    assert rc_ok == 0
    assert payload_ok[0]["deck_gate"]["approved"] is True
    assert payload_ok[0]["monte_carlo"].get("monte_carlo_skipped") is not True
