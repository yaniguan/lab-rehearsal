"""Unit tests for convergent/divergent multi-vessel reaction DAGs, LLM experimental prose
compiler, CEGAR safety repair, and formal cut-invariant digital-twin verification."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal.protocol_dag import (
    SCHEMA_VERSION,
    CallableReactionLLMClient,
    FormalReactionDAGVerifier,
    IncompatibleQuenchInversionError,
    LLMReactionDAGCompiler,
    ReactionDAGEdge,
    ReactionProtocolDAG,
    ReactionStepNode,
    UnspecifiedReagentVolumeError,
    VesselSpec,
    build_reference_grignard_convergent_divergent_dag,
    main,
)


def test_convergent_divergent_grignard_dag_confluence_and_cuts() -> None:
    dag = build_reference_grignard_convergent_divergent_dag()
    assert dag.schema_version == SCHEMA_VERSION

    # Verify parallel roots (flask_A charge || flask_B dissolve) and parallel workup tails
    layers = dag.depth_layers()
    assert set(layers[0]) == {"prep_a_charge", "prep_b_dissolve"}
    ranks = dag.topological_ranks()
    assert ranks["aq_back_extract"] == ranks["org_dry_mgso4"]

    verifier = FormalReactionDAGVerifier()
    rep = verifier.verify(dag)
    assert rep.verified
    assert rep.rank_certificate_valid
    assert rep.confluence_verified
    assert rep.cuts_checked >= 15
    assert rep.headspace_violations == ()
    assert rep.chemical_safety_violations == ()
    assert rep.dbm_feasible

    # Final states: flask_A emptied into flask_B, flask_B emptied into aqueous_phase_C + organic_phase_D,
    # organic_phase_D concentrated to solute, active_organometallic neutralized by quench
    assert rep.final_vessel_states["flask_A"]["volume_ml"] == pytest.approx(0.0)
    assert rep.final_vessel_states["flask_B"]["volume_ml"] == pytest.approx(0.0)
    assert rep.final_vessel_states["flask_B"]["active_organometallic"] is False
    assert rep.final_vessel_states["aqueous_phase_C"]["volume_ml"] > 20.0
    assert "solute:ketone_1" in rep.final_vessel_states["organic_phase_D"]["species_ml"]

    rt = ReactionProtocolDAG.from_dict(dag.to_dict())
    assert rt.dag_sha256 == dag.dag_sha256
    assert "flowchart TD" in dag.to_mermaid()


def test_llm_reaction_compiler_experimental_paragraph_and_shorthand() -> None:
    prose = (
        "To an ice-cooled solution of ketone 1 (5.0 mL THF) in Flask B was added dropwise "
        "a freshly prepared solution of RMgBr (prepared separately in Flask A from Mg turnings "
        "and 10.0 mL Et2O at RT for 30 min). After stirring 15 min, quench immediately (<= 60 s) "
        "with sat. NH4Cl (10 mL). Separate phases into aqueous phase C and organic phase D; "
        "extract aqueous phase C with EtOAc (10.0 mL) while drying organic phase D over MgSO4 "
        "and concentrating on rotavap."
    )
    compiler = LLMReactionDAGCompiler()
    res = compiler.compile(prose)
    assert res.verified
    assert res.dag is not None
    assert res.report is not None and res.report.verified

    dag = res.dag
    # Check Flask A (RT = 25C, 10 mL et2o) and Flask B (ice-cooled = 0C, 5 mL thf) are parallel branches
    layers = dag.depth_layers()
    assert len(layers[0]) == 2
    nmap = dag.node_map()

    cannula_node = next(n for n in dag.nodes if n.op == "cannula_transfer")
    assert cannula_node.from_vessel == "flask_A"
    assert cannula_node.to_vessel == "flask_B"
    assert cannula_node.dropwise is True
    assert cannula_node.target_temp_c == pytest.approx(0.0)
    join_preds = {e.src for e in dag.edges if e.dst == cannula_node.node_id}
    assert len(join_preds) == 2

    prep_a_stir = next(n for n in dag.nodes if n.vessel == "flask_A" and n.op == "stir")
    assert prep_a_stir.target_temp_c == pytest.approx(25.0)
    assert prep_a_stir.duration_s == pytest.approx(1800.0)

    quench_node = next(n for n in dag.nodes if n.op == "quench")
    quench_edge = next(e for e in dag.edges if e.dst == quench_node.node_id)
    assert quench_edge.max_lag_s == pytest.approx(60.0)

    split_node = next(n for n in dag.nodes if n.op == "phase_split")
    assert split_node.aqueous_to_vessel == "aqueous_phase_C"
    assert split_node.organic_to_vessel == "organic_phase_D"
    assert nmap["rxn_09_extract_aqueous_phase_C"].solvent == "etoac"


@pytest.mark.parametrize(
    ("bad_prose", "exc_cls"),
    [
        (
            (
                "To an ice-cooled solution of ketone 1 in Flask B was added dropwise RMgBr "
                "(prepared separately in Flask A from 10.0 mL Et2O at RT for 30 min)."
            ),
            UnspecifiedReagentVolumeError,
        ),
        (
            (
                "To an ice-cooled solution of ketone 1 (5.0 mL THF) in Flask B was added dropwise RMgBr "
                "(prepared in Flask A from 10.0 mL Et2O at RT for 30 min). After stirring 10 min, "
                "quench with a splash of sat. NH4Cl."
            ),
            UnspecifiedReagentVolumeError,
        ),
        (
            "Add 10.0 mL water directly to the concentrated RMgBr solution in Flask A at RT.",
            IncompatibleQuenchInversionError,
        ),
        (
            "Pour 15.0 mL H2O into n-BuLi in Flask A.",
            IncompatibleQuenchInversionError,
        ),
    ],
)
def test_compiler_rejects_unspecified_volumes_and_quench_inversions(
    bad_prose: str,
    exc_cls: type[Exception],
) -> None:
    compiler = LLMReactionDAGCompiler()
    res = compiler.compile(bad_prose)
    assert not res.verified
    assert res.halted_reason is not None
    with pytest.raises(exc_cls):
        compiler.compile(bad_prose, strict=True)


def test_formal_verifier_catches_boiling_point_headspace_antoine_confluence_and_dbm() -> None:
    verifier = FormalReactionDAGVerifier()

    # 1. Solvent boiling-point ceiling: heating Et2O (bp 34.6 C) to 45 C in open/unpressurized flask
    bp_dag = ReactionProtocolDAG.from_steps(
        "et2o_overheat",
        nodes=(
            ReactionStepNode("n1", "charge", "flask_A", reagent="substrate", solvent="et2o", volume_ml=15.0),
            ReactionStepNode("n2", "heat", "flask_A", duration_s=300.0, target_temp_c=45.0),
        ),
        vessels={"flask_A": VesselSpec("flask_A", capacity_ml=50.0, pressurized=False)},
    )
    rep_bp = verifier.verify(bp_dag)
    assert not rep_bp.verified
    assert any(v["rule_id"] == "SOLVENT_BOILING_POINT_CEILING" for v in rep_bp.chemical_safety_violations)

    # Same heating in a pressurized sealed vessel passes boiling-point ceiling
    bp_sealed_dag = ReactionProtocolDAG.from_steps(
        "et2o_pressurized_ok",
        nodes=bp_dag.nodes,
        vessels={"flask_A": VesselSpec("flask_A", capacity_ml=50.0, pressurized=True)},
    )
    assert verifier.verify(bp_sealed_dag).verified

    # 2. 80% vessel headspace violation across parallel cuts (45 mL in 50 mL flask > 40 mL 80% limit)
    headspace_dag = ReactionProtocolDAG.from_steps(
        "headspace_overflow_cut",
        nodes=(
            ReactionStepNode("a1", "charge", "flask_A", reagent="ketone", solvent="thf", volume_ml=25.0),
            ReactionStepNode("b1", "charge", "flask_B", reagent="reagent_2", solvent="thf", volume_ml=20.0),
            ReactionStepNode(
                "join",
                "cannula_transfer",
                "flask_B",
                from_vessel="flask_A",
                to_vessel="flask_B",
                volume_ml=25.0,
            ),
        ),
        vessels={
            "flask_A": VesselSpec("flask_A", capacity_ml=50.0),
            "flask_B": VesselSpec("flask_B", capacity_ml=50.0),  # 80% limit = 40.0 mL < 45.0 mL!
        },
    )
    rep_hs = verifier.verify(headspace_dag)
    assert not rep_hs.verified
    assert len(rep_hs.headspace_violations) >= 1
    assert rep_hs.headspace_violations[0]["vessel"] == "flask_B"
    assert rep_hs.headspace_violations[0]["volume_ml"] == pytest.approx(45.0)

    # 3. Antoine evaporation bound exceeded (open 3.0 mL Et2O held near bp 34 C for 4 hours)
    evap_dag = ReactionProtocolDAG.from_steps(
        "antoine_boiloff",
        nodes=(
            ReactionStepNode("c1", "charge", "flask_A", reagent="substrate", solvent="et2o", volume_ml=3.0),
            ReactionStepNode("c2", "stir", "flask_A", duration_s=14400.0, target_temp_c=34.0),
        ),
        vessels={"flask_A": VesselSpec("flask_A", capacity_ml=25.0)},
    )
    rep_evap = verifier.verify(evap_dag)
    assert not rep_evap.verified
    assert any(
        v["rule_id"] == "ANTOINE_EVAPORATION_BOUND_EXCEEDED"
        for v in rep_evap.chemical_safety_violations
    )

    # 4. Missing Bernstein hazard edge -> non-confluent final temperature across topological orders
    non_confluent_dag = ReactionProtocolDAG(
        dag_id="missing_waw_edge",
        nodes=(
            ReactionStepNode("init", "charge", "flask_A", reagent="s", solvent="thf", volume_ml=10.0),
            ReactionStepNode("cool_step", "cool", "flask_A", duration_s=60.0, target_temp_c=-78.0),
            ReactionStepNode("warm_step", "heat", "flask_A", duration_s=60.0, target_temp_c=25.0),
        ),
        edges=(
            ReactionDAGEdge("init", "cool_step", hazard="RAW", resource="vessel:flask_A"),
            ReactionDAGEdge("init", "warm_step", hazard="RAW", resource="vessel:flask_A"),
        ),
        vessels={"flask_A": VesselSpec("flask_A", capacity_ml=50.0)},
    )
    rep_nc = verifier.verify(non_confluent_dag)
    assert not rep_nc.verified
    assert not rep_nc.confluence_verified
    assert len(rep_nc.bernstein_races) >= 1
    assert len(rep_nc.confluence_mismatches) >= 1

    # 5. Water-into-organometallic quench inversion in DAG step
    inv_dag = ReactionProtocolDAG.from_steps(
        "water_into_grignard",
        nodes=(
            ReactionStepNode("g1", "charge", "flask_A", reagent="RMgBr", solvent="et2o", volume_ml=15.0),
            ReactionStepNode("g2", "add", "flask_A", reagent="water", solvent="water", volume_ml=10.0),
        ),
        vessels={"flask_A": VesselSpec("flask_A", capacity_ml=50.0)},
    )
    rep_inv = verifier.verify(inv_dag)
    assert not rep_inv.verified
    assert any(
        v["rule_id"] == "NO_WATER_INTO_ORGANOMETALLIC_INVERSION"
        for v in rep_inv.chemical_safety_violations
    )

    # 6. Quench max_lag_s DBM infeasibility certificate
    bad_quench_dbm = ReactionProtocolDAG(
        dag_id="quench_too_late",
        nodes=(
            ReactionStepNode("s1", "charge", "flask_B", reagent="ketone", solvent="thf", volume_ml=10.0),
            ReactionStepNode("s2", "stir", "flask_B", duration_s=300.0),
            ReactionStepNode("s3", "quench", "flask_B", reagent="sat_nh4cl", solvent="sat_nh4cl", volume_ml=10.0),
        ),
        edges=(
            ReactionDAGEdge("s1", "s2", hazard="RAW", resource="vessel:flask_B"),
            ReactionDAGEdge("s2", "s3", hazard="RAW", resource="vessel:flask_B"),
            ReactionDAGEdge("s1", "s3", hazard="TEMPORAL", max_lag_s=60.0),
        ),
        vessels={"flask_B": VesselSpec("flask_B", capacity_ml=50.0)},
    )
    rep_dbm = verifier.verify(bad_quench_dbm)
    assert not rep_dbm.verified
    assert not rep_dbm.dbm_feasible
    assert rep_dbm.deadline_cycle_certificate is not None
    assert rep_dbm.deadline_cycle_certificate["total_weight_s"] == pytest.approx(-240.0)


def test_cegar_safety_repair_loop_and_cli(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    feedbacks: list[str | None] = []

    def flawed_llm(
        prose: str,
        feedback: str | None,
        prev_payload: Any,
    ) -> dict[str, Any]:
        _ = prose
        feedbacks.append(feedback)
        if feedback is None:
            # Draft 0 has:
            # 1) inverted edge n2 -> n1 cycle
            # 2) undersized unlocked 25 mL flask_B (80% = 20 mL < 25 mL total after quench)
            # 3) missing max_lag_s on quench edge when requires_quench_deadline=True
            return {
                "dag_id": "flawed_draft",
                "vessels": {
                    "flask_B": {"vessel_id": "flask_B", "capacity_ml": 25.0},
                },
                "nodes": [
                    {
                        "node_id": "n1",
                        "op": "dissolve",
                        "vessel": "flask_B",
                        "reagent": "ketone_1",
                        "solvent": "thf",
                        "volume_ml": 15.0,
                        "duration_s": 60.0,
                    },
                    {
                        "node_id": "n2",
                        "op": "stir",
                        "vessel": "flask_B",
                        "duration_s": 300.0,
                    },
                    {
                        "node_id": "n3",
                        "op": "quench",
                        "vessel": "flask_B",
                        "reagent": "sat_nh4cl",
                        "solvent": "sat_nh4cl",
                        "volume_ml": 10.0,
                        "duration_s": 60.0,
                        "metadata": {"requires_quench_deadline": True},
                    },
                ],
                "edges": [
                    {"src": "n1", "dst": "n2", "hazard": "RAW"},
                    {"src": "n2", "dst": "n1", "hazard": "EXPLICIT"},
                ],
            }
        assert prev_payload is not None
        return dict(prev_payload)

    compiler = LLMReactionDAGCompiler(backend=CallableReactionLLMClient(flawed_llm))
    res = compiler.compile("Dissolve ketone in 15 mL THF, stir 5 min, quench <=60s with 10 mL sat. NH4Cl.")
    assert res.verified
    assert res.cegar_iterations >= 2
    assert feedbacks[1] is not None
    assert "[CYCLE]" in feedbacks[1]
    assert res.dag is not None
    assert res.dag.vessels["flask_B"].capacity_ml >= 50.0

    # CLI smoke checks
    assert main(["demo"]) == 0
    demo_out = json.loads(capsys.readouterr().out)
    assert demo_out["reference_grignard_dag"]["verified"] is True
    assert demo_out["experimental_prose_demo"]["verified"] is True

    dag_json_path = tmp_path / "rxn_dag.json"
    dag_json_path.write_text(json.dumps(res.dag.to_dict(), indent=2), encoding="utf-8")
    assert main(["verify", str(dag_json_path)]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["verified"] is True
