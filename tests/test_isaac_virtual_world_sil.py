"""Tests for the OpenUSD Microduck & Workcell SIL Rehearsal Engine and Replicator Exporter."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal.isaac_virtual_world_sil import (
    ALL_POLICY_MODES,
    ISAAC_SIL_SCHEMA_VERSION,
    REQUIRED_MICRODUCK_SENSORS,
    SEMANTIC_CLASS_CATALOG,
    DomainRandomizationSpec,
    JointSpec,
    LinkSpec,
    SensorMountSpec,
    apply_sil_policy_mode,
    build_default_unrepaired_workcell_candidate,
    build_default_workcell_articulations,
    build_isaacsim_import_config_dict,
    build_microduck_courier_urdf,
    compile_simready_world_to_usda,
    compile_workcell_articulations_to_usda,
    export_replicator_sil_dataset,
    inspect_usda_stage_structure,
    main,
    parse_urdf_articulation,
    run_sil_episode,
    run_sil_rehearsal_campaign,
    sample_simready_workcell_world,
    validate_workcell_articulations,
)

# ---------------------------------------------------------------------------
# Step 1: Microduck URDF, Workcell Articulations, OpenUSD, and Preflight Gate
# ---------------------------------------------------------------------------


def test_step1_microduck_urdf_and_workcell_articulations_preflight() -> None:
    urdf_xml = build_microduck_courier_urdf()
    assert '<robot name="microduck_courier">' in urdf_xml
    microduck = parse_urdf_articulation(urdf_xml)

    actuated_microduck = [j for j in microduck.joints if j.joint_type != "fixed"]
    assert len(actuated_microduck) == 14
    assert REQUIRED_MICRODUCK_SENSORS.issubset({s.name for s in microduck.sensors})

    arts = build_default_workcell_articulations()
    assert [a.name for a in arts] == [
        "microduck_courier",
        "liquid_handler_station",
        "thermal_cycler_station",
        "centrifuge_station",
    ]

    report = validate_workcell_articulations(arts)
    assert report.passed is True
    assert report.issues == ()
    assert report.total_dof == 20
    assert report.total_links == 25
    assert report.total_sensors == 10
    assert report.microduck_total_mass_kg > 3.5
    assert report.microduck_zmp_static_margin_m >= 0.015
    assert all(s.clamped_cleanly and s.home_within_limits for s in report.snap_summaries)

    cfg = build_isaacsim_import_config_dict()
    assert cfg["up_vector"] == [0.0, 0.0, 1.0]
    assert cfg["self_collision"] is True


def test_step1_preflight_fails_closed_on_invalid_joints_inertia_and_sensors() -> None:
    microduck = parse_urdf_articulation(build_microduck_courier_urdf())

    # 1. Inverted joint limits & home outside limits
    bad_joint = replace(microduck.joints[1], lower_limit=0.5, upper_limit=-0.5, home_position=1.2)
    bad_art_joints = replace(microduck, joints=(microduck.joints[0], bad_joint, *microduck.joints[2:]))
    rep_joints = validate_workcell_articulations((bad_art_joints,))
    assert rep_joints.passed is False
    codes_j = {iss.code for iss in rep_joints.issues}
    assert "degenerate_joint_limits" in codes_j
    with pytest.raises(ValueError, match="Articulation preflight failed"):
        compile_workcell_articulations_to_usda((bad_art_joints,))

    # 2. Non-positive link mass & triangle-inequality inertia violation
    bad_link = LinkSpec(
        name=microduck.links[0].name,
        mass_kg=-0.5,
        com_xyz_m=(0.0, 0.0, 0.0),
        inertia_diag_kg_m2=(0.001, 0.001, 0.050),
        collider=microduck.links[0].collider,
    )
    bad_art_link = replace(microduck, links=(bad_link, *microduck.links[1:]))
    rep_link = validate_workcell_articulations((bad_art_link,))
    assert rep_link.passed is False
    codes_l = {iss.code for iss in rep_link.issues}
    assert "invalid_link_mass" in codes_l
    assert "inertia_triangle_violation" in codes_l

    # 3. Missing required sensor, invalid parent link, non-unit quaternion, occluded optics
    corrupted_sensor = SensorMountSpec(
        name="head_rgbd_camera",
        sensor_type="rgbd_camera",
        parent_link="head_tilt_link",
        local_xyz_m=(0.0, 0.0, 0.0),  # inside head_tilt_link box collider -> self-occluded
        local_quat_wxyz=(2.0, 0.0, 0.0, 0.0),  # non-unit quaternion
        rate_hz=-10.0,
    )
    bad_art_sens = replace(microduck, sensors=(corrupted_sensor,))
    rep_sens = validate_workcell_articulations((bad_art_sens,))
    assert rep_sens.passed is False
    codes_s = {iss.code for iss in rep_sens.issues}
    assert "missing_required_sensor" in codes_s
    assert "sensor_non_unit_quaternion" in codes_s
    assert "sensor_invalid_rate" in codes_s
    assert "sensor_occluded_by_parent_collider" in codes_s

    # 4. ZMP support-polygon failure when CoM shifts outside foot support polygon
    tiny_poly_duck = replace(
        microduck,
        support_polygon_xy_m=((0.20, 0.20), (0.25, 0.20), (0.25, 0.25), (0.20, 0.25)),
    )
    rep_zmp = validate_workcell_articulations((tiny_poly_duck,))
    assert rep_zmp.passed is False
    assert any(iss.code == "zmp_support_polygon_violation" for iss in rep_zmp.issues)

    # 5. Kinematic cycle / duplicate child link failure
    dup_joint = JointSpec(
        name="cycle_joint",
        joint_type="revolute",
        parent_link="left_foot_link",
        child_link="base_link",
        origin_xyz_m=(0.0, 0.0, 0.0),
        lower_limit=-0.5,
        upper_limit=0.5,
    )
    rep_cycle = validate_workcell_articulations((replace(microduck, joints=(*microduck.joints, dup_joint)),))
    assert rep_cycle.passed is False
    assert any(iss.code == "kinematic_cycle_or_multi_parent" for iss in rep_cycle.issues)


def test_step1_openusd_articulation_compilation_structure() -> None:
    arts = build_default_workcell_articulations()
    usda = compile_workcell_articulations_to_usda(arts)
    info = inspect_usda_stage_structure(usda)

    assert info["valid_header"] is True
    assert info["balanced_braces"] is True
    assert info["balanced_parens"] is True
    assert info["articulation_root_count"] == 4
    assert "PhysicsScene" in info["prim_types"]
    assert "PhysicsRevoluteJoint" in info["prim_types"]
    assert "PhysicsPrismaticJoint" in info["prim_types"]
    assert "Camera" in info["prim_types"]
    assert 'PhysicsDriveAPI:angular' in usda
    assert 'PhysicsDriveAPI:linear' in usda


# ---------------------------------------------------------------------------
# Step 2: SimReady Workcell Scene, SemanticsAPI, and Domain Randomization
# ---------------------------------------------------------------------------


def test_step2_simready_world_domain_randomization_and_usda_semantics() -> None:
    dr = DomainRandomizationSpec(base_seed=20261216)
    w0_a = sample_simready_workcell_world(0, dr, vial_sealed=False)
    w0_b = sample_simready_workcell_world(0, dr, vial_sealed=False)
    w1 = sample_simready_workcell_world(1, dr, vial_sealed=True)

    # Deterministic per-index seeding + genuine cross-world variation
    assert w0_a == w0_b
    assert w0_a.world_seed != w1.world_seed
    assert (w0_a.ambient_temp_c, w0_a.lighting_lux, w0_a.vial_fill_fraction) != (
        w1.ambient_temp_c,
        w1.lighting_lux,
        w1.vial_fill_fraction,
    )

    expected_classes = {name for _, name, _ in SEMANTIC_CLASS_CATALOG}
    present_classes = {a.semantic_class for a in w0_a.assets}
    assert present_classes == expected_classes

    wet_patches = [a for a in w0_a.assets if a.semantic_class == "wet_floor_patch"]
    floors = [a for a in w0_a.assets if a.semantic_class == "lab_floor"]
    assert wet_patches and floors
    assert all(0.05 <= wp.dynamic_friction <= 0.20 for wp in wet_patches)
    assert all(fl.dynamic_friction >= 0.70 for fl in floors)

    usda = compile_simready_world_to_usda(w1)
    info = inspect_usda_stage_structure(usda)
    assert info["valid_header"] is True
    assert info["balanced_braces"] is True
    assert info["balanced_parens"] is True
    assert info["articulation_root_count"] == 4
    assert set(info["semantic_classes"]) == expected_classes
    assert '"PhysicsMaterialAPI"' in usda
    assert '"UsdPreviewSurface"' in usda
    assert '"SemanticsAPI:class"' in usda


# ---------------------------------------------------------------------------
# Step 3: Full Protocol + Microduck SIL Rehearsal & Replicator Export
# ---------------------------------------------------------------------------


def test_step3_sil_factorial_campaign_catches_faults_and_verifies_100pct_repair() -> None:
    dr = DomainRandomizationSpec(base_seed=20261216)
    cand = build_default_unrepaired_workcell_candidate(quench_deadline_s=dr.quench_deadline_s)

    # Verify policy patch mechanics
    repaired_cand = apply_sil_policy_mode(cand, "auto_seal_plus_route_replan")
    assert repaired_cand.vial_sealed is True
    assert repaired_cand.route_strategy == "route_replan"
    assert any(st.get("op") == "seal" and st.get("loc") == "plate:A1" for st in repaired_cand.deck_steps)

    campaigns = run_sil_rehearsal_campaign(
        cand,
        num_worlds=24,
        dr_spec=dr,
        policy_modes=ALL_POLICY_MODES,
    )

    unrep = campaigns["unrepaired"]
    seal_only = campaigns["auto_seal_only"]
    replan_only = campaigns["route_replan_only"]
    both = campaigns["auto_seal_plus_route_replan"]

    # 1. Unrepaired catches all three embodied hazards + core thermal-seal violation
    assert unrep.pass_rate == 0.0
    assert unrep.fault_counts["core_protocol_violation"] == 24
    assert unrep.fault_counts["unsealed_vial_slosh_spill"] == 24
    assert unrep.fault_counts["thermal_quench_deadline_miss"] == 24
    assert unrep.fault_counts["low_friction_slip_hazard"] >= 15
    assert unrep.total_spilled_vol_ul > 0.0

    # 2. auto_seal_only eliminates core seal & slosh spills, but still hits route/slip faults
    assert seal_only.fault_counts["core_protocol_violation"] == 0
    assert seal_only.fault_counts["unsealed_vial_slosh_spill"] == 0
    assert seal_only.total_spilled_vol_ul == 0.0
    assert seal_only.fault_counts["thermal_quench_deadline_miss"] == 24
    assert seal_only.fault_counts["low_friction_slip_hazard"] >= 15

    # 3. route_replan_only eliminates deadline misses, obstacle collisions & wet-floor slips,
    #    but still spills unsealed vials during walking
    assert replan_only.fault_counts["thermal_quench_deadline_miss"] == 0
    assert replan_only.fault_counts["low_friction_slip_hazard"] == 0
    assert replan_only.fault_counts["mobile_obstacle_collision"] == 0
    assert replan_only.max_slip_m == 0.0
    assert replan_only.fault_counts["unsealed_vial_slosh_spill"] == 24

    # 4. auto_seal + route_replan achieves 100.0% (24/24) SIL pass rate!
    assert both.num_passed == 24
    assert both.pass_rate == 1.0
    assert sum(both.fault_counts.values()) == 0
    assert both.total_spilled_vol_ul == 0.0
    assert both.max_slip_m == 0.0
    assert both.max_quench_transfer_time_s <= dr.quench_deadline_s
    assert 0.0 < both.failure_rate_wilson_95_upper < 0.15
    assert 0.0 < both.failure_rate_clopper_pearson_95_upper < 0.15

    # Mass conservation & positive clearance check across episodes
    max_4vial_capacity_ul = 120_000.0
    for mode_summary in campaigns.values():
        for ep in mode_summary.episodes:
            assert 0.0 <= ep.total_spilled_vol_ul <= max_4vial_capacity_ul
    for ep in both.episodes:
        assert ep.sil_passed is True
        assert ep.core_verify_passed is True
        assert ep.min_obstacle_clearance_m > 0.0
        assert ep.evaporated_vol_ul == 0.0


def test_step3_replicator_synthetic_dataset_export_and_cli(tmp_path: Path) -> None:
    dr = DomainRandomizationSpec(base_seed=20261216)
    campaigns = run_sil_rehearsal_campaign(
        num_worlds=8,
        dr_spec=dr,
        policy_modes=("unrepaired", "auto_seal_plus_route_replan"),
    )
    out_dir = tmp_path / "replicator_sil"
    manifest = export_replicator_sil_dataset(campaigns, out_dir, dr_spec=dr)

    assert manifest["schema_version"] == ISAAC_SIL_SCHEMA_VERSION
    assert manifest["total_episodes"] == 16
    assert manifest["total_counterfactual_records"] == 16
    assert manifest["campaign_pass_rates"]["unrepaired"] == 0.0
    assert manifest["campaign_pass_rates"]["auto_seal_plus_route_replan"] == 1.0

    # Validate MS-COCO 2D tight bounding boxes
    coco = json.loads((out_dir / "bbox_2d_tight_coco.json").read_text(encoding="utf-8"))
    assert len(coco["categories"]) == len(SEMANTIC_CLASS_CATALOG)
    assert len(coco["images"]) == manifest["total_coco_images"] > 0
    assert len(coco["annotations"]) == manifest["total_coco_annotations"] > 0
    valid_cat_ids = {c["id"] for c in coco["categories"]}
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        assert 0.0 <= x <= 128.0 and 0.0 <= y <= 128.0
        assert w >= 2.0 and h >= 2.0
        assert x + w <= 128.01 and y + h <= 128.01
        assert ann["area"] > 0.0
        assert ann["category_id"] in valid_cat_ids

    # Validate semantic class pixel histograms sum exactly to 128 * 128 = 16384 per frame
    hist_records = [
        json.loads(line)
        for line in (out_dir / "semantic_class_histograms.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(hist_records) == len(coco["images"])
    for rec in hist_records:
        assert rec["total_pixels"] == 128 * 128
        assert sum(rec["pixel_counts"].values()) == 128 * 128
        assert abs(sum(rec["class_fractions"].values()) - 1.0) < 1e-4

    # Validate trajectory traces & paired counterfactual episodes
    traces = [
        json.loads(line)
        for line in (out_dir / "trajectory_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(traces) == 16
    assert all(len(tr["steps"]) > 10 and len(tr["steps"][0]["tof_ranges_m"]) == 9 for tr in traces)

    cf_records = [
        json.loads(line)
        for line in (out_dir / "counterfactual_episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(cf_records) == 16
    by_group: dict[str, list[dict[str, object]]] = {}
    for rec in cf_records:
        by_group.setdefault(str(rec["counterfactual_group_id"]), []).append(rec)
    assert len(by_group) == 8
    for pair in by_group.values():
        verdicts = {bool(item["sil_passed"]) for item in pair}
        assert verdicts == {False, True}

    # Validate exported OpenUSD stage files exist and parse cleanly
    for usda_name in manifest["files"]["openusd_stages"]:
        stage_info = inspect_usda_stage_structure((out_dir / usda_name).read_text(encoding="utf-8"))
        assert stage_info["valid_header"] is True
        assert stage_info["balanced_braces"] is True

    # Validate CLI entrypoint
    cli_dir = tmp_path / "cli_run"
    rc = main(["--worlds", "6", "--export-dir", str(cli_dir)])
    assert rc == 0
    assert (cli_dir / "dataset_manifest.json").exists()


def test_single_episode_and_ascii_doc_catalog_hygiene() -> None:
    world = sample_simready_workcell_world(0)
    cand = build_default_unrepaired_workcell_candidate()
    ep = run_sil_episode(cand, world, policy_mode="auto_seal_plus_route_replan")
    assert ep.sil_passed is True
    assert len(ep.telemetry[0].joint_positions_rad) == 14

    # Verify 100% ASCII / zero CJK across all 3 deliverables & catalog URL hygiene
    deliverables = (
        REPO_ROOT / "src" / "lab_rehearsal" / "isaac_virtual_world_sil.py",
        REPO_ROOT / "docs" / "ISAAC_SIM_VIRTUAL_WORLD_SIL.md",
        REPO_ROOT / "tests" / "test_isaac_virtual_world_sil.py",
    )
    for path in deliverables:
        text = path.read_text(encoding="utf-8")
        assert all(ord(ch) < 128 for ch in text), f"Non-ASCII character found in {path.name}"

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "check_catalog.py")],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
