"""NVIDIA Isaac Sim / OpenUSD Virtual World Software-in-the-Loop (SIL) Rehearsal Engine.

Implements pre-execution coupled protocol + embodied Microduck courier workcell rehearsal
and Omniverse Replicator-compatible synthetic failure/recovery dataset generation for
``lab-rehearsal`` (Auto-Lab Layer L4):

1. Step 1 (Microduck & Workcell Robot Import -> OpenUSD ``#usda 1.0``):
   - Builds and parses the 14-DoF bipedal ``microduck_courier`` URDF (with 4-vial courier
     backpack dock and motorized seal latch) alongside workcell instrument station
     articulations (``liquid_handler_station``, ``thermal_cycler_station``,
     ``centrifuge_station``).
   - Compiles articulations into standards-compliant ASCII OpenUSD (``#usda 1.0``) stages
     with ``PhysicsScene``, ``PhysicsArticulationRootAPI``, ``PhysxArticulationAPI``,
     ``PhysicsRigidBodyAPI``, ``PhysicsMassAPI``, ``PhysicsCollisionAPI``,
     ``PhysicsRevoluteJoint`` / ``PhysicsPrismaticJoint``, and ``PhysicsDriveAPI``.
   - Performs fail-closed preflight validation: joint-limit non-degeneracy, snap-to-limits
     posture clamping, positive-definite link mass/inertia tensors, bipedal Zero-Moment-Point
     (ZMP) static CoM support-polygon margin, kinematic tree acyclicity, and onboard sensor
     mount validation (unit quaternion, link existence, positive rate, unoccluded FOV).

2. Step 2 (SimReady Workcell Scene & Domain Randomization):
   - Populates seeded domain-randomized virtual workcell worlds with physically calibrated
     SimReady labware, instruments, mobile corridor obstacles, and wet-floor low-friction
     spill patches carrying ``UsdPhysics`` mass, static/dynamic friction, restitution,
     colliders, ``UsdPreviewSurface`` PBR materials, and ``SemanticsAPI`` semantic labels.

3. Step 3 (Full Stack-in-the-Loop Rehearsal & Synthetic Data Generation):
   - Couples ``lab_rehearsal.core`` deck protocol verification with closed-loop 3D bipedal
     locomotion, exact state-transition cylindrical Bessel free-surface slosh dynamics,
     Coulomb foot-floor friction-cone traction bounds, pinhole RGB-D + 9-ray ToF perception,
     and post-incubation thermal-quench transfer deadlines across ``N`` randomized worlds.
   - Catches ``unsealed_vial_slosh_spill``, ``thermal_quench_deadline_miss``, and
     ``low_friction_slip_hazard``, and verifies that ``auto_seal + route_replan`` achieves
     a 100% SIL pass rate across all ``N`` worlds.
   - Exports Replicator-compatible COCO 2D tight bounding boxes, occlusion-aware semantic
     class pixel histograms, multi-sensor trajectory traces, and paired same-seed pass/fault
     counterfactual episodes for world-model pretraining.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import re
import xml.etree.ElementTree as ET
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from .batched_mc import (
    antoine_evaporation_rate_ul_per_min,
    clopper_pearson_upper_bound,
    wilson_upper_bound,
)
from .core import (
    DEFAULT_DECK_SPEC,
    DeckSpec,
    Violation,
    protocol_hash,
    rehearse,
    verify,
)
from .deck_collision import LABWARE_GEOMETRIES

try:
    import isaacsim  # type: ignore[import-not-found]  # pragma: no cover

    HAS_ISAACSIM = bool(isaacsim)
except ImportError:
    HAS_ISAACSIM = False


ISAAC_SIL_SCHEMA_VERSION = "lab-rehearsal-isaac-sil/v1"
USD_UP_AXIS = "Z"
USD_METERS_PER_UNIT = 1.0
GRAVITY_M_S2 = 9.80665
BESSEL_J1_PRIME_ROOT_11 = 1.8411837813406593

PolicyMode = Literal[
    "unrepaired",
    "auto_seal_only",
    "route_replan_only",
    "auto_seal_plus_route_replan",
]

ALL_POLICY_MODES: tuple[PolicyMode, ...] = (
    "unrepaired",
    "auto_seal_only",
    "route_replan_only",
    "auto_seal_plus_route_replan",
)

SEMANTIC_CLASS_CATALOG: tuple[tuple[int, str, str], ...] = (
    (1, "lab_floor", "structure"),
    (2, "microplate", "labware"),
    (3, "sample_vial", "labware"),
    (4, "reagent_reservoir", "labware"),
    (5, "thermal_cycler", "instrument"),
    (6, "centrifuge", "instrument"),
    (7, "mobile_obstacle", "hazard"),
    (8, "wet_floor_patch", "hazard"),
)

SEMANTIC_NAME_TO_ID: dict[str, int] = {name: cid for cid, name, _ in SEMANTIC_CLASS_CATALOG}
SEMANTIC_ID_TO_NAME: dict[int, str] = {cid: name for cid, name, _ in SEMANTIC_CLASS_CATALOG}

REQUIRED_MICRODUCK_SENSORS: frozenset[str] = frozenset(
    {
        "head_rgbd_camera",
        "head_tof_range_array",
        "torso_imu_6axis",
        "backpack_slosh_conductance_probe",
        "left_foot_contact_sensor",
        "right_foot_contact_sensor",
    }
)


# ---------------------------------------------------------------------------
# Step 1: Microduck & Workcell Robot Articulation Specs, URDF, and OpenUSD
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CollisionPrimitiveSpec:
    """Geometric collision & visual primitive attached to a rigid link."""

    shape: Literal["box", "cylinder", "sphere"]
    dimensions_m: tuple[float, ...]
    local_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    color_rgb: tuple[float, float, float] = (0.85, 0.87, 0.90)


@dataclass(frozen=True)
class LinkSpec:
    """Rigid link mass, CoM, principal inertia, and collider geometry."""

    name: str
    mass_kg: float
    com_xyz_m: tuple[float, float, float]
    inertia_diag_kg_m2: tuple[float, float, float]
    collider: CollisionPrimitiveSpec


@dataclass(frozen=True)
class JointSpec:
    """Articulated joint connecting ``parent_link`` to ``child_link``."""

    name: str
    joint_type: Literal["revolute", "prismatic", "fixed"]
    parent_link: str
    child_link: str
    origin_xyz_m: tuple[float, float, float]
    axis_xyz: tuple[float, float, float] = (0.0, 1.0, 0.0)
    lower_limit: float = 0.0  # rad for revolute, m for prismatic
    upper_limit: float = 0.0
    home_position: float = 0.0
    max_effort: float = 8.0
    max_velocity: float = 6.0
    drive_stiffness: float = 45.0
    drive_damping: float = 3.5


@dataclass(frozen=True)
class SensorMountSpec:
    """Onboard perception, inertial, contact, or liquid-conductance sensor mount."""

    name: str
    sensor_type: Literal["rgbd_camera", "tof_array", "imu_6axis", "contact", "conductance_probe"]
    parent_link: str
    local_xyz_m: tuple[float, float, float]
    local_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    rate_hz: float = 60.0
    fov_deg: float = 70.0
    resolution_wh: tuple[int, int] = (64, 64)
    range_limits_m: tuple[float, float] = (0.08, 6.0)


@dataclass(frozen=True)
class ArticulationSpec:
    """Complete robot or workcell station articulation definition."""

    name: str
    role: Literal["mobile_courier", "workcell_station"]
    root_link: str
    world_xyz_m: tuple[float, float, float]
    world_yaw_rad: float
    links: tuple[LinkSpec, ...]
    joints: tuple[JointSpec, ...]
    sensors: tuple[SensorMountSpec, ...]
    support_polygon_xy_m: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class PreflightIssue:
    """Single preflight validation failure on an imported articulation."""

    articulation: str
    code: str
    component: str
    message: str


@dataclass(frozen=True)
class SnapToLimitsSummary:
    """Result of testing joint-limit clamping across extreme joint perturbations."""

    articulation: str
    tested_joints: int
    clamped_cleanly: bool
    max_limit_span: float
    home_within_limits: bool


@dataclass(frozen=True)
class ArticulationPreflightReport:
    """Comprehensive preflight report for Microduck and workcell articulations."""

    passed: bool
    articulation_names: tuple[str, ...]
    total_dof: int
    total_links: int
    total_sensors: int
    microduck_total_mass_kg: float
    microduck_com_xyz_m: tuple[float, float, float]
    microduck_zmp_static_margin_m: float
    snap_summaries: tuple[SnapToLimitsSummary, ...]
    issues: tuple[PreflightIssue, ...]


def _quat_from_pitch_deg(pitch_deg: float) -> tuple[float, float, float, float]:
    half = math.radians(float(pitch_deg)) * 0.5
    return (round(math.cos(half), 6), 0.0, round(math.sin(half), 6), 0.0)


def build_microduck_courier_urdf() -> str:
    """Emit a physically calibrated 14-DoF Microduck Wet-Lab Courier URDF XML string."""
    leg_sides = (("left", 0.065), ("right", -0.065))
    lines: list[str] = [
        '<?xml version="1.0"?>',
        '<robot name="microduck_courier">',
        '  <link name="base_link">',
        "    <inertial>",
        '      <origin xyz="0.0 0.0 0.02" rpy="0 0 0"/>',
        '      <mass value="1.650"/>',
        '      <inertia ixx="0.0115" ixy="0.0" ixz="0.0" iyy="0.0128" iyz="0.0" izz="0.0096"/>',
        "    </inertial>",
        "    <collision>",
        '      <origin xyz="0.0 0.0 0.02" rpy="0 0 0"/>',
        '      <geometry><box size="0.18 0.15 0.16"/></geometry>',
        "    </collision>",
        "  </link>",
        '  <link name="backpack_rack_link">',
        "    <inertial>",
        '      <origin xyz="0.0 0.0 0.0" rpy="0 0 0"/>',
        '      <mass value="0.280"/>',
        '      <inertia ixx="0.0012" ixy="0.0" ixz="0.0" iyy="0.0014" iyz="0.0" izz="0.0011"/>',
        "    </inertial>",
        "    <collision>",
        '      <origin xyz="0.0 0.0 0.0" rpy="0 0 0"/>',
        '      <geometry><box size="0.11 0.11 0.09"/></geometry>',
        "    </collision>",
        "  </link>",
        '  <joint name="backpack_dock_fixed" type="fixed">',
        '    <parent link="base_link"/>',
        '    <child link="backpack_rack_link"/>',
        '    <origin xyz="-0.045 0.0 0.055" rpy="0 0 0"/>',
        "  </joint>",
    ]

    for side, y_off in leg_sides:
        chain = (
            (
                f"{side}_hip_yaw",
                "base_link",
                f"{side}_hip_yaw_link",
                (0.0, y_off, -0.065),
                (0, 0, 1),
                (-0.45, 0.45),
                0.110,
                (0.04, 0.04, 0.04),
            ),
            (
                f"{side}_hip_roll",
                f"{side}_hip_yaw_link",
                f"{side}_hip_roll_link",
                (0.0, 0.0, -0.020),
                (1, 0, 0),
                (-0.40, 0.40),
                0.115,
                (0.04, 0.04, 0.04),
            ),
            (
                f"{side}_hip_pitch",
                f"{side}_hip_roll_link",
                f"{side}_thigh_link",
                (0.0, 0.0, -0.025),
                (0, 1, 0),
                (-0.95, 0.85),
                0.240,
                (0.045, 0.045, 0.11),
            ),
            (
                f"{side}_knee_pitch",
                f"{side}_thigh_link",
                f"{side}_shank_link",
                (0.0, 0.0, -0.105),
                (0, 1, 0),
                (0.05, 1.45),
                0.210,
                (0.04, 0.04, 0.10),
            ),
            (
                f"{side}_ankle_pitch",
                f"{side}_shank_link",
                f"{side}_foot_link",
                (0.0, 0.0, -0.095),
                (0, 1, 0),
                (-0.75, 0.75),
                0.145,
                (0.11, 0.065, 0.025),
            ),
        )
        for jname, parent, child, xyz, axis, lims, mass, box_sz in chain:
            ixx = round(max(1e-4, mass * (box_sz[1] ** 2 + box_sz[2] ** 2) / 12.0 + 1e-4), 6)
            iyy = round(max(1e-4, mass * (box_sz[0] ** 2 + box_sz[2] ** 2) / 12.0 + 1e-4), 6)
            izz = round(max(1e-4, mass * (box_sz[0] ** 2 + box_sz[1] ** 2) / 12.0 + 1e-4), 6)
            home = 0.18 if "knee" in jname else 0.0
            lines.extend(
                [
                    f'  <link name="{child}">',
                    "    <inertial>",
                    '      <origin xyz="0.0 0.0 0.0" rpy="0 0 0"/>',
                    f'      <mass value="{mass:.3f}"/>',
                    f'      <inertia ixx="{ixx}" ixy="0.0" ixz="0.0" iyy="{iyy}" iyz="0.0" izz="{izz}"/>',
                    "    </inertial>",
                    "    <collision>",
                    '      <origin xyz="0.0 0.0 0.0" rpy="0 0 0"/>',
                    f'      <geometry><box size="{box_sz[0]} {box_sz[1]} {box_sz[2]}"/></geometry>',
                    "    </collision>",
                    "  </link>",
                    f'  <joint name="{jname}" type="revolute">',
                    f'    <parent link="{parent}"/>',
                    f'    <child link="{child}"/>',
                    f'    <origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0 0 0"/>',
                    f'    <axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>',
                    f'    <limit lower="{lims[0]}" upper="{lims[1]}" effort="9.5" velocity="7.0"/>',
                    f'    <calibration rising="{home}"/>',
                    "  </joint>",
                ]
            )

    head_chain = (
        ("neck_pitch", "base_link", "neck_link", (0.035, 0.0, 0.095), (0, 1, 0), (-0.55, 0.55), 0.095, (0.04, 0.04, 0.06)),
        ("head_pan", "neck_link", "head_pan_link", (0.0, 0.0, 0.045), (0, 0, 1), (-1.10, 1.10), 0.085, (0.05, 0.05, 0.05)),
        ("head_tilt", "head_pan_link", "head_tilt_link", (0.015, 0.0, 0.030), (0, 1, 0), (-0.65, 0.65), 0.115, (0.08, 0.075, 0.065)),
        ("beak_latch_yaw", "backpack_rack_link", "seal_latch_link", (0.0, 0.0, 0.050), (0, 0, 1), (-0.10, 1.57), 0.055, (0.08, 0.08, 0.018)),
    )
    for jname, parent, child, xyz, axis, lims, mass, box_sz in head_chain:
        ixx = round(max(1e-4, mass * (box_sz[1] ** 2 + box_sz[2] ** 2) / 12.0 + 1e-4), 6)
        iyy = round(max(1e-4, mass * (box_sz[0] ** 2 + box_sz[2] ** 2) / 12.0 + 1e-4), 6)
        izz = round(max(1e-4, mass * (box_sz[0] ** 2 + box_sz[1] ** 2) / 12.0 + 1e-4), 6)
        lines.extend(
            [
                f'  <link name="{child}">',
                "    <inertial>",
                '      <origin xyz="0.0 0.0 0.0" rpy="0 0 0"/>',
                f'      <mass value="{mass:.3f}"/>',
                f'      <inertia ixx="{ixx}" ixy="0.0" ixz="0.0" iyy="{iyy}" iyz="0.0" izz="{izz}"/>',
                "    </inertial>",
                "    <collision>",
                '      <origin xyz="0.0 0.0 0.0" rpy="0 0 0"/>',
                f'      <geometry><box size="{box_sz[0]} {box_sz[1]} {box_sz[2]}"/></geometry>',
                "    </collision>",
                "  </link>",
                f'  <joint name="{jname}" type="revolute">',
                f'    <parent link="{parent}"/>',
                f'    <child link="{child}"/>',
                f'    <origin xyz="{xyz[0]} {xyz[1]} {xyz[2]}" rpy="0 0 0"/>',
                f'    <axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>',
                f'    <limit lower="{lims[0]}" upper="{lims[1]}" effort="4.5" velocity="5.5"/>',
                '    <calibration rising="0.0"/>',
                "  </joint>",
            ]
        )

    lines.append("</robot>")
    return "\n".join(lines) + "\n"


def _parse_xyz_attr(raw: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[float, float, float]:
    if not raw:
        return default
    parts = [float(tok) for tok in raw.strip().split()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3-vector xyz attribute, got {raw!r}")
    return (parts[0], parts[1], parts[2])


def parse_urdf_articulation(
    urdf_xml: str,
    *,
    role: Literal["mobile_courier", "workcell_station"] = "mobile_courier",
    world_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.31),
    world_yaw_rad: float = 0.0,
    sensors: Sequence[SensorMountSpec] | None = None,
    support_polygon_xy_m: Sequence[tuple[float, float]] | None = None,
) -> ArticulationSpec:
    """Parse URDF XML into a validated ``ArticulationSpec`` for OpenUSD compilation."""
    root = ET.fromstring(urdf_xml)
    if root.tag != "robot":
        raise ValueError(f"Expected root <robot> element in URDF, got <{root.tag}>")
    robot_name = str(root.attrib.get("name", "imported_robot")).strip()

    links: list[LinkSpec] = []
    for link_el in root.findall("link"):
        lname = str(link_el.attrib["name"])
        inertial = link_el.find("inertial")
        mass_kg = 0.1
        com_xyz = (0.0, 0.0, 0.0)
        inertia_diag = (1e-4, 1e-4, 1e-4)
        if inertial is not None:
            orig_el = inertial.find("origin")
            if orig_el is not None:
                com_xyz = _parse_xyz_attr(orig_el.attrib.get("xyz"))
            mass_el = inertial.find("mass")
            if mass_el is not None:
                mass_kg = float(mass_el.attrib.get("value", "0.1"))
            in_el = inertial.find("inertia")
            if in_el is not None:
                inertia_diag = (
                    float(in_el.attrib.get("ixx", "1e-4")),
                    float(in_el.attrib.get("iyy", "1e-4")),
                    float(in_el.attrib.get("izz", "1e-4")),
                )

        coll_el = link_el.find("collision")
        shape: Literal["box", "cylinder", "sphere"] = "box"
        dims: tuple[float, ...] = (0.05, 0.05, 0.05)
        c_xyz = (0.0, 0.0, 0.0)
        if coll_el is not None:
            c_orig = coll_el.find("origin")
            if c_orig is not None:
                c_xyz = _parse_xyz_attr(c_orig.attrib.get("xyz"))
            geom_el = coll_el.find("geometry")
            if geom_el is not None:
                box_el = geom_el.find("box")
                cyl_el = geom_el.find("cylinder")
                sph_el = geom_el.find("sphere")
                if box_el is not None:
                    shape = "box"
                    dims = _parse_xyz_attr(box_el.attrib.get("size"), (0.05, 0.05, 0.05))
                elif cyl_el is not None:
                    shape = "cylinder"
                    dims = (
                        float(cyl_el.attrib.get("radius", "0.025")),
                        float(cyl_el.attrib.get("length", "0.05")),
                    )
                elif sph_el is not None:
                    shape = "sphere"
                    dims = (float(sph_el.attrib.get("radius", "0.025")),)

        color = (0.94, 0.77, 0.18) if "microduck" in robot_name else (0.78, 0.82, 0.88)
        links.append(
            LinkSpec(
                name=lname,
                mass_kg=mass_kg,
                com_xyz_m=com_xyz,
                inertia_diag_kg_m2=inertia_diag,
                collider=CollisionPrimitiveSpec(
                    shape=shape,
                    dimensions_m=dims,
                    local_xyz_m=c_xyz,
                    color_rgb=color,
                ),
            )
        )

    joints: list[JointSpec] = []
    child_names: set[str] = set()
    for j_el in root.findall("joint"):
        jname = str(j_el.attrib["name"])
        raw_type = str(j_el.attrib.get("type", "fixed")).strip()
        if raw_type == "continuous":
            jtype: Literal["revolute", "prismatic", "fixed"] = "revolute"
            lower, upper = -math.pi, math.pi
        elif raw_type in ("revolute", "prismatic", "fixed"):
            jtype = raw_type  # type: ignore[assignment]
            lower, upper = (-1.0, 1.0) if jtype != "fixed" else (0.0, 0.0)
        else:
            raise ValueError(f"Unsupported URDF joint type {raw_type!r} on joint {jname!r}")

        parent_el = j_el.find("parent")
        child_el = j_el.find("child")
        if parent_el is None or child_el is None:
            raise ValueError(f"Joint {jname!r} missing <parent> or <child>")
        parent_link = str(parent_el.attrib["link"])
        child_link = str(child_el.attrib["link"])
        child_names.add(child_link)

        orig_el = j_el.find("origin")
        origin_xyz = _parse_xyz_attr(orig_el.attrib.get("xyz")) if orig_el is not None else (0.0, 0.0, 0.0)
        axis_el = j_el.find("axis")
        axis_xyz = _parse_xyz_attr(axis_el.attrib.get("xyz"), (0.0, 1.0, 0.0)) if axis_el is not None else (0.0, 1.0, 0.0)

        effort = 8.0
        velocity = 6.0
        lim_el = j_el.find("limit")
        if lim_el is not None and jtype != "fixed":
            lower = float(lim_el.attrib.get("lower", str(lower)))
            upper = float(lim_el.attrib.get("upper", str(upper)))
            effort = float(lim_el.attrib.get("effort", "8.0"))
            velocity = float(lim_el.attrib.get("velocity", "6.0"))

        home = 0.0
        cal_el = j_el.find("calibration")
        if cal_el is not None and "rising" in cal_el.attrib:
            home = float(cal_el.attrib["rising"])
        elif jtype != "fixed":
            home = 0.5 * (lower + upper) if not (lower <= 0.0 <= upper) else 0.0

        joints.append(
            JointSpec(
                name=jname,
                joint_type=jtype,
                parent_link=parent_link,
                child_link=child_link,
                origin_xyz_m=origin_xyz,
                axis_xyz=axis_xyz,
                lower_limit=lower,
                upper_limit=upper,
                home_position=home,
                max_effort=effort,
                max_velocity=velocity,
                drive_stiffness=52.0 if "hip" in jname or "knee" in jname else 28.0,
                drive_damping=4.2 if "hip" in jname or "knee" in jname else 2.2,
            )
        )

    root_candidates = [lnk.name for lnk in links if lnk.name not in child_names]
    root_link = root_candidates[0] if root_candidates else (links[0].name if links else "base_link")

    default_sensors: tuple[SensorMountSpec, ...] = (
        tuple(sensors)
        if sensors is not None
        else (
            SensorMountSpec(
                name="head_rgbd_camera",
                sensor_type="rgbd_camera",
                parent_link="head_tilt_link",
                local_xyz_m=(0.048, 0.0, 0.018),
                local_quat_wxyz=_quat_from_pitch_deg(16.0),
                rate_hz=30.0,
                fov_deg=70.0,
                resolution_wh=(128, 128),
                range_limits_m=(0.12, 8.0),
            ),
            SensorMountSpec(
                name="head_tof_range_array",
                sensor_type="tof_array",
                parent_link="head_tilt_link",
                local_xyz_m=(0.050, 0.0, -0.006),
                local_quat_wxyz=_quat_from_pitch_deg(12.0),
                rate_hz=60.0,
                fov_deg=90.0,
                range_limits_m=(0.05, 4.5),
            ),
            SensorMountSpec(
                name="torso_imu_6axis",
                sensor_type="imu_6axis",
                parent_link="base_link",
                local_xyz_m=(0.0, 0.0, 0.015),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                rate_hz=200.0,
            ),
            SensorMountSpec(
                name="backpack_slosh_conductance_probe",
                sensor_type="conductance_probe",
                parent_link="backpack_rack_link",
                local_xyz_m=(0.0, 0.0, 0.038),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                rate_hz=100.0,
            ),
            SensorMountSpec(
                name="left_foot_contact_sensor",
                sensor_type="contact",
                parent_link="left_foot_link",
                local_xyz_m=(0.0, 0.0, -0.012),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                rate_hz=200.0,
            ),
            SensorMountSpec(
                name="right_foot_contact_sensor",
                sensor_type="contact",
                parent_link="right_foot_link",
                local_xyz_m=(0.0, 0.0, -0.012),
                local_quat_wxyz=(1.0, 0.0, 0.0, 0.0),
                rate_hz=200.0,
            ),
        )
    )

    default_support = (
        tuple(support_polygon_xy_m)
        if support_polygon_xy_m is not None
        else (
            (-0.075, -0.098),
            (0.065, -0.098),
            (0.065, 0.098),
            (-0.075, 0.098),
        )
    )

    return ArticulationSpec(
        name=robot_name,
        role=role,
        root_link=root_link,
        world_xyz_m=world_xyz_m,
        world_yaw_rad=world_yaw_rad,
        links=tuple(links),
        joints=tuple(joints),
        sensors=default_sensors,
        support_polygon_xy_m=default_support,
    )


def build_workcell_station_articulations() -> tuple[ArticulationSpec, ...]:
    """Construct OpenUSD physics articulations for the three workcell instrument stations."""
    liquid_handler = ArticulationSpec(
        name="liquid_handler_station",
        role="workcell_station",
        root_link="deck_frame_link",
        world_xyz_m=(-0.45, 0.0, 0.42),
        world_yaw_rad=0.0,
        links=(
            LinkSpec(
                name="deck_frame_link",
                mass_kg=42.0,
                com_xyz_m=(0.0, 0.0, 0.15),
                inertia_diag_kg_m2=(1.85, 2.10, 2.45),
                collider=CollisionPrimitiveSpec("box", (0.63, 0.57, 0.66), (0.0, 0.0, 0.33), (0.82, 0.85, 0.89)),
            ),
            LinkSpec(
                name="gantry_x_link",
                mass_kg=2.4,
                com_xyz_m=(0.0, 0.0, 0.0),
                inertia_diag_kg_m2=(0.045, 0.012, 0.048),
                collider=CollisionPrimitiveSpec("box", (0.06, 0.48, 0.05), (0.0, 0.0, 0.0), (0.35, 0.38, 0.44)),
            ),
            LinkSpec(
                name="gantry_yz_carriage_link",
                mass_kg=1.1,
                com_xyz_m=(0.0, 0.0, 0.0),
                inertia_diag_kg_m2=(0.008, 0.008, 0.005),
                collider=CollisionPrimitiveSpec("box", (0.07, 0.07, 0.18), (0.0, 0.0, 0.0), (0.25, 0.52, 0.85)),
            ),
            LinkSpec(
                name="pipette_plunger_link",
                mass_kg=0.085,
                com_xyz_m=(0.0, 0.0, 0.0),
                inertia_diag_kg_m2=(2e-4, 2e-4, 1e-4),
                collider=CollisionPrimitiveSpec("cylinder", (0.009, 0.12), (0.0, 0.0, 0.0), (0.92, 0.92, 0.95)),
            ),
        ),
        joints=(
            JointSpec("gantry_x_joint", "prismatic", "deck_frame_link", "gantry_x_link", (0.0, 0.0, 0.52), (1.0, 0.0, 0.0), -0.20, 0.20, 0.0, 60.0, 0.5, 450.0, 38.0),
            JointSpec("gantry_z_joint", "prismatic", "gantry_x_link", "gantry_yz_carriage_link", (0.0, 0.0, -0.06), (0.0, 0.0, 1.0), -0.18, 0.05, 0.0, 50.0, 0.35, 420.0, 35.0),
            JointSpec("pipette_plunger_joint", "prismatic", "gantry_yz_carriage_link", "pipette_plunger_link", (0.0, 0.0, -0.05), (0.0, 0.0, 1.0), -0.025, 0.025, 0.0, 22.0, 0.12, 300.0, 24.0),
        ),
        sensors=(
            SensorMountSpec("deck_overhead_camera", "rgbd_camera", "deck_frame_link", (0.0, 0.0, 0.62), _quat_from_pitch_deg(89.0), 15.0, 65.0, (128, 128), (0.10, 1.5)),
            SensorMountSpec("pipette_pressure_probe", "conductance_probe", "pipette_plunger_link", (0.0, 0.0, -0.055), (1.0, 0.0, 0.0, 0.0), 250.0),
        ),
    )

    thermal_cycler = ArticulationSpec(
        name="thermal_cycler_station",
        role="workcell_station",
        root_link="cycler_chassis_link",
        world_xyz_m=(2.55, 0.65, 0.42),
        world_yaw_rad=math.pi,
        links=(
            LinkSpec(
                name="cycler_chassis_link",
                mass_kg=11.8,
                com_xyz_m=(0.0, 0.0, 0.08),
                inertia_diag_kg_m2=(0.14, 0.18, 0.19),
                collider=CollisionPrimitiveSpec("box", (0.26, 0.22, 0.16), (0.0, 0.0, 0.08), (0.20, 0.26, 0.34)),
            ),
            LinkSpec(
                name="cycler_heated_lid_link",
                mass_kg=1.45,
                com_xyz_m=(0.08, 0.0, 0.015),
                inertia_diag_kg_m2=(0.009, 0.012, 0.014),
                collider=CollisionPrimitiveSpec("box", (0.22, 0.19, 0.035), (0.08, 0.0, 0.015), (0.28, 0.62, 0.84)),
            ),
        ),
        joints=(
            JointSpec(
                "cycler_lid_hinge",
                "revolute",
                "cycler_chassis_link",
                "cycler_heated_lid_link",
                (-0.10, 0.0, 0.16),
                (0.0, 1.0, 0.0),
                0.0,
                1.92,
                0.95,
                16.0,
                1.8,
                85.0,
                9.5,
            ),
        ),
        sensors=(
            SensorMountSpec("peltier_block_contact_sensor", "contact", "cycler_chassis_link", (0.0, 0.0, 0.155), (1.0, 0.0, 0.0, 0.0), 50.0),
        ),
    )

    centrifuge = ArticulationSpec(
        name="centrifuge_station",
        role="workcell_station",
        root_link="centrifuge_housing_link",
        world_xyz_m=(2.75, -0.75, 0.42),
        world_yaw_rad=math.pi,
        links=(
            LinkSpec(
                name="centrifuge_housing_link",
                mass_kg=26.5,
                com_xyz_m=(0.0, 0.0, 0.14),
                inertia_diag_kg_m2=(0.52, 0.58, 0.64),
                collider=CollisionPrimitiveSpec("box", (0.38, 0.42, 0.28), (0.0, 0.0, 0.14), (0.86, 0.88, 0.91)),
            ),
            LinkSpec(
                name="centrifuge_safety_lid_link",
                mass_kg=2.1,
                com_xyz_m=(0.12, 0.0, 0.02),
                inertia_diag_kg_m2=(0.018, 0.021, 0.026),
                collider=CollisionPrimitiveSpec("box", (0.32, 0.34, 0.035), (0.12, 0.0, 0.02), (0.30, 0.34, 0.40)),
            ),
            LinkSpec(
                name="centrifuge_rotor_link",
                mass_kg=1.85,
                com_xyz_m=(0.0, 0.0, 0.0),
                inertia_diag_kg_m2=(0.011, 0.011, 0.019),
                collider=CollisionPrimitiveSpec("cylinder", (0.12, 0.09), (0.0, 0.0, 0.0), (0.55, 0.58, 0.64)),
            ),
        ),
        joints=(
            JointSpec("centrifuge_lid_hinge", "revolute", "centrifuge_housing_link", "centrifuge_safety_lid_link", (-0.15, 0.0, 0.28), (0.0, 1.0, 0.0), 0.0, 1.65, 0.85, 24.0, 1.5, 95.0, 11.0),
            JointSpec("centrifuge_rotor_spindle", "revolute", "centrifuge_housing_link", "centrifuge_rotor_link", (0.0, 0.0, 0.15), (0.0, 0.0, 1.0), -314.16, 314.16, 0.0, 18.0, 420.0, 12.0, 1.8),
        ),
        sensors=(
            SensorMountSpec("rotor_imbalance_imu", "imu_6axis", "centrifuge_housing_link", (0.0, 0.0, 0.15), (1.0, 0.0, 0.0, 0.0), 400.0),
        ),
    )

    return (liquid_handler, thermal_cycler, centrifuge)


def build_default_workcell_articulations() -> tuple[ArticulationSpec, ...]:
    """Build the full Microduck courier + 3 workcell station articulations."""
    microduck = parse_urdf_articulation(build_microduck_courier_urdf())
    return (microduck, *build_workcell_station_articulations())


def build_isaacsim_import_config_dict() -> dict[str, Any]:
    """Return canonical ``isaacsim.asset.importer.urdf.ImportConfig`` parameters."""
    return {
        "merge_fixed_joints": False,
        "convex_decomp": False,
        "import_inertia_tensor": True,
        "fix_base": False,
        "self_collision": True,
        "default_drive_type": "position",
        "default_drive_strength": 45.0,
        "default_position_drive_damping": 3.5,
        "distance_scale": 1.0,
        "up_vector": [0.0, 0.0, 1.0],
        "has_native_isaacsim_runtime": HAS_ISAACSIM,
    }


def _point_to_polygon_signed_margin(pt: tuple[float, float], poly: Sequence[tuple[float, float]]) -> float:
    """Signed inward distance from 2D point ``pt`` to convex CCW polygon ``poly``."""
    if len(poly) < 3:
        return -1.0
    px, py = pt
    min_signed = float("inf")
    n = len(poly)
    for idx in range(n):
        x0, y0 = poly[idx]
        x1, y1 = poly[(idx + 1) % n]
        ex, ey = x1 - x0, y1 - y0
        elen = math.hypot(ex, ey)
        if elen <= 1e-12:
            continue
        # Left-hand inward normal for CCW polygon
        signed_d = (ex * (py - y0) - ey * (px - x0)) / elen
        min_signed = min(min_signed, signed_d)
    return min_signed


def _compute_tree_link_origins(art: ArticulationSpec) -> dict[str, tuple[float, float, float]]:
    """Compute approximate link origins in the articulation root frame at zero joint angle."""
    origins: dict[str, tuple[float, float, float]] = {art.root_link: (0.0, 0.0, 0.0)}
    adj: dict[str, list[JointSpec]] = {}
    for j in art.joints:
        adj.setdefault(j.parent_link, []).append(j)
    queue: deque[str] = deque([art.root_link])
    visited: set[str] = {art.root_link}
    while queue:
        cur = queue.popleft()
        cx, cy, cz = origins[cur]
        for j in adj.get(cur, ()):
            if j.child_link in visited:
                continue
            visited.add(j.child_link)
            ox, oy, oz = j.origin_xyz_m
            origins[j.child_link] = (cx + ox, cy + oy, cz + oz)
            queue.append(j.child_link)
    return origins


def validate_workcell_articulations(
    articulations: Sequence[ArticulationSpec],
    *,
    min_zmp_margin_m: float = 0.015,
) -> ArticulationPreflightReport:
    """Run fail-closed joint-limit, inertia, CoM/ZMP, tree, and sensor-mount preflight checks."""
    issues: list[PreflightIssue] = []
    snap_summaries: list[SnapToLimitsSummary] = []

    if not articulations:
        issues.append(PreflightIssue("<empty>", "empty_workcell", "stage", "No articulations provided."))

    total_dof = 0
    total_links = 0
    total_sensors = 0
    microduck_mass = 0.0
    microduck_com = (0.0, 0.0, 0.0)
    microduck_zmp_margin = -1.0

    for art in articulations:
        link_map = {lnk.name: lnk for lnk in art.links}
        total_links += len(art.links)
        total_sensors += len(art.sensors)

        if art.root_link not in link_map:
            issues.append(
                PreflightIssue(art.name, "missing_root_link", art.root_link, "Root link not present in links.")
            )

        # 1. Link mass & principal inertia positive-definiteness + triangle inequality
        for lnk in art.links:
            ixx, iyy, izz = lnk.inertia_diag_kg_m2
            if not math.isfinite(lnk.mass_kg) or lnk.mass_kg <= 0.0:
                issues.append(
                    PreflightIssue(art.name, "invalid_link_mass", lnk.name, f"Mass must be > 0, got {lnk.mass_kg}.")
                )
            if min(ixx, iyy, izz) <= 0.0 or not all(math.isfinite(v) for v in (ixx, iyy, izz)):
                issues.append(
                    PreflightIssue(
                        art.name,
                        "non_positive_inertia",
                        lnk.name,
                        f"Principal inertias must be positive finite, got {lnk.inertia_diag_kg_m2}.",
                    )
                )
            elif (ixx + iyy < izz * 0.999) or (ixx + izz < iyy * 0.999) or (iyy + izz < ixx * 0.999):
                issues.append(
                    PreflightIssue(
                        art.name,
                        "inertia_triangle_violation",
                        lnk.name,
                        f"Principal inertias violate rigid-body triangle inequality: {lnk.inertia_diag_kg_m2}.",
                    )
                )

        # 2. Kinematic tree connectivity & acyclicity + joint limits & snap-to-limits test
        children_seen: set[str] = set()
        actuated_count = 0
        all_clamped = True
        all_home_ok = True
        max_span = 0.0

        for j in art.joints:
            if j.parent_link not in link_map:
                issues.append(
                    PreflightIssue(art.name, "unknown_parent_link", j.name, f"Unknown parent {j.parent_link!r}.")
                )
            if j.child_link not in link_map:
                issues.append(
                    PreflightIssue(art.name, "unknown_child_link", j.name, f"Unknown child {j.child_link!r}.")
                )
            if j.child_link in children_seen or j.child_link == art.root_link:
                issues.append(
                    PreflightIssue(art.name, "kinematic_cycle_or_multi_parent", j.name, f"Cycle on {j.child_link!r}.")
                )
            children_seen.add(j.child_link)

            axis_norm = math.sqrt(sum(c * c for c in j.axis_xyz))
            if j.joint_type != "fixed" and abs(axis_norm - 1.0) > 1e-3:
                issues.append(
                    PreflightIssue(art.name, "non_unit_joint_axis", j.name, f"Joint axis norm {axis_norm:.4f} != 1.")
                )

            if j.joint_type != "fixed":
                actuated_count += 1
                total_dof += 1
                if not (math.isfinite(j.lower_limit) and math.isfinite(j.upper_limit)) or j.lower_limit >= j.upper_limit:
                    issues.append(
                        PreflightIssue(
                            art.name,
                            "degenerate_joint_limits",
                            j.name,
                            f"Expected finite lower < upper, got [{j.lower_limit}, {j.upper_limit}].",
                        )
                    )
                    all_clamped = False
                else:
                    span = j.upper_limit - j.lower_limit
                    max_span = max(max_span, span)
                    for probe in (j.lower_limit - 2.5, j.upper_limit + 2.5, j.home_position):
                        snapped = min(j.upper_limit, max(j.lower_limit, probe))
                        if not (j.lower_limit - 1e-9 <= snapped <= j.upper_limit + 1e-9):
                            all_clamped = False
                    if not (j.lower_limit - 1e-9 <= j.home_position <= j.upper_limit + 1e-9):
                        all_home_ok = False
                        issues.append(
                            PreflightIssue(
                                art.name,
                                "home_outside_joint_limits",
                                j.name,
                                f"Home {j.home_position} outside [{j.lower_limit}, {j.upper_limit}].",
                            )
                        )
                if j.max_effort <= 0.0 or j.max_velocity <= 0.0 or j.drive_stiffness <= 0.0 or j.drive_damping <= 0.0:
                    issues.append(
                        PreflightIssue(
                            art.name,
                            "invalid_drive_gains",
                            j.name,
                            "Joint effort, velocity, stiffness, and damping must all be > 0.",
                        )
                    )

        origins = _compute_tree_link_origins(art)
        if len(origins) != len(art.links):
            unreached = sorted(set(link_map) - set(origins))
            issues.append(
                PreflightIssue(art.name, "disconnected_links", ",".join(unreached), "Unreachable rigid links.")
            )

        snap_summaries.append(
            SnapToLimitsSummary(
                articulation=art.name,
                tested_joints=actuated_count,
                clamped_cleanly=all_clamped,
                max_limit_span=round(max_span, 6),
                home_within_limits=all_home_ok,
            )
        )

        # 3. Sensor-mount preflight checks
        sensor_names = {s.name for s in art.sensors}
        if art.role == "mobile_courier":
            missing_req = sorted(REQUIRED_MICRODUCK_SENSORS - sensor_names)
            for mname in missing_req:
                issues.append(
                    PreflightIssue(art.name, "missing_required_sensor", mname, f"Required sensor {mname!r} unmounted.")
                )

        for s in art.sensors:
            if s.parent_link not in link_map:
                issues.append(
                    PreflightIssue(art.name, "sensor_invalid_parent_link", s.name, f"Unknown link {s.parent_link!r}.")
                )
            qnorm = math.sqrt(sum(c * c for c in s.local_quat_wxyz))
            if abs(qnorm - 1.0) > 1e-3:
                issues.append(
                    PreflightIssue(art.name, "sensor_non_unit_quaternion", s.name, f"Quat norm {qnorm:.4f} != 1.")
                )
            if s.rate_hz <= 0.0:
                issues.append(
                    PreflightIssue(art.name, "sensor_invalid_rate", s.name, f"Sensor rate {s.rate_hz} must be > 0.")
                )
            if s.sensor_type in ("rgbd_camera", "tof_array"):
                if not (5.0 <= s.fov_deg <= 175.0) or s.range_limits_m[0] <= 0.0 or s.range_limits_m[0] >= s.range_limits_m[1]:
                    issues.append(
                        PreflightIssue(art.name, "sensor_invalid_optics", s.name, "Invalid camera/ToF FOV or clip range.")
                    )
                # Ensure forward optical mount sits outside parent link core half-extent (no self-occlusion)
                if s.parent_link in link_map and art.role == "mobile_courier":
                    p_lnk = link_map[s.parent_link]
                    if p_lnk.collider.shape == "box":
                        half_x = 0.5 * p_lnk.collider.dimensions_m[0]
                        if s.local_xyz_m[0] < half_x * 0.85:
                            issues.append(
                                PreflightIssue(
                                    art.name,
                                    "sensor_occluded_by_parent_collider",
                                    s.name,
                                    f"Forward mount x={s.local_xyz_m[0]} inside parent half-extent {half_x}.",
                                )
                            )

        # 4. Bipedal Microduck CoM & ZMP support polygon check
        if art.role == "mobile_courier":
            weighted = [0.0, 0.0, 0.0]
            msum = 0.0
            for lnk in art.links:
                ox, oy, oz = origins.get(lnk.name, (0.0, 0.0, 0.0))
                cx, cy, cz = lnk.com_xyz_m
                m = max(0.0, lnk.mass_kg)
                msum += m
                weighted[0] += m * (ox + cx)
                weighted[1] += m * (oy + cy)
                weighted[2] += m * (oz + cz)
            if msum > 0.0:
                microduck_mass = round(msum, 6)
                microduck_com = (
                    round(weighted[0] / msum, 6),
                    round(weighted[1] / msum, 6),
                    round(weighted[2] / msum, 6),
                )
                # Convert clockwise/arbitrary support polygon to CCW order around centroid
                if len(art.support_polygon_xy_m) >= 3:
                    cx_p = sum(p[0] for p in art.support_polygon_xy_m) / len(art.support_polygon_xy_m)
                    cy_p = sum(p[1] for p in art.support_polygon_xy_m) / len(art.support_polygon_xy_m)
                    ccw_poly = sorted(
                        art.support_polygon_xy_m,
                        key=lambda p: math.atan2(p[1] - cy_p, p[0] - cx_p),
                    )
                    microduck_zmp_margin = round(
                        _point_to_polygon_signed_margin((microduck_com[0], microduck_com[1]), ccw_poly),
                        6,
                    )
                if microduck_zmp_margin < min_zmp_margin_m:
                    issues.append(
                        PreflightIssue(
                            art.name,
                            "zmp_support_polygon_violation",
                            "base_link",
                            f"Static CoM XY {microduck_com[:2]} margin {microduck_zmp_margin:.4f} m < {min_zmp_margin_m} m.",
                        )
                    )

    return ArticulationPreflightReport(
        passed=(len(issues) == 0),
        articulation_names=tuple(a.name for a in articulations),
        total_dof=total_dof,
        total_links=total_links,
        total_sensors=total_sensors,
        microduck_total_mass_kg=microduck_mass,
        microduck_com_xyz_m=microduck_com,
        microduck_zmp_static_margin_m=microduck_zmp_margin,
        snap_summaries=tuple(snap_summaries),
        issues=tuple(issues),
    )


def _usd_token(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(raw))
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"prim_{cleaned}"
    return cleaned


def _axis_token_and_sign(axis_xyz: tuple[float, float, float]) -> str:
    ax, ay, az = (abs(axis_xyz[0]), abs(axis_xyz[1]), abs(axis_xyz[2]))
    if ax >= ay and ax >= az:
        return "X"
    if ay >= ax and ay >= az:
        return "Y"
    return "Z"


def _emit_articulation_usda_lines(art: ArticulationSpec, parent_path: str, indent: str = "        ") -> list[str]:
    art_tok = _usd_token(art.name)
    art_path = f"{parent_path}/{art_tok}"
    yaw_deg = round(math.degrees(art.world_yaw_rad), 4)
    wx, wy, wz = (round(v, 5) for v in art.world_xyz_m)
    lines: list[str] = [
        f'{indent}def Xform "{art_tok}" (',
        f'{indent}    prepend apiSchemas = ["PhysicsArticulationRootAPI", "PhysxArticulationAPI"]',
        f"{indent})",
        f"{indent}{{",
        f'{indent}    custom string isaac:role = "{art.role}"',
        f"{indent}    bool physxArticulation:enabledSelfCollisions = true",
        f"{indent}    double3 xformOp:translate = ({wx}, {wy}, {wz})",
        f"{indent}    float xformOp:rotateZ = {yaw_deg}",
        f'{indent}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]',
    ]

    origins = _compute_tree_link_origins(art)
    for lnk in art.links:
        ltok = _usd_token(lnk.name)
        lx, ly, lz = (round(v, 5) for v in origins.get(lnk.name, (0.0, 0.0, 0.0)))
        cx, cy, cz = (round(v, 5) for v in lnk.com_xyz_m)
        ixx, iyy, izz = (round(v, 7) for v in lnk.inertia_diag_kg_m2)
        col = lnk.collider
        r, g, b = (round(v, 4) for v in col.color_rgb)
        lines.extend(
            [
                f'{indent}    def Xform "{ltok}" (',
                f'{indent}        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
                f"{indent}    )",
                f"{indent}    {{",
                f"{indent}        bool physics:rigidBodyEnabled = true",
                f"{indent}        float physics:mass = {round(lnk.mass_kg, 5)}",
                f"{indent}        point3f physics:centerOfMass = ({cx}, {cy}, {cz})",
                f"{indent}        float3 physics:diagonalInertia = ({ixx}, {iyy}, {izz})",
                f"{indent}        double3 xformOp:translate = ({lx}, {ly}, {lz})",
                f'{indent}        uniform token[] xformOpOrder = ["xformOp:translate"]',
            ]
        )
        if col.shape == "box":
            sx, sy, sz = (round(v, 5) for v in col.dimensions_m)
            lines.extend(
                [
                    f'{indent}        def Cube "Collider" (',
                    f'{indent}            prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    f"{indent}        )",
                    f"{indent}        {{",
                    f"{indent}            double size = 1.0",
                    f"{indent}            float3 xformOp:scale = ({sx}, {sy}, {sz})",
                    f'{indent}            uniform token[] xformOpOrder = ["xformOp:scale"]',
                    f"{indent}            color3f[] primvars:displayColor = [({r}, {g}, {b})]",
                    f"{indent}        }}",
                ]
            )
        elif col.shape == "cylinder":
            rad, length = (round(col.dimensions_m[0], 5), round(col.dimensions_m[1], 5))
            lines.extend(
                [
                    f'{indent}        def Cylinder "Collider" (',
                    f'{indent}            prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    f"{indent}        )",
                    f"{indent}        {{",
                    f"{indent}            double radius = {rad}",
                    f"{indent}            double height = {length}",
                    f'{indent}            uniform token axis = "Z"',
                    f"{indent}            color3f[] primvars:displayColor = [({r}, {g}, {b})]",
                    f"{indent}        }}",
                ]
            )
        else:
            rad = round(col.dimensions_m[0], 5)
            lines.extend(
                [
                    f'{indent}        def Sphere "Collider" (',
                    f'{indent}            prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    f"{indent}        )",
                    f"{indent}        {{",
                    f"{indent}            double radius = {rad}",
                    f"{indent}            color3f[] primvars:displayColor = [({r}, {g}, {b})]",
                    f"{indent}        }}",
                ]
            )
        lines.append(f"{indent}    }}")

    lines.append(f'{indent}    def Scope "Joints"')
    lines.append(f"{indent}    {{")
    for j in art.joints:
        jtok = _usd_token(j.name)
        ptok = _usd_token(j.parent_link)
        ctok = _usd_token(j.child_link)
        axis_tok = _axis_token_and_sign(j.axis_xyz)
        ox, oy, oz = (round(v, 5) for v in j.origin_xyz_m)
        if j.joint_type == "fixed":
            lines.extend(
                [
                    f'{indent}        def PhysicsFixedJoint "{jtok}"',
                    f"{indent}        {{",
                    f"{indent}            rel physics:body0 = <{art_path}/{ptok}>",
                    f"{indent}            rel physics:body1 = <{art_path}/{ctok}>",
                    f"{indent}            point3f physics:localPos0 = ({ox}, {oy}, {oz})",
                    f"{indent}            point3f physics:localPos1 = (0, 0, 0)",
                    f"{indent}        }}",
                ]
            )
        elif j.joint_type == "revolute":
            low_deg = round(math.degrees(j.lower_limit), 4)
            high_deg = round(math.degrees(j.upper_limit), 4)
            home_deg = round(math.degrees(j.home_position), 4)
            lines.extend(
                [
                    f'{indent}        def PhysicsRevoluteJoint "{jtok}" (',
                    f'{indent}            prepend apiSchemas = ["PhysicsDriveAPI:angular"]',
                    f"{indent}        )",
                    f"{indent}        {{",
                    f'{indent}            uniform token physics:axis = "{axis_tok}"',
                    f"{indent}            rel physics:body0 = <{art_path}/{ptok}>",
                    f"{indent}            rel physics:body1 = <{art_path}/{ctok}>",
                    f"{indent}            point3f physics:localPos0 = ({ox}, {oy}, {oz})",
                    f"{indent}            point3f physics:localPos1 = (0, 0, 0)",
                    f"{indent}            float physics:lowerLimit = {low_deg}",
                    f"{indent}            float physics:upperLimit = {high_deg}",
                    f'{indent}            uniform token drive:angular:physics:type = "force"',
                    f"{indent}            float drive:angular:physics:stiffness = {round(j.drive_stiffness, 4)}",
                    f"{indent}            float drive:angular:physics:damping = {round(j.drive_damping, 4)}",
                    f"{indent}            float drive:angular:physics:maxForce = {round(j.max_effort, 4)}",
                    f"{indent}            float drive:angular:physics:targetPosition = {home_deg}",
                    f"{indent}        }}",
                ]
            )
        else:
            lines.extend(
                [
                    f'{indent}        def PhysicsPrismaticJoint "{jtok}" (',
                    f'{indent}            prepend apiSchemas = ["PhysicsDriveAPI:linear"]',
                    f"{indent}        )",
                    f"{indent}        {{",
                    f'{indent}            uniform token physics:axis = "{axis_tok}"',
                    f"{indent}            rel physics:body0 = <{art_path}/{ptok}>",
                    f"{indent}            rel physics:body1 = <{art_path}/{ctok}>",
                    f"{indent}            point3f physics:localPos0 = ({ox}, {oy}, {oz})",
                    f"{indent}            point3f physics:localPos1 = (0, 0, 0)",
                    f"{indent}            float physics:lowerLimit = {round(j.lower_limit, 5)}",
                    f"{indent}            float physics:upperLimit = {round(j.upper_limit, 5)}",
                    f'{indent}            uniform token drive:linear:physics:type = "force"',
                    f"{indent}            float drive:linear:physics:stiffness = {round(j.drive_stiffness, 4)}",
                    f"{indent}            float drive:linear:physics:damping = {round(j.drive_damping, 4)}",
                    f"{indent}            float drive:linear:physics:maxForce = {round(j.max_effort, 4)}",
                    f"{indent}            float drive:linear:physics:targetPosition = {round(j.home_position, 5)}",
                    f"{indent}        }}",
                ]
            )
    lines.append(f"{indent}    }}")

    lines.append(f'{indent}    def Scope "Sensors"')
    lines.append(f"{indent}    {{")
    for s in art.sensors:
        stok = _usd_token(s.name)
        ptok = _usd_token(s.parent_link)
        sx, sy, sz = (round(v, 5) for v in s.local_xyz_m)
        qw, qx, qy, qz = (round(v, 6) for v in s.local_quat_wxyz)
        prim_type = "Camera" if s.sensor_type == "rgbd_camera" else "Xform"
        lines.extend(
            [
                f'{indent}        def {prim_type} "{stok}"',
                f"{indent}        {{",
                f'{indent}            custom string isaac:sensorType = "{s.sensor_type}"',
                f"{indent}            custom float isaac:rateHz = {round(s.rate_hz, 2)}",
                f"{indent}            rel isaac:parentLink = <{art_path}/{ptok}>",
                f"{indent}            double3 xformOp:translate = ({sx}, {sy}, {sz})",
                f"{indent}            quatf xformOp:orient = ({qw}, {qx}, {qy}, {qz})",
                f'{indent}            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            ]
        )
        if s.sensor_type == "rgbd_camera":
            lines.extend(
                [
                    f"{indent}            float focalLength = 18.0",
                    f"{indent}            float2 clippingRange = ({round(s.range_limits_m[0], 4)}, {round(s.range_limits_m[1], 4)})",
                    f"{indent}            custom int2 isaac:resolutionWH = ({s.resolution_wh[0]}, {s.resolution_wh[1]})",
                ]
            )
        lines.append(f"{indent}        }}")
    lines.append(f"{indent}    }}")
    lines.append(f"{indent}}}")
    return lines


def compile_workcell_articulations_to_usda(
    articulations: Sequence[ArticulationSpec],
    *,
    stage_doc: str = "Lab-Rehearsal Microduck & Workcell Physics Articulations",
) -> str:
    """Compile Microduck + workcell station articulations into valid ``#usda 1.0`` ASCII."""
    preflight = validate_workcell_articulations(articulations)
    if not preflight.passed:
        formatted = "; ".join(f"{iss.articulation}:{iss.code} ({iss.component})" for iss in preflight.issues)
        raise ValueError(f"Articulation preflight failed: {formatted}")

    lines: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        f'    doc = "{stage_doc}"',
        f"    metersPerUnit = {USD_METERS_PER_UNIT}",
        f'    upAxis = "{USD_UP_AXIS}"',
        ")",
        "",
        'def Xform "World"',
        "{",
        '    def PhysicsScene "PhysicsScene"',
        "    {",
        "        vector3f physics:gravityDirection = (0, 0, -1)",
        f"        float physics:gravityMagnitude = {GRAVITY_M_S2}",
        "    }",
        '    def Scope "Robots"',
        "    {",
    ]
    for art in articulations:
        lines.extend(_emit_articulation_usda_lines(art, "/World/Robots", indent="        "))
    lines.extend(["    }", "}"])
    return "\n".join(lines) + "\n"


def inspect_usda_stage_structure(usda_text: str) -> dict[str, Any]:
    """Verify structural integrity of an emitted ``#usda 1.0`` ASCII stage."""
    has_header = usda_text.startswith("#usda 1.0")
    open_braces = usda_text.count("{")
    close_braces = usda_text.count("}")
    open_parens = usda_text.count("(")
    close_parens = usda_text.count(")")
    prim_defs = re.findall(r'\bdef\s+([A-Za-z0-9_]+)\s+"([^"]+)"', usda_text)
    semantic_labels = re.findall(r'semantics:labels:class\s*=\s*\["([^"]+)"\]', usda_text)
    articulation_roots = re.findall(r'"PhysicsArticulationRootAPI"', usda_text)
    return {
        "valid_header": has_header,
        "balanced_braces": (open_braces == close_braces and open_braces > 0),
        "balanced_parens": (open_parens == close_parens and open_parens > 0),
        "prim_count": len(prim_defs),
        "prim_types": sorted({ptype for ptype, _ in prim_defs}),
        "articulation_root_count": len(articulation_roots),
        "semantic_classes": sorted(set(semantic_labels)),
    }


# ---------------------------------------------------------------------------
# Step 2: SimReady Workcell Assets, Domain Randomization, and Scene Stage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimReadyAssetInstance:
    """Single placed SimReady asset with UsdPhysics, PBR material, and SemanticsAPI tags."""

    prim_name: str
    asset_id: str
    semantic_class: str
    shape: Literal["box", "cylinder"]
    dimensions_m: tuple[float, ...]
    pose_xyz_m: tuple[float, float, float]
    yaw_rad: float
    mass_kg: float
    static_friction: float
    dynamic_friction: float
    restitution: float
    kinematic_only: bool
    color_rgb: tuple[float, float, float]
    roughness: float = 0.45
    metallic: float = 0.05
    drift_vel_xy_m_s: tuple[float, float] = (0.0, 0.0)
    fill_fraction: float = 0.0
    sealed: bool = True


@dataclass(frozen=True)
class DomainRandomizationSpec:
    """Immutable domain-randomization bounds across ``N`` virtual workcell worlds."""

    base_seed: int = 20261216
    num_mobile_obstacles_range: tuple[int, int] = (1, 3)
    num_wet_floor_patches_range: tuple[int, int] = (1, 2)
    dry_floor_mu_dynamic_range: tuple[float, float] = (0.70, 0.84)
    wet_patch_mu_dynamic_range: tuple[float, float] = (0.07, 0.12)
    vial_fill_fraction_range: tuple[float, float] = (0.78, 0.86)
    vial_payload_vol_ml: float = 22.0
    ambient_temp_c_range: tuple[float, float] = (21.0, 26.0)
    lighting_lux_range: tuple[float, float] = (380.0, 920.0)
    camera_extrinsic_jitter_m: float = 0.005
    camera_pitch_jitter_deg: float = 0.9
    quench_deadline_s: float = 13.5


@dataclass(frozen=True)
class SimReadyWorkcellWorld:
    """One deterministic domain-randomized virtual workcell world instance."""

    world_id: str
    world_index: int
    world_seed: int
    ambient_temp_c: float
    lighting_lux: float
    dry_floor_mu_dynamic: float
    vial_fill_fraction: float
    camera_jitter_xyz_m: tuple[float, float, float]
    camera_pitch_jitter_deg: float
    quench_deadline_s: float
    station_waypoints_xy_m: Mapping[str, tuple[float, float]]
    assets: tuple[SimReadyAssetInstance, ...]


def sample_simready_workcell_world(
    world_index: int,
    dr_spec: DomainRandomizationSpec = DomainRandomizationSpec(),
    *,
    vial_sealed: bool = False,
) -> SimReadyWorkcellWorld:
    """Sample a reproducible domain-randomized SimReady wet-lab workcell world."""
    world_seed = int(dr_spec.base_seed) + int(world_index) * 7919
    rng = random.Random(world_seed)

    ambient_temp_c = round(rng.uniform(*dr_spec.ambient_temp_c_range), 3)
    lighting_lux = round(rng.uniform(*dr_spec.lighting_lux_range), 2)
    dry_mu_d = round(rng.uniform(*dr_spec.dry_floor_mu_dynamic_range), 4)
    dry_mu_s = round(min(0.98, dry_mu_d + 0.10), 4)
    fill_frac = round(rng.uniform(*dr_spec.vial_fill_fraction_range), 4)
    cam_jitter = (
        round(rng.uniform(-dr_spec.camera_extrinsic_jitter_m, dr_spec.camera_extrinsic_jitter_m), 5),
        round(rng.uniform(-dr_spec.camera_extrinsic_jitter_m, dr_spec.camera_extrinsic_jitter_m), 5),
        round(rng.uniform(-dr_spec.camera_extrinsic_jitter_m, dr_spec.camera_extrinsic_jitter_m), 5),
    )
    pitch_jitter = round(rng.uniform(-dr_spec.camera_pitch_jitter_deg, dr_spec.camera_pitch_jitter_deg), 4)

    station_waypoints: dict[str, tuple[float, float]] = {
        "Station_Prep_Deck": (0.0, 0.0),
        "Station_Thermal_Quench": (2.20, 0.65),
        "Station_Centrifuge_Quench": (2.40, -0.75),
    }

    plate_geom = LABWARE_GEOMETRIES["corning_96_wellplate_360ul_flat"]
    res_geom = LABWARE_GEOMETRIES["nest_12_reservoir_15ml"]
    plate_dims_m = (
        round(plate_geom.x_dim / 1000.0, 5),
        round(plate_geom.y_dim / 1000.0, 5),
        round(plate_geom.z_dim / 1000.0, 5),
    )
    res_dims_m = (
        round(res_geom.x_dim / 1000.0, 5),
        round(res_geom.y_dim / 1000.0, 5),
        round(res_geom.z_dim / 1000.0, 5),
    )

    assets: list[SimReadyAssetInstance] = [
        SimReadyAssetInstance(
            prim_name="LabFloor",
            asset_id="simready_antislip_epoxy_floor",
            semantic_class="lab_floor",
            shape="box",
            dimensions_m=(4.80, 3.60, 0.04),
            pose_xyz_m=(1.20, 0.0, -0.02),
            yaw_rad=0.0,
            mass_kg=0.0,
            static_friction=dry_mu_s,
            dynamic_friction=dry_mu_d,
            restitution=0.05,
            kinematic_only=True,
            color_rgb=(0.74, 0.77, 0.80),
            roughness=0.62,
        ),
        SimReadyAssetInstance(
            prim_name="PrepAssayPlate96",
            asset_id="corning_96_wellplate_360ul_flat",
            semantic_class="microplate",
            shape="box",
            dimensions_m=plate_dims_m,
            pose_xyz_m=(-0.28, 0.08, 0.76),
            yaw_rad=round(rng.uniform(-0.04, 0.04), 4),
            mass_kg=0.068,
            static_friction=0.58,
            dynamic_friction=0.48,
            restitution=0.08,
            kinematic_only=False,
            color_rgb=(0.91, 0.94, 0.98),
            roughness=0.22,
            fill_fraction=0.33,
            sealed=vial_sealed,
        ),
        SimReadyAssetInstance(
            prim_name="ReagentReservoir12Col",
            asset_id="nest_12_reservoir_15ml",
            semantic_class="reagent_reservoir",
            shape="box",
            dimensions_m=res_dims_m,
            pose_xyz_m=(-0.28, -0.10, 0.77),
            yaw_rad=0.0,
            mass_kg=0.145,
            static_friction=0.60,
            dynamic_friction=0.50,
            restitution=0.06,
            kinematic_only=False,
            color_rgb=(0.82, 0.90, 0.96),
            roughness=0.28,
            fill_fraction=0.65,
            sealed=True,
        ),
        SimReadyAssetInstance(
            prim_name="ThermalCyclerQuenchUnit",
            asset_id="simready_thermocycler_quench_v2",
            semantic_class="thermal_cycler",
            shape="box",
            dimensions_m=(0.26, 0.22, 0.24),
            pose_xyz_m=(2.55, 0.65, 0.54),
            yaw_rad=math.pi,
            mass_kg=13.25,
            static_friction=0.75,
            dynamic_friction=0.65,
            restitution=0.04,
            kinematic_only=True,
            color_rgb=(0.22, 0.48, 0.76),
            roughness=0.35,
            metallic=0.25,
        ),
        SimReadyAssetInstance(
            prim_name="RefrigeratedCentrifugeUnit",
            asset_id="simready_refrigerated_centrifuge_4c",
            semantic_class="centrifuge",
            shape="box",
            dimensions_m=(0.38, 0.42, 0.32),
            pose_xyz_m=(2.75, -0.75, 0.56),
            yaw_rad=math.pi,
            mass_kg=30.45,
            static_friction=0.78,
            dynamic_friction=0.68,
            restitution=0.04,
            kinematic_only=True,
            color_rgb=(0.84, 0.87, 0.91),
            roughness=0.32,
            metallic=0.30,
        ),
    ]

    # 4 sample vials carried/staged for Microduck courier transport
    vial_liquid_kg = round((dr_spec.vial_payload_vol_ml * fill_frac) * 0.001, 5)
    for v_idx in range(4):
        vx = 0.16 + 0.032 * (v_idx // 2)
        vy = -0.025 + 0.050 * (v_idx % 2)
        assets.append(
            SimReadyAssetInstance(
                prim_name=f"CourierSampleVial_{v_idx + 1}",
                asset_id="simready_wide_mouth_assay_vial_25ml",
                semantic_class="sample_vial",
                shape="cylinder",
                dimensions_m=(0.0145, 0.042),
                pose_xyz_m=(round(vx, 4), round(vy, 4), 0.36),
                yaw_rad=0.0,
                mass_kg=round(0.014 + vial_liquid_kg, 5),
                static_friction=0.52,
                dynamic_friction=0.44,
                restitution=0.06,
                kinematic_only=False,
                color_rgb=(0.28, 0.78, 0.62) if vial_sealed else (0.94, 0.48, 0.24),
                roughness=0.14,
                fill_fraction=fill_frac,
                sealed=vial_sealed,
            )
        )

    # Mobile corridor obstacles: first obstacle sits near the direct Prep->Quench line of sight
    # while leaving an OSHA-compliant >= 0.68 m clear bypass aisle on at least one side.
    n_obs = rng.randint(*dr_spec.num_mobile_obstacles_range)
    t_primary = rng.uniform(0.42, 0.64)
    line_x = 2.20 * t_primary
    line_y = 0.65 * t_primary + rng.uniform(-0.08, 0.08)
    assets.append(
        SimReadyAssetInstance(
            prim_name="MobileObstacle_1",
            asset_id="simready_mobile_reagent_cart",
            semantic_class="mobile_obstacle",
            shape="box",
            dimensions_m=(0.36, 0.34, 0.68),
            pose_xyz_m=(round(line_x, 4), round(line_y, 4), 0.34),
            yaw_rad=round(rng.uniform(-0.35, 0.35), 4),
            mass_kg=14.5,
            static_friction=0.62,
            dynamic_friction=0.52,
            restitution=0.08,
            kinematic_only=True,
            color_rgb=(0.92, 0.56, 0.16),
            roughness=0.38,
            drift_vel_xy_m_s=(round(rng.uniform(-0.015, 0.015), 4), round(rng.uniform(-0.015, 0.015), 4)),
        )
    )

    candidate_zones = (
        (1.65, -0.32),
        (0.85, -0.58),
        (1.95, -0.05),
    )
    for extra_i in range(1, n_obs):
        zx, zy = candidate_zones[(world_index + extra_i) % len(candidate_zones)]
        ox = round(zx + rng.uniform(-0.10, 0.10), 4)
        oy = round(zy + rng.uniform(-0.08, 0.08), 4)
        assets.append(
            SimReadyAssetInstance(
                prim_name=f"MobileObstacle_{extra_i + 1}",
                asset_id="simready_safety_hazard_cone",
                semantic_class="mobile_obstacle",
                shape="cylinder",
                dimensions_m=(0.14, 0.48),
                pose_xyz_m=(ox, oy, 0.24),
                yaw_rad=0.0,
                mass_kg=1.8,
                static_friction=0.66,
                dynamic_friction=0.56,
                restitution=0.10,
                kinematic_only=True,
                color_rgb=(0.96, 0.36, 0.12),
                roughness=0.44,
            )
        )

    # Wet-floor low-friction patches along corridor segments (avoiding station dock pads)
    n_wet = rng.randint(*dr_spec.num_wet_floor_patches_range)
    t_wet1 = rng.uniform(0.22, 0.34)
    wet1_x = round(2.20 * t_wet1, 4)
    wet1_y = round(0.65 * t_wet1 + rng.uniform(-0.05, 0.05), 4)
    wet_mu_d1 = round(rng.uniform(*dr_spec.wet_patch_mu_dynamic_range), 4)
    assets.append(
        SimReadyAssetInstance(
            prim_name="WetFloorPatch_1",
            asset_id="simready_wet_floor_low_friction_patch",
            semantic_class="wet_floor_patch",
            shape="cylinder",
            dimensions_m=(round(rng.uniform(0.22, 0.27), 4), 0.004),
            pose_xyz_m=(wet1_x, wet1_y, 0.002),
            yaw_rad=0.0,
            mass_kg=0.0,
            static_friction=round(wet_mu_d1 + 0.03, 4),
            dynamic_friction=wet_mu_d1,
            restitution=0.02,
            kinematic_only=True,
            color_rgb=(0.18, 0.58, 0.88),
            roughness=0.05,
        )
    )
    if n_wet >= 2:
        wet_mu_d2 = round(rng.uniform(*dr_spec.wet_patch_mu_dynamic_range), 4)
        assets.append(
            SimReadyAssetInstance(
                prim_name="WetFloorPatch_2",
                asset_id="simready_wet_floor_low_friction_patch",
                semantic_class="wet_floor_patch",
                shape="cylinder",
                dimensions_m=(0.23, 0.004),
                pose_xyz_m=(round(2.30 + rng.uniform(-0.06, 0.06), 4), round(-0.08 + rng.uniform(-0.08, 0.08), 4), 0.002),
                yaw_rad=0.0,
                mass_kg=0.0,
                static_friction=round(wet_mu_d2 + 0.03, 4),
                dynamic_friction=wet_mu_d2,
                restitution=0.02,
                kinematic_only=True,
                color_rgb=(0.18, 0.58, 0.88),
                roughness=0.05,
            )
        )

    return SimReadyWorkcellWorld(
        world_id=f"simready_world_{world_index:03d}",
        world_index=int(world_index),
        world_seed=world_seed,
        ambient_temp_c=ambient_temp_c,
        lighting_lux=lighting_lux,
        dry_floor_mu_dynamic=dry_mu_d,
        vial_fill_fraction=fill_frac,
        camera_jitter_xyz_m=cam_jitter,
        camera_pitch_jitter_deg=pitch_jitter,
        quench_deadline_s=dr_spec.quench_deadline_s,
        station_waypoints_xy_m=station_waypoints,
        assets=tuple(assets),
    )


def compile_simready_world_to_usda(
    world: SimReadyWorkcellWorld,
    articulations: Sequence[ArticulationSpec] | None = None,
) -> str:
    """Emit a full ``#usda 1.0`` SimReady virtual workcell scene with Physics + SemanticsAPI."""
    active_arts = tuple(articulations) if articulations is not None else build_default_workcell_articulations()
    preflight = validate_workcell_articulations(active_arts)
    if not preflight.passed:
        raise ValueError("Cannot compile SimReady world with invalid articulations.")

    lines: list[str] = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "World"',
        f'    doc = "SimReady Domain-Randomized Workcell Stage ({world.world_id}, seed={world.world_seed})"',
        f"    metersPerUnit = {USD_METERS_PER_UNIT}",
        f'    upAxis = "{USD_UP_AXIS}"',
        ")",
        "",
        'def Xform "World"',
        "{",
        f"    custom int isaac:worldSeed = {world.world_seed}",
        f"    custom float isaac:ambientTempC = {world.ambient_temp_c}",
        '    def PhysicsScene "PhysicsScene"',
        "    {",
        "        vector3f physics:gravityDirection = (0, 0, -1)",
        f"        float physics:gravityMagnitude = {GRAVITY_M_S2}",
        "    }",
        '    def DistantLight "LabOverheadLight"',
        "    {",
        f"        float inputs:intensity = {world.lighting_lux}",
        "        color3f inputs:color = (0.98, 0.99, 1.0)",
        "    }",
        '    def Scope "Looks"',
        "    {",
    ]

    for asset in world.assets:
        mat_tok = f"Mat_{_usd_token(asset.prim_name)}"
        r, g, b = (round(v, 4) for v in asset.color_rgb)
        lines.extend(
            [
                f'        def Material "{mat_tok}" (',
                '            prepend apiSchemas = ["PhysicsMaterialAPI"]',
                "        )",
                "        {",
                f"            float physics:staticFriction = {asset.static_friction}",
                f"            float physics:dynamicFriction = {asset.dynamic_friction}",
                f"            float physics:restitution = {asset.restitution}",
                f'            token outputs:surface.connect = </World/Looks/{mat_tok}/PBRShader.outputs:surface>',
                '            def Shader "PBRShader"',
                "            {",
                '                uniform token info:id = "UsdPreviewSurface"',
                f"                color3f inputs:diffuseColor = ({r}, {g}, {b})",
                f"                float inputs:roughness = {asset.roughness}",
                f"                float inputs:metallic = {asset.metallic}",
                "                token outputs:surface",
                "            }",
                "        }",
            ]
        )
    lines.append("    }")

    lines.append('    def Scope "SimReadyAssets"')
    lines.append("    {")
    for asset in world.assets:
        ptok = _usd_token(asset.prim_name)
        mat_tok = f"Mat_{ptok}"
        px, py, pz = (round(v, 5) for v in asset.pose_xyz_m)
        yaw_deg = round(math.degrees(asset.yaw_rad), 4)
        schemas = ['"PhysicsCollisionAPI"', '"MaterialBindingAPI"', '"SemanticsAPI:class"']
        if not asset.kinematic_only and asset.mass_kg > 0.0:
            schemas = ['"PhysicsRigidBodyAPI"', '"PhysicsMassAPI"'] + schemas
        schema_str = ", ".join(schemas)
        geom_type = "Cube" if asset.shape == "box" else "Cylinder"
        lines.extend(
            [
                f'        def {geom_type} "{ptok}" (',
                f"            prepend apiSchemas = [{schema_str}]",
                "        )",
                "        {",
                f'            custom string isaac:assetId = "{asset.asset_id}"',
                f"            custom bool isaac:sealed = {'true' if asset.sealed else 'false'}",
                f"            custom float isaac:fillFraction = {asset.fill_fraction}",
                f'            uniform token[] semantics:labels:class = ["{asset.semantic_class}"]',
                '            uniform token semantics:type:class = "class"',
                f"            rel material:binding = </World/Looks/{mat_tok}>",
                f"            rel material:binding:physics = </World/Looks/{mat_tok}>",
                f"            double3 xformOp:translate = ({px}, {py}, {pz})",
                f"            float xformOp:rotateZ = {yaw_deg}",
            ]
        )
        if not asset.kinematic_only and asset.mass_kg > 0.0:
            lines.append("            bool physics:rigidBodyEnabled = true")
            lines.append(f"            float physics:mass = {asset.mass_kg}")
        if asset.shape == "box":
            sx, sy, sz = (round(v, 5) for v in asset.dimensions_m)
            lines.extend(
                [
                    "            double size = 1.0",
                    f"            float3 xformOp:scale = ({sx}, {sy}, {sz})",
                    '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ", "xformOp:scale"]',
                ]
            )
        else:
            rad, hgt = (round(asset.dimensions_m[0], 5), round(asset.dimensions_m[1], 5))
            lines.extend(
                [
                    f"            double radius = {rad}",
                    f"            double height = {hgt}",
                    '            uniform token axis = "Z"',
                    '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]',
                ]
            )
        lines.append("        }")
    lines.append("    }")

    lines.append('    def Scope "Robots"')
    lines.append("    {")
    for art in active_arts:
        lines.extend(_emit_articulation_usda_lines(art, "/World/Robots", indent="        "))
    lines.extend(["    }", "}"])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Step 3: Full Protocol + Microduck SIL Engine & Replicator Synthetic Export
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CourierTransferLeg:
    """Inter-station Microduck sample transport leg within a workcell protocol."""

    leg_id: str
    origin_station: str
    target_station: str
    deadline_s: float
    is_thermal_quench: bool = True
    solvent: str = "buffer"


@dataclass(frozen=True)
class WorkcellProtocolCandidate:
    """Coupled liquid-handling deck protocol + Microduck courier mission candidate."""

    protocol_id: str
    deck_steps: tuple[Mapping[str, Any], ...]
    deck_spec: DeckSpec = DEFAULT_DECK_SPEC
    courier_legs: tuple[CourierTransferLeg, ...] = (
        CourierTransferLeg(
            leg_id="leg_1_thermal_quench",
            origin_station="Station_Prep_Deck",
            target_station="Station_Thermal_Quench",
            deadline_s=13.5,
            is_thermal_quench=True,
            solvent="buffer",
        ),
        CourierTransferLeg(
            leg_id="leg_2_centrifuge_handoff",
            origin_station="Station_Thermal_Quench",
            target_station="Station_Centrifuge_Quench",
            deadline_s=16.0,
            is_thermal_quench=False,
            solvent="buffer",
        ),
    )
    vial_sealed: bool = False
    route_strategy: Literal["naive_reactive", "route_replan"] = "naive_reactive"
    cruise_speed_m_s: float = 0.36


def build_default_unrepaired_workcell_candidate(
    *,
    quench_deadline_s: float = 13.5,
) -> WorkcellProtocolCandidate:
    """Construct a realistic candidate protocol with heated activation + courier quench transfer.

    Left unrepaired, this candidate prepares an assay dilution in ``plate:A1..B1``, runs a
    heated 65 C enzymatic activation step without sealing ``plate:A1`` or locking the
    Microduck courier vial caps, and dispatches Microduck via greedy ``naive_reactive``
    navigation toward ``Station_Thermal_Quench`` and ``Station_Centrifuge_Quench``.
    """
    steps: tuple[dict[str, Any], ...] = (
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:1", "vol": 100},
        {"op": "dispense", "loc": "plate:B1", "vol": 100},
        {"op": "drop_tip"},
        {"op": "pick_up_tip"},
        {"op": "aspirate", "loc": "res:2", "vol": 200},
        {"op": "dispense", "loc": "plate:A1", "vol": 200},
        {"op": "aspirate", "loc": "plate:A1", "vol": 100},
        {"op": "dispense", "loc": "plate:B1", "vol": 100},
        {"op": "mix", "loc": "plate:B1", "vol": 100, "reps": 3},
        {"op": "drop_tip"},
        {"op": "incubate", "loc": "plate:A1", "temp_c": 85.0, "duration_s": 120},
    )
    return WorkcellProtocolCandidate(
        protocol_id="candidate_heated_assay_quench_v1",
        deck_steps=steps,
        deck_spec=DEFAULT_DECK_SPEC,
        courier_legs=(
            CourierTransferLeg(
                leg_id="leg_1_thermal_quench",
                origin_station="Station_Prep_Deck",
                target_station="Station_Thermal_Quench",
                deadline_s=quench_deadline_s,
                is_thermal_quench=True,
                solvent="buffer",
            ),
            CourierTransferLeg(
                leg_id="leg_2_centrifuge_handoff",
                origin_station="Station_Thermal_Quench",
                target_station="Station_Centrifuge_Quench",
                deadline_s=16.0,
                is_thermal_quench=False,
                solvent="buffer",
            ),
        ),
        vial_sealed=False,
        route_strategy="naive_reactive",
        cruise_speed_m_s=0.36,
    )


def apply_sil_policy_mode(
    candidate: WorkcellProtocolCandidate,
    mode: PolicyMode,
) -> WorkcellProtocolCandidate:
    """Transform a candidate protocol under ``unrepaired`` or ``auto_seal`` / ``route_replan``."""
    enable_seal = mode in ("auto_seal_only", "auto_seal_plus_route_replan")
    enable_replan = mode in ("route_replan_only", "auto_seal_plus_route_replan")

    patched_steps: list[dict[str, Any]] = []
    sealed_locs: set[str] = set(candidate.deck_spec.sealed_locs)
    for raw_step in candidate.deck_steps:
        step = dict(raw_step)
        if step.get("op") == "seal" and isinstance(step.get("loc"), str):
            sealed_locs.add(str(step["loc"]))
        if (
            enable_seal
            and step.get("op") == "incubate"
            and float(step.get("temp_c", 20.0)) > 37.0
            and isinstance(step.get("loc"), str)
        ):
            loc = str(step["loc"])
            plate_prefix = loc.split(":", 1)[0]
            if loc not in sealed_locs and plate_prefix not in sealed_locs:
                patched_steps.append({"op": "seal", "loc": loc})
                sealed_locs.add(loc)
        patched_steps.append(step)

    return replace(
        candidate,
        protocol_id=f"{candidate.protocol_id}__{mode}",
        deck_steps=tuple(patched_steps),
        vial_sealed=(candidate.vial_sealed or enable_seal),
        route_strategy=("route_replan" if enable_replan else "naive_reactive"),
        cruise_speed_m_s=(0.38 if enable_replan else candidate.cruise_speed_m_s),
    )


def _obstacle_radius_m(asset: SimReadyAssetInstance) -> float:
    if asset.shape == "cylinder":
        return float(asset.dimensions_m[0])
    return 0.5 * math.hypot(float(asset.dimensions_m[0]), float(asset.dimensions_m[1]))


def _plan_astar_hazard_aware_waypoints(
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    world: SimReadyWorkcellWorld,
    *,
    robot_clearance_m: float = 0.27,
    grid_res_m: float = 0.10,
) -> list[tuple[float, float]]:
    """Plan a 2D collision-free, wet-floor-avoiding waypoint path over the SimReady world."""
    x_min, x_max = -0.30, 2.70
    y_min, y_max = -1.25, 1.25
    nx = round((x_max - x_min) / grid_res_m) + 1
    ny = round((y_max - y_min) / grid_res_m) + 1

    def to_idx(pt: tuple[float, float]) -> tuple[int, int]:
        ix = min(nx - 1, max(0, round((pt[0] - x_min) / grid_res_m)))
        iy = min(ny - 1, max(0, round((pt[1] - y_min) / grid_res_m)))
        return (ix, iy)

    def to_xy(ix: int, iy: int) -> tuple[float, float]:
        return (round(x_min + ix * grid_res_m, 4), round(y_min + iy * grid_res_m, 4))

    obstacles = [
        (a.pose_xyz_m[0], a.pose_xyz_m[1], _obstacle_radius_m(a) + robot_clearance_m)
        for a in world.assets
        if a.semantic_class == "mobile_obstacle"
    ]
    wet_patches = [
        (a.pose_xyz_m[0], a.pose_xyz_m[1], float(a.dimensions_m[0]) + 0.15)
        for a in world.assets
        if a.semantic_class == "wet_floor_patch"
    ]

    s_idx = to_idx(start_xy)
    g_idx = to_idx(goal_xy)

    def is_blocked(ix: int, iy: int) -> bool:
        if (ix, iy) in (s_idx, g_idx):
            return False
        px, py = to_xy(ix, iy)
        for ox, oy, rad in obstacles:
            if math.hypot(px - ox, py - oy) < rad:
                return True
        return False

    def wet_penalty(ix: int, iy: int) -> float:
        px, py = to_xy(ix, iy)
        pen = 0.0
        for wx, wy, wrad in wet_patches:
            if math.hypot(px - wx, py - wy) <= wrad:
                pen += 22.0
        return pen

    neighbors = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (-1, -1, math.sqrt(2.0)),
    )

    g_cost: dict[tuple[int, int], float] = {s_idx: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, tuple[int, int]]] = [(0.0, s_idx)]

    while pq:
        _, cur = heapq.heappop(pq)
        if cur == g_idx:
            break
        cx, cy = cur
        for dx, dy, step_len in neighbors:
            nb = (cx + dx, cy + dy)
            if not (0 <= nb[0] < nx and 0 <= nb[1] < ny):
                continue
            if is_blocked(nb[0], nb[1]):
                continue
            move_cost = step_len * grid_res_m * (1.0 + wet_penalty(nb[0], nb[1]))
            cand_g = g_cost[cur] + move_cost
            if cand_g + 1e-9 < g_cost.get(nb, float("inf")):
                g_cost[nb] = cand_g
                came_from[nb] = cur
                hx = math.hypot((nb[0] - g_idx[0]) * grid_res_m, (nb[1] - g_idx[1]) * grid_res_m)
                heapq.heappush(pq, (cand_g + hx, nb))

    if g_idx not in came_from and g_idx != s_idx:
        return [start_xy, goal_xy]

    raw_cells: list[tuple[int, int]] = [g_idx]
    cur = g_idx
    while cur != s_idx:
        cur = came_from[cur]
        raw_cells.append(cur)
    raw_cells.reverse()

    pts = [start_xy] + [to_xy(ix, iy) for ix, iy in raw_cells[1:-1]] + [goal_xy]
    if len(pts) <= 2:
        return pts

    # Collinear waypoint pruning for smooth velocity profiles
    pruned: list[tuple[float, float]] = [pts[0]]
    for idx in range(1, len(pts) - 1):
        p0 = pruned[-1]
        p1 = pts[idx]
        p2 = pts[idx + 1]
        v1 = (p1[0] - p0[0], p1[1] - p0[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        cross = abs(v1[0] * v2[1] - v1[1] * v2[0])
        if cross > 1e-4:
            pruned.append(p1)
    pruned.append(pts[-1])
    return pruned


def _exact_damped_oscillator_step(
    eta: float,
    eta_dot: float,
    omega_n: float,
    zeta: float,
    forcing_accel: float,
    dt: float,
) -> tuple[float, float]:
    """Exact state-transition update for ``eta_ddot + 2*zeta*wn*eta_dot + wn^2*eta = u``."""
    if omega_n <= 1e-9 or dt <= 0.0:
        return (eta, eta_dot)
    eta_eq = forcing_accel / (omega_n * omega_n)
    x0 = eta - eta_eq
    v0 = eta_dot
    omega_d = omega_n * math.sqrt(max(1e-8, 1.0 - zeta * zeta))
    decay = math.exp(-zeta * omega_n * dt)
    c = math.cos(omega_d * dt)
    s = math.sin(omega_d * dt)

    x1 = decay * (x0 * c + ((v0 + zeta * omega_n * x0) / omega_d) * s)
    v1 = decay * (v0 * c - ((omega_n * omega_n * x0 + zeta * omega_n * v0) / omega_d) * s)
    return (eta_eq + x1, v1)


def _surface_friction_at_xy(xy: tuple[float, float], world: SimReadyWorkcellWorld) -> tuple[float, bool]:
    """Return ``(mu_dynamic, on_wet_patch)`` at floor position ``xy``."""
    mu = world.dry_floor_mu_dynamic
    on_wet = False
    for asset in world.assets:
        if asset.semantic_class == "wet_floor_patch":
            rad = float(asset.dimensions_m[0])
            if math.hypot(xy[0] - asset.pose_xyz_m[0], xy[1] - asset.pose_xyz_m[1]) <= rad:
                mu = min(mu, asset.dynamic_friction)
                on_wet = True
    return (mu, on_wet)


def _tof_9ray_scan(
    xy: tuple[float, float],
    yaw_rad: float,
    world: SimReadyWorkcellWorld,
    *,
    max_range_m: float = 4.5,
) -> tuple[float, ...]:
    """Analytical 9-ray horizontal ToF distance scan against SimReady obstacles & stations."""
    fan_deg = (-40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0)
    circles: list[tuple[float, float, float]] = []
    for asset in world.assets:
        if asset.semantic_class in ("mobile_obstacle", "thermal_cycler", "centrifuge"):
            circles.append((asset.pose_xyz_m[0], asset.pose_xyz_m[1], _obstacle_radius_m(asset)))

    ranges: list[float] = []
    for ang_d in fan_deg:
        ray_ang = yaw_rad + math.radians(ang_d)
        dx, dy = math.cos(ray_ang), math.sin(ray_ang)
        best = max_range_m
        for cx, cy, rad in circles:
            ox, oy = cx - xy[0], cy - xy[1]
            proj = ox * dx + oy * dy
            if proj <= 0.0:
                continue
            perp_sq = (ox * ox + oy * oy) - proj * proj
            if perp_sq <= rad * rad:
                hit = max(0.05, proj - math.sqrt(max(0.0, rad * rad - perp_sq)))
                best = min(best, hit)
        ranges.append(round(best, 4))
    return tuple(ranges)


def _render_head_camera_vision_frame(
    robot_xy: tuple[float, float],
    robot_yaw_rad: float,
    world: SimReadyWorkcellWorld,
    *,
    image_wh: tuple[int, int] = (128, 128),
    raster_wh: tuple[int, int] = (64, 64),
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Project 3D SimReady assets through Microduck's RGB-D camera into COCO 2D boxes & semantic histogram."""
    width, height = image_wh
    rw, rh = raster_wh
    fov_rad = math.radians(70.0)
    fx = (0.5 * width) / math.tan(0.5 * fov_rad)
    fy = fx
    cx_img, cy_img = 0.5 * width, 0.5 * height

    jx, jy, jz = world.camera_jitter_xyz_m
    cam_x = robot_xy[0] + 0.055 * math.cos(robot_yaw_rad) + jx
    cam_y = robot_xy[1] + 0.055 * math.sin(robot_yaw_rad) + jy
    cam_z = 0.42 + jz
    pitch_rad = math.radians(16.0 + world.camera_pitch_jitter_deg)

    cos_y, sin_y = math.cos(robot_yaw_rad), math.sin(robot_yaw_rad)
    cos_p, sin_p = math.cos(pitch_rad), math.sin(pitch_rad)

    projected: list[tuple[float, SimReadyAssetInstance, tuple[float, float, float, float]]] = []
    for asset in world.assets:
        if asset.semantic_class == "lab_floor":
            continue
        if asset.shape == "box":
            hx = 0.5 * float(asset.dimensions_m[0])
            hy = 0.5 * float(asset.dimensions_m[1])
            hz = 0.5 * float(asset.dimensions_m[2])
        else:
            hx = float(asset.dimensions_m[0])
            hy = float(asset.dimensions_m[0])
            hz = 0.5 * float(asset.dimensions_m[1])

        ax, ay, az = asset.pose_xyz_m
        ca, sa = math.cos(asset.yaw_rad), math.sin(asset.yaw_rad)
        us: list[float] = []
        vs: list[float] = []
        depths: list[float] = []
        for sx in (-hx, hx):
            for sy in (-hy, hy):
                for sz in (-hz, hz):
                    wx = ax + ca * sx - sa * sy
                    wy = ay + sa * sx + ca * sy
                    wz = az + sz
                    # Relative to camera in yaw-aligned robot frame (fwd, left, up)
                    dx_w, dy_w, dz_w = wx - cam_x, wy - cam_y, wz - cam_z
                    fwd = cos_y * dx_w + sin_y * dy_w
                    left = -sin_y * dx_w + cos_y * dy_w
                    up = dz_w
                    # Apply camera downward pitch: Z_c forward, X_c right, Y_c down
                    z_cam = cos_p * fwd - sin_p * up
                    y_down = -sin_p * fwd - cos_p * up
                    x_right = -left
                    if z_cam >= 0.12:
                        us.append(fx * (x_right / z_cam) + cx_img)
                        vs.append(fy * (y_down / z_cam) + cy_img)
                        depths.append(z_cam)

        if not depths:
            continue
        mean_depth = sum(depths) / len(depths)
        if mean_depth > 8.0:
            continue
        x0 = max(0.0, min(float(width), min(us)))
        y0 = max(0.0, min(float(height), min(vs)))
        x1 = max(0.0, min(float(width), max(us)))
        y1 = max(0.0, min(float(height), max(vs)))
        bw = x1 - x0
        bh = y1 - y0
        if bw >= 2.0 and bh >= 2.0:
            projected.append((mean_depth, asset, (x0, y0, bw, bh)))

    # Painter's algorithm (far-to-near) on raster grid for occlusion-aware semantic segmentation
    floor_id = SEMANTIC_NAME_TO_ID["lab_floor"]
    seg_grid = [floor_id] * (rw * rh)
    inst_grid = [-1] * (rw * rh)

    projected.sort(key=lambda item: item[0], reverse=True)
    scale_x = rw / float(width)
    scale_y = rh / float(height)

    for p_idx, (_, asset, (x0, y0, bw, bh)) in enumerate(projected):
        cid = SEMANTIC_NAME_TO_ID[asset.semantic_class]
        gx0 = max(0, min(rw, math.floor(x0 * scale_x)))
        gy0 = max(0, min(rh, math.floor(y0 * scale_y)))
        gx1 = max(gx0 + 1, min(rw, math.ceil((x0 + bw) * scale_x)))
        gy1 = max(gy0 + 1, min(rh, math.ceil((y0 + bh) * scale_y)))
        for gy in range(gy0, gy1):
            row_off = gy * rw
            for gx in range(gx0, gx1):
                seg_grid[row_off + gx] = cid
                inst_grid[row_off + gx] = p_idx

    pixel_scale = (width * height) // (rw * rh)
    hist_counts: dict[str, int] = {name: 0 for _, name, _ in SEMANTIC_CLASS_CATALOG}
    inst_visible_cells: dict[int, int] = {}
    for cell_idx, cid in enumerate(seg_grid):
        cname = SEMANTIC_ID_TO_NAME[cid]
        hist_counts[cname] += pixel_scale
        i_idx = inst_grid[cell_idx]
        if i_idx >= 0:
            inst_visible_cells[i_idx] = inst_visible_cells.get(i_idx, 0) + 1

    bboxes: list[dict[str, Any]] = []
    for p_idx, (depth_m, asset, (x0, y0, bw, bh)) in enumerate(projected):
        vis_cells = inst_visible_cells.get(p_idx, 0)
        if vis_cells <= 0:
            continue
        gx_span = max(1.0, bw * scale_x * bh * scale_y)
        occlusion_ratio = round(max(0.0, min(0.99, 1.0 - (vis_cells / gx_span))), 4)
        bboxes.append(
            {
                "prim_name": asset.prim_name,
                "asset_id": asset.asset_id,
                "category_id": SEMANTIC_NAME_TO_ID[asset.semantic_class],
                "semantic_class": asset.semantic_class,
                "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
                "area": round(bw * bh, 2),
                "depth_m": round(depth_m, 4),
                "occlusion_ratio": occlusion_ratio,
            }
        )
    bboxes.sort(key=lambda b: float(b["depth_m"]))
    return (bboxes, hist_counts)


@dataclass(frozen=True)
class SILTelemetryStep:
    """Single physics & perception timestep record during SIL rehearsal."""

    step_idx: int
    time_s: float
    leg_id: str
    pose_xy_yaw: tuple[float, float, float]
    speed_m_s: float
    horiz_accel_m_s2: float
    surface_mu_dynamic: float
    on_wet_patch: bool
    traction_ratio: float
    cumulative_slip_m: float
    slosh_wave_mm: float
    freeboard_mm: float
    spilled_vol_ul: float
    min_obstacle_clearance_m: float
    tof_ranges_m: tuple[float, ...]
    imu_accel_xyz_m_s2: tuple[float, float, float]
    imu_gyro_xyz_rad_s: tuple[float, float, float]
    joint_positions_rad: tuple[float, ...]


@dataclass(frozen=True)
class SILEpisodeResult:
    """Outcome and multi-modal telemetry of one SIL episode in one virtual world."""

    episode_id: str
    world_id: str
    world_seed: int
    policy_mode: PolicyMode
    protocol_hash: str
    sil_passed: bool
    core_verify_passed: bool
    core_violations: tuple[str, ...]
    fault_labels: tuple[str, ...]
    primary_fault: str
    time_to_first_fault_s: float | None
    quench_transfer_time_s: float
    quench_deadline_s: float
    total_mission_time_s: float
    peak_slosh_wave_mm: float
    freeboard_mm: float
    total_spilled_vol_ul: float
    evaporated_vol_ul: float
    peak_traction_to_mu_ratio: float
    total_slip_m: float
    min_obstacle_clearance_m: float
    telemetry: tuple[SILTelemetryStep, ...]
    vision_keyframes: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class SILCampaignSummary:
    """Aggregated SIL campaign statistics across ``N`` domain-randomized worlds."""

    policy_mode: PolicyMode
    num_worlds: int
    num_passed: int
    pass_rate: float
    failure_rate_wilson_95_upper: float
    failure_rate_clopper_pearson_95_upper: float
    fault_counts: Mapping[str, int]
    mean_quench_transfer_time_s: float
    max_quench_transfer_time_s: float
    mean_peak_slosh_wave_mm: float
    total_spilled_vol_ul: float
    max_slip_m: float
    episodes: tuple[SILEpisodeResult, ...]


def run_sil_episode(
    candidate: WorkcellProtocolCandidate,
    world: SimReadyWorkcellWorld,
    *,
    policy_mode: PolicyMode = "unrepaired",
    dt_s: float = 0.10,
) -> SILEpisodeResult:
    """Execute one full Protocol + Microduck Robot SIL episode inside ``world``."""
    active_cand = apply_sil_policy_mode(candidate, policy_mode)
    p_hash = protocol_hash(list(active_cand.deck_steps), active_cand.deck_spec)

    # 1. Discrete-event liquid-handling & thermal-seal rehearsal gate (`lab_rehearsal.core`)
    trace, end_state = rehearse(list(active_cand.deck_steps), spec=active_cand.deck_spec)
    core_ok, core_viols = verify(trace, end_state)
    core_viol_strs = tuple(str(v) for v in core_viols)

    fault_set: list[str] = []
    first_fault_time: float | None = None

    def record_fault(label: str, t_now: float) -> None:
        nonlocal first_fault_time
        if label not in fault_set:
            fault_set.append(label)
        if first_fault_time is None:
            first_fault_time = round(t_now, 4)

    if not core_ok:
        record_fault("core_protocol_violation", 0.0)

    # 2. Vessel slosh physical parameters (4 x 25 mL wide-mouth courier vials, R = 14.5 mm, H = 42 mm)
    vial_r_m = 0.0145
    vial_h_m = 0.0420
    vial_area_mm2 = math.pi * (vial_r_m * 1000.0) ** 2  # mm^2 (1 mm depth = area in uL)
    num_vials = 4
    fill_frac = world.vial_fill_fraction
    liq_h_m = vial_h_m * fill_frac
    initial_freeboard_mm = round((vial_h_m - liq_h_m) * 1000.0, 4)
    current_vial_vol_ul = (liq_h_m * 1000.0) * vial_area_mm2
    sigma_n_m = 0.072
    rho_kg_m3 = 1000.0
    capillary_g = GRAVITY_M_S2 + (sigma_n_m * (BESSEL_J1_PRIME_ROOT_11**2)) / (rho_kg_m3 * vial_r_m * vial_r_m)
    omega_11 = math.sqrt(
        (BESSEL_J1_PRIME_ROOT_11 / vial_r_m)
        * capillary_g
        * math.tanh((BESSEL_J1_PRIME_ROOT_11 * liq_h_m) / vial_r_m)
    )
    zeta_slosh = 0.065 if active_cand.vial_sealed else 0.022
    wave_gain = (
        (vial_r_m / (BESSEL_J1_PRIME_ROOT_11**2 - 1.0))
        * ((omega_11 * omega_11) / GRAVITY_M_S2)
        * BESSEL_J1_PRIME_ROOT_11
    )

    eta = 0.0
    eta_dot = 0.0
    peak_wave_mm = 0.0
    spilled_ul = 0.0
    cumulative_slip_m = 0.0
    peak_traction_over_mu = 0.0
    min_obs_clearance_m = float("inf")
    quench_time_s = 0.0
    t_s = 0.0
    step_idx = 0

    telemetry: list[SILTelemetryStep] = []
    keyframes: list[dict[str, Any]] = []

    obstacles = [
        (a.pose_xyz_m[0], a.pose_xyz_m[1], _obstacle_radius_m(a), a.drift_vel_xy_m_s)
        for a in world.assets
        if a.semantic_class == "mobile_obstacle"
    ]

    for leg in active_cand.courier_legs:
        start_xy = world.station_waypoints_xy_m[leg.origin_station]
        goal_xy = world.station_waypoints_xy_m[leg.target_station]
        leg_deadline = world.quench_deadline_s if leg.is_thermal_quench else leg.deadline_s

        if active_cand.route_strategy == "route_replan":
            waypoints = _plan_astar_hazard_aware_waypoints(start_xy, goal_xy, world)
        else:
            waypoints = [start_xy, goal_xy]

        cur_x, cur_y = start_xy
        cur_yaw = math.atan2(waypoints[1][1] - cur_y, waypoints[1][0] - cur_x)
        prev_speed = 0.0
        wp_idx = 1
        leg_elapsed = 0.0
        detour_dwell_timer = 0.0

        while wp_idx < len(waypoints) and leg_elapsed < 45.0:
            tx, ty = waypoints[wp_idx]
            dist_wp = math.hypot(tx - cur_x, ty - cur_y)
            capture_rad = 0.05 if wp_idx == len(waypoints) - 1 else 0.09
            if dist_wp <= capture_rad:
                wp_idx += 1
                continue

            desired_yaw = math.atan2(ty - cur_y, tx - cur_x)
            mu_d, on_wet = _surface_friction_at_xy((cur_x, cur_y), world)

            # Evaluate dynamic mobile obstacle clearance & naive reactive detour penalty
            nearest_clear = float("inf")
            repulse_x, repulse_y = 0.0, 0.0
            for ox0, oy0, orad, (dvx, dvy) in obstacles:
                ox = ox0 + dvx * math.sin(0.35 * t_s)
                oy = oy0 + dvy * math.cos(0.35 * t_s)
                center_d = math.hypot(cur_x - ox, cur_y - oy)
                clear_d = center_d - (orad + 0.14)
                nearest_clear = min(nearest_clear, clear_d)
                if active_cand.route_strategy == "naive_reactive" and center_d < (orad + 0.42):
                    # Reactive local tangential sidestep + cautious yield dwell
                    nx_o = (cur_x - ox) / max(1e-6, center_d)
                    ny_o = (cur_y - oy) / max(1e-6, center_d)
                    # Tangential vector away from centerline
                    repulse_x += 0.65 * nx_o - 0.95 * ny_o
                    repulse_y += 0.65 * ny_o + 0.95 * nx_o
                    if detour_dwell_timer <= 0.0:
                        detour_dwell_timer = 5.4

            min_obs_clearance_m = min(min_obs_clearance_m, nearest_clear)
            if nearest_clear < 0.0:
                record_fault("mobile_obstacle_collision", t_s)

            if active_cand.route_strategy == "naive_reactive":
                if abs(repulse_x) + abs(repulse_y) > 1e-6:
                    vx_dir = math.cos(desired_yaw) + repulse_x
                    vy_dir = math.sin(desired_yaw) + repulse_y
                    desired_yaw = math.atan2(vy_dir, vx_dir)
                yaw_err = math.atan2(math.sin(desired_yaw - cur_yaw), math.cos(desired_yaw - cur_yaw))
                if detour_dwell_timer > 0.0:
                    cmd_speed = 0.095
                    detour_dwell_timer = max(0.0, detour_dwell_timer - dt_s)
                else:
                    cmd_speed = active_cand.cruise_speed_m_s
            else:
                yaw_err = math.atan2(math.sin(desired_yaw - cur_yaw), math.cos(desired_yaw - cur_yaw))
                # Friction-cone adaptive speed shield + bipedal stance-pivot heading alignment
                safe_v_cap = max(0.06, min(active_cand.cruise_speed_m_s, (0.64 * mu_d * GRAVITY_M_S2 - 0.18) / 2.65))
                align_scale = max(0.12, math.cos(min(1.35, abs(yaw_err))))
                cmd_speed = align_scale * min(safe_v_cap, max(0.16, dist_wp / max(dt_s, 0.22)))

            # Smooth bipedal yaw tracking
            max_dyaw = (2.8 if active_cand.route_strategy == "route_replan" else 1.9) * dt_s
            dyaw = max(-max_dyaw, min(max_dyaw, yaw_err))
            yaw_rate = dyaw / dt_s
            cur_yaw += dyaw

            long_accel = (cmd_speed - prev_speed) / dt_s
            long_accel = max(-1.6, min(1.6, long_accel))
            speed = max(0.0, prev_speed + long_accel * dt_s)
            prev_speed = speed

            # Bipedal single-support stance LIPM lateral sway + push-off shear demand
            step_freq_hz = 1.55 + 2.15 * speed
            sway_scale = 0.38 if (active_cand.route_strategy == "route_replan" and on_wet) else 1.0
            gait_shear_accel = sway_scale * (2.65 * speed + 0.52)
            centripetal_accel = speed * abs(yaw_rate)
            horiz_demand = math.hypot(long_accel + 0.48 * gait_shear_accel, centripetal_accel + 0.90 * gait_shear_accel)

            traction_ratio = horiz_demand / GRAVITY_M_S2
            peak_traction_over_mu = max(peak_traction_over_mu, traction_ratio / max(1e-4, mu_d))

            if traction_ratio > mu_d:
                slip_step = 0.5 * (traction_ratio - mu_d) * GRAVITY_M_S2 * dt_s * dt_s + 0.14 * (traction_ratio - mu_d) * dt_s
                cumulative_slip_m += slip_step
                if cumulative_slip_m >= 0.008:
                    record_fault("low_friction_slip_hazard", t_s)

            # Advance position
            step_dist = min(dist_wp, speed * dt_s)
            cur_x += step_dist * math.cos(cur_yaw)
            cur_y += step_dist * math.sin(cur_yaw)

            # Sub-stepped exact analytical cylindrical Bessel slosh oscillator
            heel_compliance = 0.52 if active_cand.vial_sealed else 1.0
            n_sub = 10
            sub_dt = dt_s / n_sub
            for sub_i in range(n_sub):
                t_sub = t_s + sub_i * sub_dt
                gait_harmonic = heel_compliance * (
                    1.10 * speed * math.sin(2.0 * math.pi * step_freq_hz * t_sub)
                    + 1.65 * speed * math.sin(omega_11 * t_sub)
                )
                slosh_forcing = long_accel + 0.55 * centripetal_accel + gait_harmonic
                eta, eta_dot = _exact_damped_oscillator_step(
                    eta, eta_dot, omega_11, zeta_slosh, slosh_forcing, sub_dt
                )

            cur_liq_mm = current_vial_vol_ul / vial_area_mm2
            dyn_freeboard_mm = round(max(0.0, vial_h_m * 1000.0 - cur_liq_mm), 4)
            wave_mm = min(vial_h_m * 1000.0, abs(eta) * wave_gain * 1000.0)
            peak_wave_mm = max(peak_wave_mm, wave_mm)

            if not active_cand.vial_sealed and wave_mm > dyn_freeboard_mm and current_vial_vol_ul > 0.0:
                over_mm = wave_mm - dyn_freeboard_mm
                # Weir overflow across open rim lowers remaining vial volume (mass-conserving)
                per_vial_weir_ul = min(current_vial_vol_ul, 0.22 * vial_area_mm2 * over_mm * dt_s)
                current_vial_vol_ul = max(0.0, current_vial_vol_ul - per_vial_weir_ul)
                spilled_ul += num_vials * per_vial_weir_ul
                record_fault("unsealed_vial_slosh_spill", t_s)

            tof_ranges = _tof_9ray_scan((cur_x, cur_y), cur_yaw, world)
            gait_phase = 2.0 * math.pi * step_freq_hz * t_s
            joints_14 = (
                0.0,
                round(0.05 * math.sin(gait_phase), 4),
                round(0.28 * math.sin(gait_phase), 4),
                round(0.22 + 0.20 * max(0.0, math.sin(gait_phase)), 4),
                round(-0.14 * math.sin(gait_phase), 4),
                0.0,
                round(-0.05 * math.sin(gait_phase), 4),
                round(-0.28 * math.sin(gait_phase), 4),
                round(0.22 + 0.20 * max(0.0, -math.sin(gait_phase)), 4),
                round(0.14 * math.sin(gait_phase), 4),
                0.05,
                round(0.25 * yaw_err, 4),
                0.28,
                1.45 if active_cand.vial_sealed else 0.0,
            )

            telemetry.append(
                SILTelemetryStep(
                    step_idx=step_idx,
                    time_s=round(t_s, 3),
                    leg_id=leg.leg_id,
                    pose_xy_yaw=(round(cur_x, 4), round(cur_y, 4), round(cur_yaw, 4)),
                    speed_m_s=round(speed, 4),
                    horiz_accel_m_s2=round(horiz_demand, 4),
                    surface_mu_dynamic=round(mu_d, 4),
                    on_wet_patch=on_wet,
                    traction_ratio=round(traction_ratio, 4),
                    cumulative_slip_m=round(cumulative_slip_m, 5),
                    slosh_wave_mm=round(wave_mm, 4),
                    freeboard_mm=dyn_freeboard_mm,
                    spilled_vol_ul=round(spilled_ul, 3),
                    min_obstacle_clearance_m=round(nearest_clear, 4),
                    tof_ranges_m=tof_ranges,
                    imu_accel_xyz_m_s2=(round(long_accel, 4), round(centripetal_accel, 4), round(GRAVITY_M_S2, 4)),
                    imu_gyro_xyz_rad_s=(0.0, 0.0, round(yaw_rate, 4)),
                    joint_positions_rad=joints_14,
                )
            )

            if step_idx % 8 == 0:
                bboxes, hist = _render_head_camera_vision_frame((cur_x, cur_y), cur_yaw, world)
                keyframes.append(
                    {
                        "step_idx": step_idx,
                        "time_s": round(t_s, 3),
                        "leg_id": leg.leg_id,
                        "camera_pose_xy_yaw": [round(cur_x, 4), round(cur_y, 4), round(cur_yaw, 4)],
                        "bboxes": bboxes,
                        "semantic_histogram": hist,
                    }
                )

            t_s += dt_s
            leg_elapsed += dt_s
            step_idx += 1

        if leg.is_thermal_quench:
            quench_time_s = round(leg_elapsed, 4)
            if leg_elapsed > leg_deadline:
                record_fault("thermal_quench_deadline_miss", t_s)

    # Antoine open-vessel evaporation during unsealed post-incubation transport
    if active_cand.vial_sealed:
        evap_ul = 0.0
    else:
        evap_rate = antoine_evaporation_rate_ul_per_min("buffer", temp_c=48.0, relative_humidity=0.45)
        evap_ul = round(evap_rate * (t_s / 60.0) * 4.0, 4)

    sil_passed = (len(fault_set) == 0) and core_ok
    primary_fault = "none" if sil_passed else fault_set[0]

    return SILEpisodeResult(
        episode_id=f"{world.world_id}__{policy_mode}",
        world_id=world.world_id,
        world_seed=world.world_seed,
        policy_mode=policy_mode,
        protocol_hash=p_hash,
        sil_passed=sil_passed,
        core_verify_passed=core_ok,
        core_violations=core_viol_strs,
        fault_labels=tuple(fault_set),
        primary_fault=primary_fault,
        time_to_first_fault_s=first_fault_time,
        quench_transfer_time_s=quench_time_s,
        quench_deadline_s=world.quench_deadline_s,
        total_mission_time_s=round(t_s, 3),
        peak_slosh_wave_mm=round(peak_wave_mm, 4),
        freeboard_mm=initial_freeboard_mm,
        total_spilled_vol_ul=round(spilled_ul, 3),
        evaporated_vol_ul=evap_ul,
        peak_traction_to_mu_ratio=round(peak_traction_over_mu, 4),
        total_slip_m=round(cumulative_slip_m, 5),
        min_obstacle_clearance_m=round(min_obs_clearance_m, 4),
        telemetry=tuple(telemetry),
        vision_keyframes=tuple(keyframes),
    )


def run_sil_rehearsal_campaign(
    candidate: WorkcellProtocolCandidate | None = None,
    *,
    num_worlds: int = 24,
    dr_spec: DomainRandomizationSpec = DomainRandomizationSpec(),
    policy_modes: Sequence[PolicyMode] = ("unrepaired", "auto_seal_plus_route_replan"),
) -> dict[PolicyMode, SILCampaignSummary]:
    """Stress a candidate protocol + Microduck routes across ``N`` domain-randomized worlds."""
    if num_worlds <= 0:
        raise ValueError(f"num_worlds must be >= 1, got {num_worlds}")
    base_cand = (
        candidate
        if candidate is not None
        else build_default_unrepaired_workcell_candidate(quench_deadline_s=dr_spec.quench_deadline_s)
    )

    summaries: dict[PolicyMode, SILCampaignSummary] = {}
    for mode in policy_modes:
        seal_world_flag = mode in ("auto_seal_only", "auto_seal_plus_route_replan")
        episodes: list[SILEpisodeResult] = []
        fault_counts: dict[str, int] = {
            "core_protocol_violation": 0,
            "unsealed_vial_slosh_spill": 0,
            "thermal_quench_deadline_miss": 0,
            "low_friction_slip_hazard": 0,
            "mobile_obstacle_collision": 0,
        }
        for w_idx in range(num_worlds):
            world = sample_simready_workcell_world(w_idx, dr_spec, vial_sealed=seal_world_flag)
            ep = run_sil_episode(base_cand, world, policy_mode=mode)
            episodes.append(ep)
            for flabel in ep.fault_labels:
                fault_counts[flabel] = fault_counts.get(flabel, 0) + 1

        n_pass = sum(1 for ep in episodes if ep.sil_passed)
        n_fail = num_worlds - n_pass
        summaries[mode] = SILCampaignSummary(
            policy_mode=mode,
            num_worlds=num_worlds,
            num_passed=n_pass,
            pass_rate=round(n_pass / num_worlds, 6),
            failure_rate_wilson_95_upper=round(wilson_upper_bound(n_fail, num_worlds, confidence=0.95), 6),
            failure_rate_clopper_pearson_95_upper=round(
                clopper_pearson_upper_bound(n_fail, num_worlds, confidence=0.95), 6
            ),
            fault_counts=fault_counts,
            mean_quench_transfer_time_s=round(
                sum(ep.quench_transfer_time_s for ep in episodes) / num_worlds, 4
            ),
            max_quench_transfer_time_s=round(max(ep.quench_transfer_time_s for ep in episodes), 4),
            mean_peak_slosh_wave_mm=round(
                sum(ep.peak_slosh_wave_mm for ep in episodes) / num_worlds, 4
            ),
            total_spilled_vol_ul=round(sum(ep.total_spilled_vol_ul for ep in episodes), 3),
            max_slip_m=round(max(ep.total_slip_m for ep in episodes), 5),
            episodes=tuple(episodes),
        )
    return summaries


def export_replicator_sil_dataset(
    campaigns: Mapping[PolicyMode, SILCampaignSummary],
    output_dir: str | Path,
    *,
    export_sample_usda: bool = True,
    dr_spec: DomainRandomizationSpec = DomainRandomizationSpec(),
) -> dict[str, Any]:
    """Export Replicator-compatible COCO 2D bboxes, semantic histograms, traces, and counterfactuals."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    coco_images: list[dict[str, Any]] = []
    coco_annotations: list[dict[str, Any]] = []
    hist_lines: list[str] = []
    trace_lines: list[str] = []
    counterfactual_lines: list[str] = []

    global_pixel_hist: dict[str, int] = {name: 0 for _, name, _ in SEMANTIC_CLASS_CATALOG}
    image_id = 1
    ann_id = 1

    episodes_by_world: dict[str, list[SILEpisodeResult]] = {}
    for mode, summary in campaigns.items():
        for ep in summary.episodes:
            episodes_by_world.setdefault(ep.world_id, []).append(ep)

            trace_lines.append(
                json.dumps(
                    {
                        "episode_id": ep.episode_id,
                        "world_id": ep.world_id,
                        "world_seed": ep.world_seed,
                        "policy_mode": mode,
                        "sil_passed": ep.sil_passed,
                        "fault_labels": list(ep.fault_labels),
                        "quench_transfer_time_s": ep.quench_transfer_time_s,
                        "peak_slosh_wave_mm": ep.peak_slosh_wave_mm,
                        "freeboard_mm": ep.freeboard_mm,
                        "total_spilled_vol_ul": ep.total_spilled_vol_ul,
                        "total_slip_m": ep.total_slip_m,
                        "min_obstacle_clearance_m": ep.min_obstacle_clearance_m,
                        "steps": [
                            {
                                "step_idx": st.step_idx,
                                "t_s": st.time_s,
                                "leg_id": st.leg_id,
                                "pose_xy_yaw": list(st.pose_xy_yaw),
                                "speed_m_s": st.speed_m_s,
                                "horiz_accel_m_s2": st.horiz_accel_m_s2,
                                "mu_d": st.surface_mu_dynamic,
                                "traction_ratio": st.traction_ratio,
                                "slosh_wave_mm": st.slosh_wave_mm,
                                "tof_ranges_m": list(st.tof_ranges_m),
                                "imu_accel_xyz": list(st.imu_accel_xyz_m_s2),
                                "imu_gyro_xyz": list(st.imu_gyro_xyz_rad_s),
                            }
                            for st in ep.telemetry
                        ],
                    },
                    sort_keys=True,
                )
            )

            for kf in ep.vision_keyframes:
                file_name = f"{ep.episode_id}_step_{int(kf['step_idx']):04d}.png"
                coco_images.append(
                    {
                        "id": image_id,
                        "file_name": file_name,
                        "width": 128,
                        "height": 128,
                        "world_id": ep.world_id,
                        "episode_id": ep.episode_id,
                        "policy_mode": mode,
                        "step_idx": int(kf["step_idx"]),
                        "time_s": float(kf["time_s"]),
                        "camera_pose_xy_yaw": kf["camera_pose_xy_yaw"],
                    }
                )
                for box in kf["bboxes"]:
                    coco_annotations.append(
                        {
                            "id": ann_id,
                            "image_id": image_id,
                            "category_id": int(box["category_id"]),
                            "semantic_class": str(box["semantic_class"]),
                            "prim_name": str(box["prim_name"]),
                            "bbox": list(box["bbox"]),
                            "area": float(box["area"]),
                            "iscrowd": 0,
                            "depth_m": float(box["depth_m"]),
                            "occlusion_ratio": float(box["occlusion_ratio"]),
                        }
                    )
                    ann_id += 1

                frame_hist = dict(kf["semantic_histogram"])
                total_px = max(1, sum(frame_hist.values()))
                for cname, pcount in frame_hist.items():
                    global_pixel_hist[cname] = global_pixel_hist.get(cname, 0) + int(pcount)

                hist_lines.append(
                    json.dumps(
                        {
                            "image_id": image_id,
                            "episode_id": ep.episode_id,
                            "world_id": ep.world_id,
                            "policy_mode": mode,
                            "step_idx": int(kf["step_idx"]),
                            "total_pixels": total_px,
                            "pixel_counts": frame_hist,
                            "class_fractions": {
                                k: round(v / total_px, 6) for k, v in sorted(frame_hist.items())
                            },
                        },
                        sort_keys=True,
                    )
                )
                image_id += 1

    # Build paired same-seed pass/fault counterfactual episodes for world-model pretraining
    for world_id, world_eps in sorted(episodes_by_world.items()):
        pair_digest = hashlib.sha256(f"{world_id}:{world_eps[0].world_seed}".encode()).hexdigest()[:12]
        for ep in world_eps:
            first_st = ep.telemetry[0] if ep.telemetry else None
            last_st = ep.telemetry[-1] if ep.telemetry else None
            interventions: list[str] = []
            if ep.policy_mode in ("auto_seal_only", "auto_seal_plus_route_replan"):
                interventions.append("auto_seal")
            if ep.policy_mode in ("route_replan_only", "auto_seal_plus_route_replan"):
                interventions.append("route_replan")
            counterfactual_lines.append(
                json.dumps(
                    {
                        "counterfactual_group_id": f"cf_{pair_digest}",
                        "episode_id": ep.episode_id,
                        "world_id": ep.world_id,
                        "world_seed": ep.world_seed,
                        "policy_mode": ep.policy_mode,
                        "repair_interventions": interventions,
                        "sil_passed": ep.sil_passed,
                        "primary_fault": ep.primary_fault,
                        "fault_labels": list(ep.fault_labels),
                        "time_to_first_fault_s": ep.time_to_first_fault_s,
                        "initial_obs_vector": (
                            [
                                first_st.pose_xy_yaw[0],
                                first_st.pose_xy_yaw[1],
                                first_st.surface_mu_dynamic,
                                ep.freeboard_mm,
                                min(first_st.tof_ranges_m),
                            ]
                            if first_st is not None
                            else [0.0, 0.0, 0.75, ep.freeboard_mm, 2.0]
                        ),
                        "action_intervention_vector": [
                            1.0 if "auto_seal" in interventions else 0.0,
                            1.0 if "route_replan" in interventions else 0.0,
                        ],
                        "terminal_outcome_vector": [
                            1.0 if ep.sil_passed else 0.0,
                            ep.quench_transfer_time_s,
                            ep.peak_slosh_wave_mm,
                            ep.total_spilled_vol_ul,
                            ep.total_slip_m,
                            last_st.min_obstacle_clearance_m if last_st is not None else 0.0,
                        ],
                    },
                    sort_keys=True,
                )
            )

    coco_payload = {
        "info": {
            "description": "Lab-Rehearsal Isaac Sim / OpenUSD Replicator Synthetic SIL 2D Bounding Boxes",
            "version": ISAAC_SIL_SCHEMA_VERSION,
            "date_created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "categories": [
            {"id": cid, "name": cname, "supercategory": supercat}
            for cid, cname, supercat in SEMANTIC_CLASS_CATALOG
        ],
        "images": coco_images,
        "annotations": coco_annotations,
    }

    coco_file = out_path / "bbox_2d_tight_coco.json"
    hist_file = out_path / "semantic_class_histograms.jsonl"
    trace_file = out_path / "trajectory_traces.jsonl"
    cf_file = out_path / "counterfactual_episodes.jsonl"
    manifest_file = out_path / "dataset_manifest.json"

    coco_file.write_text(json.dumps(coco_payload, indent=2) + "\n", encoding="utf-8")
    hist_file.write_text("\n".join(hist_lines) + ("\n" if hist_lines else ""), encoding="utf-8")
    trace_file.write_text("\n".join(trace_lines) + ("\n" if trace_lines else ""), encoding="utf-8")
    cf_file.write_text("\n".join(counterfactual_lines) + ("\n" if counterfactual_lines else ""), encoding="utf-8")

    usda_files: list[str] = []
    if export_sample_usda:
        arts = build_default_workcell_articulations()
        robots_usda = out_path / "microduck_workcell_articulations.usda"
        robots_usda.write_text(compile_workcell_articulations_to_usda(arts), encoding="utf-8")
        sample_world = sample_simready_workcell_world(0, dr_spec, vial_sealed=True)
        world_usda = out_path / "simready_workcell_world_000.usda"
        world_usda.write_text(compile_simready_world_to_usda(sample_world, arts), encoding="utf-8")
        usda_files = [robots_usda.name, world_usda.name]

    total_global_px = max(1, sum(global_pixel_hist.values()))
    manifest = {
        "schema_version": ISAAC_SIL_SCHEMA_VERSION,
        "policy_modes": list(campaigns.keys()),
        "total_episodes": len(trace_lines),
        "total_counterfactual_records": len(counterfactual_lines),
        "total_coco_images": len(coco_images),
        "total_coco_annotations": len(coco_annotations),
        "global_semantic_pixel_counts": global_pixel_hist,
        "global_semantic_class_fractions": {
            k: round(v / total_global_px, 6) for k, v in sorted(global_pixel_hist.items())
        },
        "campaign_pass_rates": {mode: s.pass_rate for mode, s in campaigns.items()},
        "campaign_fault_counts": {mode: dict(s.fault_counts) for mode, s in campaigns.items()},
        "files": {
            "coco_2d_bboxes": coco_file.name,
            "semantic_class_histograms": hist_file.name,
            "trajectory_traces": trace_file.name,
            "counterfactual_episodes": cf_file.name,
            "openusd_stages": usda_files,
        },
    }
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for running OpenUSD preflight, SIL rehearsal, and Replicator export."""
    parser = argparse.ArgumentParser(
        description="Run OpenUSD Microduck & Workcell SIL rehearsal across domain-randomized worlds."
    )
    parser.add_argument("--worlds", type=int, default=24, help="Number of domain-randomized virtual worlds.")
    parser.add_argument("--seed", type=int, default=20261216, help="Base domain-randomization RNG seed.")
    parser.add_argument(
        "--export-dir",
        type=str,
        default="",
        help="Optional directory to export OpenUSD stages and Replicator COCO/JSONL datasets.",
    )
    args = parser.parse_args(argv)

    arts = build_default_workcell_articulations()
    preflight = validate_workcell_articulations(arts)
    if not preflight.passed:
        raise SystemExit(1)

    dr_spec = DomainRandomizationSpec(base_seed=args.seed)
    campaigns = run_sil_rehearsal_campaign(
        num_worlds=args.worlds,
        dr_spec=dr_spec,
        policy_modes=ALL_POLICY_MODES,
    )
    if args.export_dir:
        export_replicator_sil_dataset(campaigns, args.export_dir, dr_spec=dr_spec)

    for mode, summary in campaigns.items():
        print(
            f"[{mode}] pass={summary.num_passed}/{summary.num_worlds} "
            f"({summary.pass_rate * 100.0:.1f}%) faults={dict(summary.fault_counts)}"
        )
    return 0


__all__ = [
    "ALL_POLICY_MODES",
    "BESSEL_J1_PRIME_ROOT_11",
    "GRAVITY_M_S2",
    "HAS_ISAACSIM",
    "ISAAC_SIL_SCHEMA_VERSION",
    "REQUIRED_MICRODUCK_SENSORS",
    "SEMANTIC_CLASS_CATALOG",
    "SEMANTIC_ID_TO_NAME",
    "SEMANTIC_NAME_TO_ID",
    "USD_METERS_PER_UNIT",
    "USD_UP_AXIS",
    "ArticulationPreflightReport",
    "ArticulationSpec",
    "CollisionPrimitiveSpec",
    "CourierTransferLeg",
    "DomainRandomizationSpec",
    "JointSpec",
    "LinkSpec",
    "PolicyMode",
    "PreflightIssue",
    "SILCampaignSummary",
    "SILEpisodeResult",
    "SILTelemetryStep",
    "SensorMountSpec",
    "SimReadyAssetInstance",
    "SimReadyWorkcellWorld",
    "SnapToLimitsSummary",
    "Violation",
    "WorkcellProtocolCandidate",
    "apply_sil_policy_mode",
    "build_default_unrepaired_workcell_candidate",
    "build_default_workcell_articulations",
    "build_isaacsim_import_config_dict",
    "build_microduck_courier_urdf",
    "build_workcell_station_articulations",
    "compile_simready_world_to_usda",
    "compile_workcell_articulations_to_usda",
    "export_replicator_sil_dataset",
    "inspect_usda_stage_structure",
    "main",
    "parse_urdf_articulation",
    "run_sil_episode",
    "run_sil_rehearsal_campaign",
    "sample_simready_workcell_world",
    "validate_workcell_articulations",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
