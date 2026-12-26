"""Axis-aligned deck occupancy, travel-height collision and reachability gate (issue #44).

The core twin tracks volumes and tips but not where the pipette travels. This module adds a
lightweight slot-level AABB model of the OT-2 / Flex deck so that a plan whose horizontal travel
leg crosses taller labware, or whose arc cannot clear the deck with the mounted tip, is denied
*before* the batched Monte Carlo suite spends worlds on it.

Geometry sources (Opentrons `shared-data`, Apache-2.0, pinned at the same commit used by
`scripts/fetch_opentrons_fixtures.py`):

* labware `dimensions.{x,y,z}Dimension`, well A1 offsets and pitches,
* module `dimensions.bareOverallHeight` and `labwareOffset`,
* deck slot origins (`ot2_standard` v3, `ot3_standard` v4 cutouts),
* arc rule from `motion_planning/waypoints.py` (10 mm general arc margin, 5 mm in-labware margin,
  1 mm minimum clearance under the maximum travel height),
* deck-conflict rules from `motion_planning/deck_conflict.py` (thermocycler-covered slots,
  Heater-Shaker adjacent-module ban and 53 mm east/west height limit).

Additional labware can be loaded from an Opentrons labware definition with
`LabwareGeometry.from_opentrons_definition`.

Layout format (plain dict, JSON-serializable)::

    {
        "robot": "OT-2",                       # or "Flex"
        "channels": 1,                         # 1 or 8
        "tip_labware": "tiprack",              # labware id whose tip length is mounted
        "labware": {
            "plate": {"slot": "1", "load_name": "corning_96_wellplate_360ul_flat"},
            "res": {"slot": "2", "load_name": "nest_12_reservoir_15ml"},
            "tiprack": {"slot": "3", "load_name": "opentrons_96_tiprack_300ul"},
            "tubes": {"slot": "5", "load_name": "opentrons_15_tuberack_falcon_15ml_conical",
                      "module": "temperatureModuleV2"},
        },
    }

Protocol steps may carry an optional `travel_z` (mm, deck coordinates of the pipette critical
point, i.e. the tip end when a tip is mounted) that forces the height of the horizontal leg of the
move *into* that step. When omitted the Opentrons arc rule is applied. `travel_z` is stripped
before the steps reach `core.rehearse`, so core verdicts are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .core import (
    DEFAULT_DECK_SPEC,
    TIPRACK_COORDS,
    DeckSpec,
    Violation,
    rehearse,
    verify,
)

DECK_RULES_VERSION = "0.1.0"

ARC_GENERAL_MARGIN_MM = 10.0
ARC_IN_LABWARE_MARGIN_MM = 5.0
MINIMUM_Z_MARGIN_MM = 1.0
HS_MAX_X_ADJACENT_ITEM_HEIGHT_MM = 53.0
HS_ALLOWED_ADJACENT_TALL_LABWARE: frozenset[str] = frozenset(
    {
        "opentrons_96_filtertiprack_10ul",
        "opentrons_96_filtertiprack_200ul",
        "opentrons_96_filtertiprack_20ul",
        "opentrons_96_tiprack_10ul",
        "opentrons_96_tiprack_20ul",
        "opentrons_96_tiprack_300ul",
    }
)
MULTICHANNEL_SPAN_Y_MM = 63.0  # 8 nozzles at 9 mm pitch, extending toward the front (-y) of A1
TIP_RADIUS_MM = 2.0

DECK_RULE_NAMES: tuple[str, ...] = ("deck_conflict", "deck_reachable", "no_collision")


@dataclass(frozen=True)
class LabwareGeometry:
    """Footprint, height and well XY offsets (mm, relative to the labware origin)."""

    load_name: str
    x_dim: float
    y_dim: float
    z_dim: float
    wells: Mapping[str, tuple[float, float]]
    category: str = "other"
    tip_length_mm: float | None = None
    tip_overlap_mm: float | None = None

    @property
    def effective_tip_length_mm(self) -> float:
        if self.tip_length_mm is None:
            return 0.0
        return float(self.tip_length_mm) - float(self.tip_overlap_mm or 0.0)

    @classmethod
    def from_opentrons_definition(cls, defn: Mapping[str, Any]) -> LabwareGeometry:
        """Build geometry from an Opentrons labware definition JSON (schema 2)."""
        dims = defn["dimensions"]
        params = defn.get("parameters", {})
        wells = {str(k): (float(v["x"]), float(v["y"])) for k, v in defn["wells"].items()}
        return cls(
            load_name=str(params.get("loadName", defn.get("metadata", {}).get("displayName", "custom"))),
            x_dim=float(dims["xDimension"]),
            y_dim=float(dims["yDimension"]),
            z_dim=float(dims["zDimension"]),
            wells=wells,
            category=str(defn.get("metadata", {}).get("displayCategory", "other")),
            tip_length_mm=(float(params["tipLength"]) if params.get("tipLength") is not None else None),
            tip_overlap_mm=(float(params["tipOverlap"]) if params.get("tipOverlap") is not None else None),
        )


def _grid(
    load_name: str,
    dims: tuple[float, float, float],
    rows: int,
    cols: int,
    a1: tuple[float, float],
    pitch: tuple[float, float],
    category: str,
    tip: tuple[float, float] | None = None,
) -> LabwareGeometry:
    wells: dict[str, tuple[float, float]] = {}
    for r in range(rows):
        for c in range(cols):
            wells[f"{'ABCDEFGHIJKLMNOP'[r]}{c + 1}"] = (
                round(a1[0] + c * pitch[0], 4),
                round(a1[1] - r * pitch[1], 4),
            )
    return LabwareGeometry(
        load_name=load_name,
        x_dim=dims[0],
        y_dim=dims[1],
        z_dim=dims[2],
        wells=wells,
        category=category,
        tip_length_mm=tip[0] if tip else None,
        tip_overlap_mm=tip[1] if tip else None,
    )


# Values transcribed from Opentrons shared-data labware definitions (v1 of each load name).
LABWARE_GEOMETRIES: dict[str, LabwareGeometry] = {
    g.load_name: g
    for g in (
        _grid("corning_96_wellplate_360ul_flat", (127.76, 85.47, 14.22), 8, 12, (14.38, 74.24), (9.0, 9.0), "wellPlate"),
        _grid("nest_96_wellplate_100ul_pcr_full_skirt", (127.76, 85.48, 15.7), 8, 12, (14.38, 74.24), (9.0, 9.0), "wellPlate"),
        _grid("nest_12_reservoir_15ml", (127.76, 85.48, 31.4), 1, 12, (14.38, 42.78), (9.0, 0.0), "reservoir"),
        _grid("opentrons_96_tiprack_20ul", (127.76, 85.48, 64.69), 8, 12, (14.38, 74.24), (9.0, 9.0), "tipRack", (39.2, 8.25)),
        _grid("opentrons_96_tiprack_300ul", (127.76, 85.48, 64.49), 8, 12, (14.38, 74.24), (9.0, 9.0), "tipRack", (59.3, 7.47)),
        _grid("opentrons_96_tiprack_1000ul", (127.76, 85.48, 97.47), 8, 12, (14.38, 74.24), (9.0, 9.0), "tipRack", (88.0, 7.95)),
        _grid("opentrons_24_tuberack_eppendorf_1.5ml_safelock_snapcap", (127.75, 85.5, 79.85), 4, 6, (18.21, 75.43), (19.89, 19.28), "tubeRack"),
        _grid("opentrons_15_tuberack_falcon_15ml_conical", (127.76, 85.48, 124.35), 3, 5, (13.88, 67.74), (25.0, 25.0), "tubeRack"),
        _grid("opentrons_6_tuberack_falcon_50ml_conical", (127.76, 85.48, 120.3), 2, 3, (35.5, 60.24), (35.0, 35.0), "tubeRack"),
        LabwareGeometry("opentrons_1_trash_1100ml_fixed", 172.86, 165.86, 82.0, {"A1": (82.84, 80.0)}, "trash"),
        LabwareGeometry("flex_movable_trash_bin", 225.0, 78.0, 40.0, {"A1": (112.5, 39.0)}, "trash"),
    )
}


@dataclass(frozen=True)
class ModuleGeometry:
    """Module overall height and the XYZ offset of the labware it carries."""

    model: str
    height_mm: float
    labware_offset: tuple[float, float, float]
    kind: str


MODULE_GEOMETRIES: dict[str, ModuleGeometry] = {
    m.model: m
    for m in (
        ModuleGeometry("thermocyclerModuleV1", 98.0, (0.0, 82.56, 97.8), "thermocycler"),
        ModuleGeometry("thermocyclerModuleV2", 108.96, (0.0, 68.8, 108.96), "thermocycler"),
        ModuleGeometry("heaterShakerModuleV1", 82.0, (-0.125, 1.125, 68.275), "heaterShaker"),
        ModuleGeometry("temperatureModuleV2", 84.0, (-1.45, -0.15, 80.09), "temperature"),
        ModuleGeometry("magneticModuleV2", 110.152, (-1.175, -0.125, 82.25), "magnetic"),
    )
}

SLOT_SIZE_MM = (128.0, 86.0)


@dataclass(frozen=True)
class RobotDeck:
    """Slot grid, fixed trash and Z reach of one robot model."""

    name: str
    slot_grid: Mapping[str, tuple[int, int]]  # slot -> (row from front, column from left)
    slot_origins: Mapping[str, tuple[float, float]]
    trash_slot: str
    trash_load_name: str
    thermocycler_home_slot: str
    thermocycler_covered_slots: frozenset[str]
    # Max height of the pipette nozzle (no tip). `None` disables the Z-reach check.
    max_nozzle_z_mm: Mapping[int, float | None] = field(default_factory=dict)

    def neighbor(self, slot: str, d_row: int, d_col: int) -> str | None:
        row, col = self.slot_grid[slot]
        for s, (r, c) in self.slot_grid.items():
            if r == row + d_row and c == col + d_col:
                return s
        return None

    def east_west(self, slot: str) -> list[str]:
        return [s for s in (self.neighbor(slot, 0, 1), self.neighbor(slot, 0, -1)) if s]

    def adjacent(self, slot: str) -> list[str]:
        return self.east_west(slot) + [
            s for s in (self.neighbor(slot, 1, 0), self.neighbor(slot, -1, 0)) if s
        ]


_OT2_SLOTS = {str(n): ((n - 1) // 3, (n - 1) % 3) for n in range(1, 13)}
_FLEX_SLOTS = {f"{row}{col}": ("DCBA".index(row), col - 1) for row in "DCBA" for col in (1, 2, 3)}

# OT-2 max nozzle height = homePosition (220) - Z retract (2) + pipette nozzleOffset z
# (P300 single GEN2: 29.45, P300 8-channel GEN2: 35.52). Flex Z reach is left unset here.
ROBOT_DECKS: dict[str, RobotDeck] = {
    "OT-2": RobotDeck(
        name="OT-2",
        slot_grid=_OT2_SLOTS,
        slot_origins={s: (132.5 * c, 90.5 * r) for s, (r, c) in _OT2_SLOTS.items()},
        trash_slot="12",
        trash_load_name="opentrons_1_trash_1100ml_fixed",
        thermocycler_home_slot="7",
        thermocycler_covered_slots=frozenset({"7", "8", "10", "11"}),
        max_nozzle_z_mm={1: 247.45, 8: 253.52},
    ),
    "Flex": RobotDeck(
        name="Flex",
        slot_grid=_FLEX_SLOTS,
        slot_origins={s: (164.0 * c, 107.0 * r) for s, (r, c) in _FLEX_SLOTS.items()},
        trash_slot="A3",
        trash_load_name="flex_movable_trash_bin",
        thermocycler_home_slot="B1",
        thermocycler_covered_slots=frozenset({"A1", "B1"}),
        max_nozzle_z_mm={1: None, 8: None},
    ),
}


@dataclass(frozen=True)
class Obstacle:
    """Axis-aligned box occupying `[x0, x1] x [y0, y1] x [0, top_z]` on the deck."""

    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    top_z: float


@dataclass
class PlacedLabware:
    labware_id: str
    slot: str
    geometry: LabwareGeometry
    module: ModuleGeometry | None
    origin_xyz: tuple[float, float, float]

    @property
    def top_z(self) -> float:
        return self.origin_xyz[2] + self.geometry.z_dim

    def well_xy(self, well: str) -> tuple[float, float]:
        ox, oy, _ = self.origin_xyz
        wx, wy = self.geometry.wells[well]
        return ox + wx, oy + wy


@dataclass
class DeckModel:
    """Resolved deck: placed labware, obstacle boxes, robot limits."""

    robot: RobotDeck
    channels: int
    labware: dict[str, PlacedLabware]
    obstacles: list[Obstacle]
    tip_length_mm: float
    static_violations: list[Violation]

    @property
    def highest_z(self) -> float:
        return max((o.top_z for o in self.obstacles), default=0.0)

    def max_travel_z(self, tip_on: bool) -> float | None:
        nozzle = self.robot.max_nozzle_z_mm.get(self.channels)
        if nozzle is None:
            return None
        return float(nozzle) - (self.tip_length_mm if tip_on else 0.0)


def _resolve_labware_geometry(entry: Mapping[str, Any]) -> LabwareGeometry:
    if "definition" in entry:
        return LabwareGeometry.from_opentrons_definition(entry["definition"])
    name = str(entry["load_name"])
    if name not in LABWARE_GEOMETRIES:
        raise KeyError(f"unknown labware load_name {name!r}; pass an Opentrons 'definition' instead")
    return LABWARE_GEOMETRIES[name]


def build_deck_model(layout: Mapping[str, Any]) -> DeckModel:
    """Place labware/modules, build obstacle boxes and evaluate static deck-conflict rules."""
    robot = ROBOT_DECKS[str(layout.get("robot", "OT-2"))]
    channels = int(layout.get("channels", 1))
    static: list[Violation] = []
    placed: dict[str, PlacedLabware] = {}
    obstacles: list[Obstacle] = []
    occupancy: dict[str, list[str]] = {}
    module_slots: dict[str, ModuleGeometry] = {}

    lw_entries: dict[str, Mapping[str, Any]] = dict(layout.get("labware", {}))
    if "trash" not in lw_entries:
        lw_entries["trash"] = {"slot": robot.trash_slot, "load_name": robot.trash_load_name}

    for lw_id, entry in lw_entries.items():
        slot = str(entry["slot"])
        if slot not in robot.slot_grid:
            static.append(Violation(0, "deck_conflict", f"{lw_id} placed in slot {slot} which does not exist on {robot.name}"))
            continue
        geom = _resolve_labware_geometry(entry)
        module = MODULE_GEOMETRIES[str(entry["module"])] if entry.get("module") else None
        if module is not None:
            if slot in module_slots:
                static.append(Violation(0, "deck_conflict", f"two modules loaded in slot {slot}"))
            module_slots[slot] = module
        sx, sy = robot.slot_origins[slot]
        off = module.labware_offset if module else (0.0, 0.0, 0.0)
        placed[lw_id] = PlacedLabware(lw_id, slot, geom, module, (sx + off[0], sy + off[1], off[2]))
        occupancy.setdefault(slot, []).append(lw_id)

    for slot, ids in occupancy.items():
        if len(ids) > 1:
            static.append(Violation(0, "deck_conflict", f"slot {slot} holds more than one item: {sorted(ids)}"))
        if slot == robot.trash_slot and any(i != "trash" for i in ids):
            static.append(Violation(0, "deck_conflict", f"slot {slot} is reserved for the trash"))

    for slot, module in module_slots.items():
        if module.kind == "thermocycler":
            if slot != robot.thermocycler_home_slot:
                static.append(
                    Violation(0, "deck_conflict", f"thermocycler must be loaded in slot {robot.thermocycler_home_slot}, got {slot}")
                )
            for covered in sorted(robot.thermocycler_covered_slots - {slot}):
                if covered in occupancy:
                    static.append(
                        Violation(0, "deck_conflict", f"slot {covered} is covered by the thermocycler but holds {sorted(occupancy[covered])}")
                    )
        if module.kind == "heaterShaker":
            for adj in robot.adjacent(slot):
                if adj in module_slots:
                    static.append(Violation(0, "deck_conflict", f"module in slot {adj} is adjacent to the heater-shaker in slot {slot}"))
            for ew in robot.east_west(slot):
                for lw_id in occupancy.get(ew, ()):
                    lw = placed[lw_id]
                    if lw.geometry.load_name in HS_ALLOWED_ADJACENT_TALL_LABWARE:
                        continue
                    if lw.top_z >= HS_MAX_X_ADJACENT_ITEM_HEIGHT_MM:
                        static.append(
                            Violation(
                                0,
                                "deck_conflict",
                                f"{lw_id} in slot {ew} is {lw.top_z:g} mm tall, east/west of heater-shaker "
                                f"limit is < {HS_MAX_X_ADJACENT_ITEM_HEIGHT_MM:g} mm",
                            )
                        )

    for lw in placed.values():
        ox, oy, _ = lw.origin_xyz
        sx, sy = robot.slot_origins[lw.slot]
        if lw.module is not None and lw.module.kind == "thermocycler":
            covered = [robot.slot_origins[s] for s in robot.thermocycler_covered_slots]
            x0 = min(c[0] for c in covered)
            y0 = min(c[1] for c in covered)
            x1 = max(c[0] for c in covered) + SLOT_SIZE_MM[0]
            y1 = max(c[1] for c in covered) + SLOT_SIZE_MM[1]
            obstacles.append(Obstacle(f"{lw.labware_id}:module", x0, y0, x1, y1, lw.module.height_mm))
        elif lw.module is not None:
            obstacles.append(
                Obstacle(f"{lw.labware_id}:module", sx, sy, sx + SLOT_SIZE_MM[0], sy + SLOT_SIZE_MM[1], lw.module.height_mm)
            )
        obstacles.append(Obstacle(lw.labware_id, ox, oy, ox + lw.geometry.x_dim, oy + lw.geometry.y_dim, lw.top_z))

    tip_id = layout.get("tip_labware")
    tip_len = 0.0
    if tip_id is not None and tip_id in placed:
        tip_len = placed[tip_id].geometry.effective_tip_length_mm
    elif layout.get("tip_length_mm") is not None:
        tip_len = float(layout["tip_length_mm"])
    else:
        for lw in placed.values():
            if lw.geometry.category == "tipRack":
                tip_len = lw.geometry.effective_tip_length_mm
                break

    return DeckModel(robot, channels, placed, obstacles, tip_len, static)


def _loc_to_labware_well(loc: str) -> tuple[str, str]:
    prefix, _, well = loc.partition(":")
    if prefix == "res" and well.isdigit():
        return prefix, f"A{well}"
    if prefix == "trash":
        return "trash", "A1"
    return prefix, well


def segment_hits_box(
    p0: tuple[float, float], p1: tuple[float, float], box: tuple[float, float, float, float]
) -> bool:
    """Liang-Barsky test: does the closed XY segment p0->p1 intersect the closed box?"""
    x0, y0, x1, y1 = box
    t0, t1 = 0.0, 1.0
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    for p, q in ((-dx, p0[0] - x0), (dx, x1 - p0[0]), (-dy, p0[1] - y0), (dy, y1 - p0[1])):
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
            continue
        r = q / p
        if p < 0.0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return False
    return True


@dataclass(frozen=True)
class PlannedMove:
    step: int
    origin_xy: tuple[float, float]
    dest_xy: tuple[float, float]
    origin_labware: str
    dest_labware: str
    travel_z: float
    forced: bool
    tip_on: bool


_MOTION_OPS: frozenset[str] = frozenset({"pick_up_tip", "drop_tip", "aspirate", "dispense", "mix"})


def _nozzles_off_wells(geom: LabwareGeometry, well: str) -> list[int]:
    """1-based nozzle indices (A1 nozzle = 1) of an 8-channel that miss every well center by > 1 mm."""
    wx, wy = geom.wells[well]
    centers = geom.wells.values()
    missing = []
    for n in range(1, 8):
        ny = wy - 9.0 * n
        if not any(abs(cx - wx) <= 1.0 and abs(cy - ny) <= 1.0 for cx, cy in centers):
            missing.append(n + 1)
    return missing


def plan_moves(
    steps: Sequence[Mapping[str, Any]], model: DeckModel
) -> tuple[list[PlannedMove], list[Violation]]:
    """Resolve each pipette step to a well XY and assign the travel height of the move into it."""
    moves: list[PlannedMove] = []
    violations: list[Violation] = []
    prev: tuple[float, float, str] | None = None
    tip_on = False
    tip_index = 0
    highest_z = model.highest_z
    for i, step in enumerate(steps, 1):
        if type(step) is not dict and not isinstance(step, Mapping):
            continue
        op = step.get("op")
        if op not in _MOTION_OPS:
            continue
        if op == "pick_up_tip":
            loc = step.get("loc")
            if loc is None:
                loc = TIPRACK_COORDS[min(tip_index, len(TIPRACK_COORDS) - 1)]
                tip_index += 1
        elif op == "drop_tip":
            loc = "trash:1"
        else:
            loc = step.get("loc")
        if not isinstance(loc, str):
            continue
        lw_id, well = _loc_to_labware_well(loc)
        lw = model.labware.get(lw_id)
        if lw is None:
            violations.append(Violation(i, "deck_reachable", f"{loc} refers to labware {lw_id!r} not placed on the deck"))
            continue
        if well not in lw.geometry.wells:
            violations.append(Violation(i, "deck_reachable", f"well {well} does not exist in {lw.geometry.load_name}"))
            continue
        if model.channels == 8 and lw.geometry.category in ("wellPlate", "tipRack"):
            missing = _nozzles_off_wells(lw.geometry, well)
            if missing:
                violations.append(
                    Violation(
                        i,
                        "deck_reachable",
                        f"8-channel at {loc}: nozzles {missing} do not land on a well of {lw.geometry.load_name}",
                    )
                )
        dest_xy = lw.well_xy(well)
        if prev is not None:
            in_labware = prev[2] == lw_id
            max_tz = model.max_travel_z(tip_on)
            if "travel_z" in step:
                tz = float(step["travel_z"])
                forced = True
            else:
                forced = False
                if in_labware:
                    min_tz, margin = lw.top_z, ARC_IN_LABWARE_MARGIN_MM
                else:
                    min_tz, margin = highest_z, ARC_GENERAL_MARGIN_MM
                if max_tz is not None and min_tz + MINIMUM_Z_MARGIN_MM > max_tz:
                    violations.append(
                        Violation(
                            i,
                            "deck_reachable",
                            f"arc out of bounds: must clear {min_tz:g} mm but tip end can only rise to {max_tz:g} mm "
                            f"with a {model.tip_length_mm:g} mm tip",
                        )
                    )
                tz = min_tz + margin if max_tz is None else min(max_tz - MINIMUM_Z_MARGIN_MM, min_tz + margin)
            if max_tz is not None and forced and tz > max_tz + 1e-9:
                violations.append(
                    Violation(i, "deck_reachable", f"travel_z {tz:g} mm exceeds the reachable tip-end height {max_tz:g} mm")
                )
            moves.append(PlannedMove(i, (prev[0], prev[1]), dest_xy, prev[2], lw_id, tz, forced, tip_on))
        if op == "pick_up_tip":
            tip_on = True
        elif op == "drop_tip":
            tip_on = False
        prev = (dest_xy[0], dest_xy[1], lw_id)
    return moves, violations


def check_collisions(moves: Iterable[PlannedMove], model: DeckModel) -> list[Violation]:
    """Deny moves whose horizontal travel prism intersects an obstacle taller than the travel height."""
    out: list[Violation] = []
    span = MULTICHANNEL_SPAN_Y_MM if model.channels == 8 else 0.0
    r = TIP_RADIUS_MM
    highest_z = model.highest_z
    for mv in moves:
        if mv.travel_z >= highest_z:
            continue
        hits: list[str] = []
        for ob in model.obstacles:
            if ob.top_z <= mv.travel_z:
                continue
            expanded = (ob.x0 - r, ob.y0 - r, ob.x1 + r, ob.y1 + span + r)
            if segment_hits_box(mv.origin_xy, mv.dest_xy, expanded):
                hits.append(f"{ob.name} ({ob.top_z:g} mm)")
        if hits:
            out.append(
                Violation(
                    mv.step,
                    "no_collision",
                    f"travel at {mv.travel_z:g} mm from {mv.origin_labware} to {mv.dest_labware} crosses {', '.join(hits)}",
                )
            )
    return out


def check_multichannel_hs_access(steps: Sequence[Mapping[str, Any]], model: DeckModel) -> list[Violation]:
    """8-channel pipettes may not access non-tip-rack labware east/west of a heater-shaker."""
    if model.channels != 8:
        return []
    hs_slots = [lw.slot for lw in model.labware.values() if lw.module is not None and lw.module.kind == "heaterShaker"]
    blocked = {s for hs in hs_slots for s in model.robot.east_west(hs)}
    out: list[Violation] = []
    for i, step in enumerate(steps, 1):
        loc = step.get("loc") if isinstance(step, Mapping) else None  # only reached for 8-channel layouts
        if not isinstance(loc, str) or step.get("op") not in ("aspirate", "dispense", "mix"):
            continue
        lw = model.labware.get(_loc_to_labware_well(loc)[0])
        if lw is not None and lw.slot in blocked and lw.geometry.category != "tipRack":
            out.append(Violation(i, "deck_reachable", f"8-channel cannot access {loc} in slot {lw.slot} east/west of a heater-shaker"))
    return out


def check_deck(steps: Sequence[Any], layout: Mapping[str, Any]) -> list[Violation]:
    """Return structured deck deny reasons (`deck_conflict`, `deck_reachable`, `no_collision`)."""
    model = build_deck_model(layout)
    moves, reach = plan_moves(steps, model)
    return [
        *model.static_violations,
        *reach,
        *check_multichannel_hs_access(steps, model),
        *check_collisions(moves, model),
    ]


def strip_motion_keys(steps: Sequence[Any]) -> list[Any]:
    """Drop `travel_z` so steps validate against the unchanged core schema."""
    if not any(isinstance(s, Mapping) and "travel_z" in s for s in steps):
        return list(steps)
    return [
        {k: v for k, v in s.items() if k != "travel_z"} if isinstance(s, Mapping) else s for s in steps
    ]


_CATEGORY_TO_LOC_ID: dict[str, str] = {
    "tipRack": "tiprack",
    "reservoir": "res",
    "wellPlate": "plate",
    "tubeRack": "tubes",
    "trash": "trash",
}


def layout_from_deck_mapping(
    deck: Mapping[str, Any],
    *,
    channels: int = 1,
    robot: str = "OT-2",
) -> dict[str, Any]:
    """Build a `check_deck` layout from a compiled slot -> labware deck mapping.

    Accepts the `autolab-wire/v1` form (`{"3": {"load_name": ...}}`), the stepbot form
    (`{"plate": {"labware": ..., "slot": 3}}`) and bare load-name strings. Labware ids are
    derived from the Opentrons labware category so step locations such as `plate:A1` and `res:1`
    resolve, and any `module` key is preserved so the thermocycler and Heater-Shaker conflict
    rules apply.
    """
    labware: dict[str, dict[str, Any]] = {}
    tip_labware: str | None = None

    for raw_slot, raw_entry in deck.items():
        if isinstance(raw_entry, str):
            entry: dict[str, Any] = {"load_name": raw_entry}
        elif isinstance(raw_entry, Mapping):
            entry = dict(raw_entry)
        else:
            continue

        # The stepbot dialect names labware under `labware` and carries its own `slot`.
        load_name = entry.pop("labware", None) or entry.get("load_name")
        slot = str(entry.pop("slot", raw_slot))
        if load_name is None and "definition" not in entry:
            continue
        if load_name is not None:
            entry["load_name"] = str(load_name)

        geom = _resolve_labware_geometry(entry)
        base_id = _CATEGORY_TO_LOC_ID.get(geom.category, "labware")
        lw_id = base_id
        suffix = 2
        while lw_id in labware:
            lw_id = f"{base_id}{suffix}"
            suffix += 1

        placed = {k: v for k, v in entry.items() if k in ("load_name", "definition", "module")}
        placed["slot"] = slot
        labware[lw_id] = placed
        if geom.category == "tipRack" and tip_labware is None:
            tip_labware = lw_id

    layout: dict[str, Any] = {
        "robot": str(robot),
        "channels": int(channels),
        "labware": labware,
    }
    if tip_labware is not None:
        layout["tip_labware"] = tip_labware
    return layout


def rehearse_with_deck_gate(
    steps: Sequence[Any],
    layout: Mapping[str, Any],
    *,
    spec: DeckSpec = DEFAULT_DECK_SPEC,
) -> dict[str, Any]:
    """Run the core volume/tip gate and the deck gate; approve only if both approve."""
    core_steps = strip_motion_keys(list(steps))
    trace, end = rehearse(core_steps, spec=spec)
    core_ok, core_viol = verify(trace, end)
    deck_viol = check_deck(list(steps), layout)
    return {
        "approved": bool(core_ok and not deck_viol),
        "core_approved": core_ok,
        "deck_approved": not deck_viol,
        "violations": [*core_viol, *deck_viol],
        "deck_violations": deck_viol,
        "deck_rules_version": DECK_RULES_VERSION,
    }


def gated_batched_monte_carlo(
    steps: Sequence[Any],
    layout: Mapping[str, Any],
    *,
    spec: DeckSpec = DEFAULT_DECK_SPEC,
    **mc_kwargs: Any,
) -> dict[str, Any]:
    """Run `rehearse_batched_monte_carlo` only when the deck gate approves the plan."""
    deck_viol = check_deck(list(steps), layout)
    if deck_viol:
        return {
            "monte_carlo_skipped": True,
            "skip_reason": "deck_gate_denied",
            "hardware_gate_approved": False,
            "deck_violations": deck_viol,
        }
    from .batched_mc import rehearse_batched_monte_carlo

    out = rehearse_batched_monte_carlo(strip_motion_keys(list(steps)), spec=spec, **mc_kwargs)
    out["monte_carlo_skipped"] = False
    out["deck_violations"] = []
    return out


def default_serial_dilution_layout(robot: str = "OT-2") -> dict[str, Any]:
    """Layout used for the demo serial dilution: plate, reservoir and 300 uL tips on the front row."""
    slots = {"OT-2": ("1", "2", "3"), "Flex": ("D1", "D2", "C1")}[robot]
    return {
        "robot": robot,
        "channels": 1,
        "tip_labware": "tiprack",
        "labware": {
            "plate": {"slot": slots[0], "load_name": "corning_96_wellplate_360ul_flat"},
            "res": {"slot": slots[1], "load_name": "nest_12_reservoir_15ml"},
            "tiprack": {"slot": slots[2], "load_name": "opentrons_96_tiprack_300ul"},
        },
    }
