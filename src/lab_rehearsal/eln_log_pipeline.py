"""ELN Reaction & Bench Operation History Pipeline (`lab_rehearsal.eln_log_pipeline`).

Ingests real Electronic Lab Notebook (ELN) and structured reaction repositories:
  1. Chemotion ELN Archival Exports (`10.5281/zenodo.10577628` Case 001 &
     `10.5281/zenodo.10890293` Case 002 `export.json` / `.zip`, `CC-BY-4.0`),
  2. Chemotion Repository Public REST API (`/api/v1/public/reactions`),
  3. Open Reaction Database (`ORD`, `CC-BY-SA-4.0`) JSON reaction procedural logs.

Performs:
  - Stage 1: Fail-Closed Provenance, Revision (`Labimotion::ElementKlass`), Container Ancestry,
             Attachment Checksum, and SPDX License Gate (`CC BY` -> `CC-BY-4.0`,
             `CC BY-SA` -> `CC-BY-SA-4.0`, default-deny on missing/unlicensed records).
  - Stage 2: Chronological Bench-Step Extraction (`addition`, `heating_cooling`, `stirring`,
             `quench`, `extraction`, `evaporation`) & Mass/Volume Dosing Discrepancy Audit
             (`real_amount_value - target_amount_value`).
  - Stage 3: Digital-Twin Rehearsal Lowering into continuous vessel trajectories (liquid fill
             vs container capacity, solvent boiling-point headspace margins, quench exotherm
             hazards, and Antoine solvent evaporation losses) plus `lab_rehearsal.core`
             micro-step verification, emitting a fail-closed `ELNRehearsalReport`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .batched_mc import antoine_evaporation_rate_ul_per_min, resolve_solvent_profile
from .core import (
    DEFAULT_DILUENTS,
    DEFAULT_WASTE_LOCS,
    VOL_EPS,
    DeckSpec,
    protocol_hash,
    rehearse,
    verify,
)

# Standard atmospheric boiling points (deg C) and densities (g/mL) for common bench solvents
SOLVENT_PROPERTIES_DB: dict[str, tuple[float, float]] = {
    "pentane": (36.1, 0.626),
    "diethyl_ether": (34.6, 0.706),
    "ether": (34.6, 0.706),
    "et2o": (34.6, 0.706),
    "dichloromethane": (39.6, 1.325),
    "dcm": (39.6, 1.325),
    "ch2cl2": (39.6, 1.325),
    "acetone": (56.0, 0.784),
    "chloroform": (61.2, 1.489),
    "chcl3": (61.2, 1.489),
    "methanol": (64.7, 0.792),
    "meoh": (64.7, 0.792),
    "tetrahydrofuran": (66.0, 0.889),
    "thf": (66.0, 0.889),
    "hexane": (68.7, 0.655),
    "ethyl_acetate": (77.1, 0.902),
    "etoac": (77.1, 0.902),
    "ethanol": (78.4, 0.789),
    "etoh": (78.4, 0.789),
    "2-propanol": (82.5, 0.785),
    "isopropanol": (82.5, 0.785),
    "ipa": (82.5, 0.785),
    "acetonitrile": (81.6, 0.786),
    "mecn": (81.6, 0.786),
    "water": (100.0, 0.998),
    "h2o": (100.0, 0.998),
    "brine": (101.5, 1.190),
    "1,4-dioxane": (101.1, 1.033),
    "dioxane": (101.1, 1.033),
    "toluene": (110.6, 0.867),
    "1-butanol": (117.7, 0.810),
    "butanol": (117.7, 0.810),
    "chlorobenzene": (131.6, 1.106),
    "xylene": (138.4, 0.864),
    "dmf": (153.0, 0.944),
    "dimethylformamide": (153.0, 0.944),
    "dmso": (189.0, 1.100),
    "dimethyl_sulfoxide": (189.0, 1.100),
}

HIGH_EXOTHERM_REAGENTS: tuple[str, ...] = (
    "lialh4",
    "lithium aluminum hydride",
    "nah",
    "sodium hydride",
    "nabh4",
    "sodium borohydride",
    "n-buli",
    "butyllithium",
    "t-buli",
    "grignard",
    "mgbr",
    "socl2",
    "thionyl chloride",
    "pbr3",
    "pocl3",
    "oxalyl chloride",
    "h2so4",
    "sulfuric acid",
    "hcl",
    "tfa",
    "trifluoroacetic acid",
    "naoh",
    "koh",
    "h2o2",
    "hydrogen peroxide",
    "m-cpba",
)

LICENSE_SPDX_MAP: dict[str, tuple[str, bool]] = {
    "cc by": ("CC-BY-4.0", True),
    "cc-by": ("CC-BY-4.0", True),
    "cc by 4.0": ("CC-BY-4.0", True),
    "cc-by-4.0": ("CC-BY-4.0", True),
    "cc-by 4.0": ("CC-BY-4.0", True),
    "creative commons attribution 4.0": ("CC-BY-4.0", True),
    "cc by-sa": ("CC-BY-SA-4.0", True),
    "cc-by-sa": ("CC-BY-SA-4.0", True),
    "cc by-sa 4.0": ("CC-BY-SA-4.0", True),
    "cc-by-sa-4.0": ("CC-BY-SA-4.0", True),
    "cc-by-sa 4.0": ("CC-BY-SA-4.0", True),
    "cc0": ("CC0-1.0", True),
    "cc0-1.0": ("CC0-1.0", True),
    "cc0 1.0": ("CC0-1.0", True),
    "mit": ("MIT", True),
    "mit-license": ("MIT", True),
    "apache-2.0": ("Apache-2.0", True),
    "apache 2.0": ("Apache-2.0", True),
    "bsd-3-clause": ("BSD-3-Clause", True),
    "cc by-nc": ("CC-BY-NC-4.0", False),
    "cc-by-nc": ("CC-BY-NC-4.0", False),
    "cc-by-nc-4.0": ("CC-BY-NC-4.0", False),
    "cc by-nc 4.0": ("CC-BY-NC-4.0", False),
    "cc by-nc-sa": ("CC-BY-NC-SA-4.0", False),
    "cc-by-nc-sa-4.0": ("CC-BY-NC-SA-4.0", False),
}

_BP_NUMBER_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)")
_TEXT_VOL_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mL|ml|uL|ul|\u03bcL|\u00b5L|L)\b"
)
_TEXT_MASS_RE = re.compile(r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>mg|g|kg)\b")
_TEXT_TEMP_RE = re.compile(r"(?P<val>[+-]?\d+(?:\.\d+)?)\s*(?:\u00b0\s*)?C\b")
_TEXT_DUR_RE = re.compile(
    r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>min|mins|minutes?|h|hr|hrs|hours?|s|sec|secs)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Stage 1 Data Models: Provenance, Revision, Containers, Attachments, License
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenseGateResult:
    """Fail-closed SPDX license & embargo gate verdict for an ELN record."""

    passed: bool
    raw_license: str | None
    spdx_license: str
    commercial_use_ok: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "raw_license": self.raw_license,
            "spdx_license": self.spdx_license,
            "commercial_use_ok": self.commercial_use_ok,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ElementKlassRevision:
    """Chemotion `Labimotion::ElementKlass` schema revision metadata."""

    klass_id: str
    name: str
    label: str
    eln_version: str | None
    base_revision: str | None
    current_revision: int | None
    uuid: str | None
    released_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "klass_id": self.klass_id,
            "name": self.name,
            "label": self.label,
            "eln_version": self.eln_version,
            "base_revision": self.base_revision,
            "current_revision": self.current_revision,
            "uuid": self.uuid,
            "released_at": self.released_at,
        }


@dataclass(frozen=True)
class ContainerNode:
    """Node in a Chemotion `Container` hierarchical ancestry tree."""

    container_id: str
    parent_id: str | None
    ancestry: str
    path_ids: tuple[str, ...]
    depth: int
    container_type: str
    containable_id: str | None
    containable_type: str | None
    capacity_ml: float | None = None
    children_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "container_id": self.container_id,
            "parent_id": self.parent_id,
            "ancestry": self.ancestry,
            "path_ids": list(self.path_ids),
            "depth": self.depth,
            "container_type": self.container_type,
            "containable_id": self.containable_id,
            "containable_type": self.containable_type,
            "capacity_ml": self.capacity_ml,
            "children_ids": list(self.children_ids),
        }


@dataclass(frozen=True)
class AttachmentChecksumRecord:
    """Chemotion analytical `Attachment` checksum & archive verification record."""

    attachment_id: str
    filename: str
    identifier: str | None
    checksum: str | None
    attachable_id: str | None
    attachable_type: str | None
    filesize: int | None
    content_type: str | None
    archive_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attachment_id": self.attachment_id,
            "filename": self.filename,
            "identifier": self.identifier,
            "checksum": self.checksum,
            "attachable_id": self.attachable_id,
            "attachable_type": self.attachable_type,
            "filesize": self.filesize,
            "content_type": self.content_type,
            "archive_verified": self.archive_verified,
        }


@dataclass(frozen=True)
class ELNSampleRecord:
    """Parsed ELN sample with target vs real dosing and thermophysical properties."""

    sample_id: str
    short_label: str
    external_label: str
    name: str
    target_amount_value: float | None
    target_amount_unit: str
    real_amount_value: float | None
    real_amount_unit: str
    purity: float
    density_g_ml: float | None
    boiling_point_c: float | None
    deprecated_solvent: str
    solvent: str
    is_top_secret: bool
    smiles: str | None
    inchikey: str | None
    molecular_weight: float | None
    created_at: str | None
    updated_at: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "short_label": self.short_label,
            "external_label": self.external_label,
            "name": self.name,
            "target_amount_value": self.target_amount_value,
            "target_amount_unit": self.target_amount_unit,
            "real_amount_value": self.real_amount_value,
            "real_amount_unit": self.real_amount_unit,
            "purity": self.purity,
            "density_g_ml": self.density_g_ml,
            "boiling_point_c": self.boiling_point_c,
            "deprecated_solvent": self.deprecated_solvent,
            "solvent": self.solvent,
            "is_top_secret": self.is_top_secret,
            "smiles": self.smiles,
            "inchikey": self.inchikey,
            "molecular_weight": self.molecular_weight,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class DosingDiscrepancy:
    """Mass or volume discrepancy between planned (`target`) and weighed (`real`) dose."""

    sample_id: str
    label: str
    unit: str
    target_value: float | None
    real_value: float | None
    drift_value: float | None
    drift_pct: float | None
    issue: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "unit": self.unit,
            "target_value": self.target_value,
            "real_value": self.real_value,
            "drift_value": round(self.drift_value, 6) if self.drift_value is not None else None,
            "drift_pct": round(self.drift_pct, 4) if self.drift_pct is not None else None,
            "issue": self.issue,
        }


# ---------------------------------------------------------------------------
# Stage 2 & Stage 3 Data Models: Bench Steps, Trajectories & Rehearsal Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchOperationStep:
    """Chronological wet-lab bench operation extracted from an ELN or ORD record."""

    step_index: int
    op_type: str  # addition, heating_cooling, stirring, quench, extraction, evaporation
    reagent_label: str
    role: str = "reagent"
    volume_ml: float = 0.0
    mass_g: float = 0.0
    moles_mmol: float = 0.0
    temperature_c: float | None = None
    duration_s: float = 60.0
    solvent_name: str | None = None
    boiling_point_c: float | None = None
    is_sealed_or_reflux: bool = False
    is_dropwise: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "op_type": self.op_type,
            "reagent_label": self.reagent_label,
            "role": self.role,
            "volume_ml": round(self.volume_ml, 6),
            "mass_g": round(self.mass_g, 6),
            "moles_mmol": round(self.moles_mmol, 6),
            "temperature_c": self.temperature_c,
            "duration_s": round(self.duration_s, 3),
            "solvent_name": self.solvent_name,
            "boiling_point_c": self.boiling_point_c,
            "is_sealed_or_reflux": self.is_sealed_or_reflux,
            "is_dropwise": self.is_dropwise,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ELNReactionRecord:
    """Normalized reaction / sample bench history record ready for digital-twin rehearsal."""

    record_id: str
    name: str
    source_format: str  # chemotion_archive, chemotion_api, ord_json
    license_gate: LicenseGateResult
    vessel_capacity_ml: float
    steps: tuple[BenchOperationStep, ...]
    samples: tuple[ELNSampleRecord, ...] = ()
    dosing_discrepancies: tuple[DosingDiscrepancy, ...] = ()
    element_klasses: tuple[ElementKlassRevision, ...] = ()
    containers: tuple[ContainerNode, ...] = ()
    attachments: tuple[AttachmentChecksumRecord, ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "name": self.name,
            "source_format": self.source_format,
            "license_gate": self.license_gate.to_dict(),
            "vessel_capacity_ml": self.vessel_capacity_ml,
            "steps": [s.to_dict() for s in self.steps],
            "samples": [s.to_dict() for s in self.samples],
            "dosing_discrepancies": [d.to_dict() for d in self.dosing_discrepancies],
            "element_klasses": [ek.to_dict() for ek in self.element_klasses],
            "containers": [c.to_dict() for c in self.containers],
            "attachments": [a.to_dict() for a in self.attachments],
            "provenance": dict(self.provenance),
        }


@dataclass(frozen=True)
class VesselStateSnapshot:
    """Simulated vessel state after executing one bench operation."""

    step_index: int
    op_type: str
    liquid_volume_ml: float
    vessel_capacity_ml: float
    fill_fraction: float
    temperature_c: float
    active_solvent: str | None
    active_boiling_point_c: float | None
    boiling_point_margin_c: float | None
    quench_exotherm_delta_c: float
    evaporated_ml: float
    cumulative_evaporated_ml: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "op_type": self.op_type,
            "liquid_volume_ml": round(self.liquid_volume_ml, 6),
            "vessel_capacity_ml": round(self.vessel_capacity_ml, 4),
            "fill_fraction": round(self.fill_fraction, 6),
            "temperature_c": round(self.temperature_c, 3),
            "active_solvent": self.active_solvent,
            "active_boiling_point_c": self.active_boiling_point_c,
            "boiling_point_margin_c": (
                round(self.boiling_point_margin_c, 3)
                if self.boiling_point_margin_c is not None
                else None
            ),
            "quench_exotherm_delta_c": round(self.quench_exotherm_delta_c, 3),
            "evaporated_ml": round(self.evaporated_ml, 6),
            "cumulative_evaporated_ml": round(self.cumulative_evaporated_ml, 6),
        }


@dataclass(frozen=True)
class RehearsalHazard:
    """Safety, capacity, boiling-point, exotherm, dosing, or provenance hazard."""

    step_index: int
    rule: str
    severity: str  # "blocking" | "warning"
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "rule": self.rule,
            "severity": self.severity,
            "message": self.message,
        }


@dataclass(frozen=True)
class ELNRehearsalReport:
    """Fail-closed pre-automation rehearsal report for an ELN reaction record."""

    record_id: str
    record_name: str
    source_format: str
    approved_for_automation: bool
    license_gate: LicenseGateResult
    vessel_capacity_ml: float
    peak_volume_ml: float
    peak_fill_fraction: float
    min_boiling_point_margin_c: float | None
    max_quench_exotherm_delta_c: float
    total_evaporated_ml: float
    dosing_discrepancies: tuple[DosingDiscrepancy, ...]
    trajectory: tuple[VesselStateSnapshot, ...]
    hazards: tuple[RehearsalHazard, ...]
    core_verify_passed: bool
    core_violations: tuple[dict[str, Any], ...]
    lowered_protocol_hash: str
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def blocking_hazards(self) -> tuple[RehearsalHazard, ...]:
        return tuple(h for h in self.hazards if h.severity == "blocking")

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "record_name": self.record_name,
            "source_format": self.source_format,
            "approved_for_automation": self.approved_for_automation,
            "license_gate": self.license_gate.to_dict(),
            "vessel_capacity_ml": round(self.vessel_capacity_ml, 4),
            "peak_volume_ml": round(self.peak_volume_ml, 6),
            "peak_fill_fraction": round(self.peak_fill_fraction, 6),
            "min_boiling_point_margin_c": (
                round(self.min_boiling_point_margin_c, 3)
                if self.min_boiling_point_margin_c is not None
                else None
            ),
            "max_quench_exotherm_delta_c": round(self.max_quench_exotherm_delta_c, 3),
            "total_evaporated_ml": round(self.total_evaporated_ml, 6),
            "dosing_discrepancies": [d.to_dict() for d in self.dosing_discrepancies],
            "trajectory": [t.to_dict() for t in self.trajectory],
            "hazards": [h.to_dict() for h in self.hazards],
            "core_verify_passed": self.core_verify_passed,
            "core_violations": [dict(v) for v in self.core_violations],
            "lowered_protocol_hash": self.lowered_protocol_hash,
            "provenance": dict(self.provenance),
        }


# ---------------------------------------------------------------------------
# Stage 1 Helpers: License Normalization, Boiling-Point & Quill Delta Parsers
# ---------------------------------------------------------------------------


def evaluate_eln_license_gate(
    raw_license: str | None,
    *,
    require_commercial_ok: bool = True,
    is_top_secret: bool = False,
) -> LicenseGateResult:
    """Evaluate per-record license & confidentiality gate (fail-closed default-deny)."""
    if is_top_secret:
        return LicenseGateResult(
            passed=False,
            raw_license=raw_license,
            spdx_license="NOASSERTION",
            commercial_use_ok=False,
            reason="top_secret_record_blocked",
        )
    if raw_license is None or not str(raw_license).strip():
        return LicenseGateResult(
            passed=False,
            raw_license=raw_license,
            spdx_license="NOASSERTION",
            commercial_use_ok=False,
            reason="missing_license",
        )
    cleaned = re.sub(r"\s+", " ", str(raw_license).strip().lower())
    if cleaned in ("noassertion", "none", "null", "unknown", "unlicensed", "proprietary", "all rights reserved"):
        return LicenseGateResult(
            passed=False,
            raw_license=raw_license,
            spdx_license="NOASSERTION",
            commercial_use_ok=False,
            reason="unlicensed_or_proprietary",
        )
    mapped = LICENSE_SPDX_MAP.get(cleaned)
    if mapped is None:
        return LicenseGateResult(
            passed=False,
            raw_license=raw_license,
            spdx_license="NOASSERTION",
            commercial_use_ok=False,
            reason=f"unrecognized_license:{raw_license}",
        )
    spdx, comm_ok = mapped
    if require_commercial_ok and not comm_ok:
        return LicenseGateResult(
            passed=False,
            raw_license=raw_license,
            spdx_license=spdx,
            commercial_use_ok=False,
            reason=f"non_commercial_license_blocked:{spdx}",
        )
    return LicenseGateResult(
        passed=True,
        raw_license=raw_license,
        spdx_license=spdx,
        commercial_use_ok=comm_ok,
        reason="verified_open_license",
    )


def parse_chemotion_boiling_point_c(raw: Any) -> float | None:
    """Parse Chemotion range strings like ``'116.0..118.0'`` or ``'34.6...Infinity'``."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text or text == "-Infinity...Infinity":
        return None
    cleaned = text.replace("-Infinity", "").replace("Infinity", "")
    nums = [float(m) for m in _BP_NUMBER_RE.findall(cleaned)]
    finite = [x for x in nums if -200.0 <= x <= 600.0]
    if not finite:
        return None
    return min(finite)


def lookup_solvent_properties(name: str | None) -> tuple[float | None, float | None]:
    """Return `(boiling_point_c, density_g_ml)` for a known solvent string."""
    if not name:
        return None, None
    norm = re.sub(r"[^a-z0-9,-]+", "_", name.strip().lower()).strip("_")
    if norm in SOLVENT_PROPERTIES_DB:
        return SOLVENT_PROPERTIES_DB[norm]
    for key, (bp_c, dens) in SOLVENT_PROPERTIES_DB.items():
        if key in norm:
            return bp_c, dens
    return None, None


def _extract_quill_text(raw: Any) -> str:
    """Extract plain text from Chemotion Quill Delta `{'ops': [{'insert': '...'}]}` objects."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, Mapping):
        ops = raw.get("ops")
        if isinstance(ops, Sequence):
            parts = [
                str(op.get("insert", ""))
                for op in ops
                if isinstance(op, Mapping) and isinstance(op.get("insert"), str)
            ]
            return "".join(parts).strip()
        if raw.get("userText"):
            return str(raw["userText"]).strip()
    if isinstance(raw, Sequence):
        return " ".join(_extract_quill_text(item) for item in raw if item).strip()
    return str(raw).strip()


def _unit_to_grams_or_ml(
    value: float | None,
    unit: str,
    density_g_ml: float | None = None,
) -> tuple[float, float]:
    """Convert `(value, unit)` into `(mass_g, volume_ml)` using density when available."""
    if value is None or not math.isfinite(value) or value <= 0.0:
        return 0.0, 0.0
    u = unit.strip().lower()
    eff_dens = density_g_ml if (density_g_ml is not None and density_g_ml > 0.05) else 1.0
    if u in ("g", "gram", "grams"):
        return value, value / eff_dens
    if u in ("mg", "milligram", "milligrams"):
        g = value * 1e-3
        return g, g / eff_dens
    if u in ("kg", "kilogram", "kilograms"):
        g = value * 1e3
        return g, g / eff_dens
    if u in ("ug", "\u03bcg", "\u00b5g", "microgram", "micrograms"):
        g = value * 1e-6
        return g, g / eff_dens
    if u in ("ml", "milliliter", "milliliters"):
        return value * eff_dens, value
    if u in ("ul", "\u03bcl", "\u00b5l", "microliter", "microliters"):
        ml = value * 1e-3
        return ml * eff_dens, ml
    if u in ("l", "liter", "liters"):
        ml = value * 1e3
        return ml * eff_dens, ml
    return value, value / eff_dens


def audit_sample_dosing(
    sample: ELNSampleRecord,
    *,
    max_dosing_drift_pct: float = 10.0,
) -> DosingDiscrepancy:
    """Compute `real_amount_value - target_amount_value` dosing drift and flag anomalies."""
    t_val = sample.target_amount_value
    r_val = sample.real_amount_value
    t_unit = sample.target_amount_unit or "g"
    r_unit = sample.real_amount_unit or t_unit

    # Align real_value to target_unit when both are mass or both are volume
    aligned_real: float | None = r_val
    if r_val is not None and r_unit.lower() != t_unit.lower():
        t_g, t_ml = _unit_to_grams_or_ml(1.0, t_unit, sample.density_g_ml)
        r_g, r_ml = _unit_to_grams_or_ml(r_val, r_unit, sample.density_g_ml)
        if t_unit.lower() in ("g", "mg", "kg") and t_g > 0:
            aligned_real = r_g / t_g
        elif t_unit.lower() in ("ml", "ul", "\u03bcl", "\u00b5l", "l") and t_ml > 0:
            aligned_real = r_ml / t_ml

    drift_val: float | None = None
    drift_pct: float | None = None
    issues: list[str] = []

    if t_val is not None and t_val > 0.0 and aligned_real is None:
        issues.append("unrecorded_real_amount")
    elif t_val is not None and aligned_real is not None:
        drift_val = aligned_real - t_val
        if t_val > 0.0:
            drift_pct = (drift_val / t_val) * 100.0
            if abs(drift_pct) > max_dosing_drift_pct:
                issues.append(
                    f"excessive_dosing_drift:{drift_pct:+.2f}%>{max_dosing_drift_pct:.1f}%"
                )

    if sample.deprecated_solvent:
        issues.append(f"deprecated_solvent_field:{sample.deprecated_solvent}")

    label = sample.short_label or sample.external_label or sample.name or sample.sample_id
    return DosingDiscrepancy(
        sample_id=sample.sample_id,
        label=label,
        unit=t_unit,
        target_value=t_val,
        real_value=aligned_real,
        drift_value=drift_val,
        drift_pct=drift_pct,
        issue=";".join(issues) if issues else None,
    )


def build_container_ancestry_tree(
    raw_containers: Mapping[str, Mapping[str, Any]],
) -> tuple[ContainerNode, ...]:
    """Reconstruct Chemotion `Container` parent/ancestry hierarchy."""
    children_map: dict[str, list[str]] = defaultdict(list)
    parsed_raw: dict[str, tuple[str | None, str, tuple[str, ...], Mapping[str, Any]]] = {}

    for cid, cdata in raw_containers.items():
        if not isinstance(cdata, Mapping):
            continue
        ancestry = str(cdata.get("ancestry") or "").strip("/")
        path_ids = tuple(p for p in ancestry.split("/") if p)
        parent_id_raw = cdata.get("parent_id")
        parent_id = (
            str(parent_id_raw)
            if parent_id_raw
            else (path_ids[-1] if path_ids else None)
        )
        if parent_id:
            children_map[parent_id].append(str(cid))
        parsed_raw[str(cid)] = (parent_id, ancestry, path_ids, cdata)

    nodes: list[ContainerNode] = []
    for cid, (parent_id, ancestry, path_ids, cdata) in parsed_raw.items():
        ext_meta = cdata.get("extended_metadata")
        cap_ml: float | None = None
        if isinstance(ext_meta, Mapping):
            for key in ("capacity_ml", "max_volume_ml", "volume_ml"):
                if ext_meta.get(key) is not None:
                    cap_ml = float(ext_meta[key])
                    break
        nodes.append(
            ContainerNode(
                container_id=cid,
                parent_id=parent_id,
                ancestry=ancestry,
                path_ids=path_ids,
                depth=len(path_ids),
                container_type=str(cdata.get("container_type") or cdata.get("name") or "root"),
                containable_id=(
                    str(cdata["containable_id"]) if cdata.get("containable_id") else None
                ),
                containable_type=(
                    str(cdata["containable_type"]) if cdata.get("containable_type") else None
                ),
                capacity_ml=cap_ml,
                children_ids=tuple(sorted(children_map.get(cid, ()))),
            )
        )
    nodes.sort(key=lambda n: (n.depth, n.container_id))
    return tuple(nodes)


# ---------------------------------------------------------------------------
# Parser 1: Chemotion ELN Archival Exports (`export.json` / `.zip`)
# ---------------------------------------------------------------------------


def _parse_manifest_checksums(description_txt: str) -> dict[str, str]:
    """Parse `<hex_digest> <relative_path>` lines from Chemotion `description.txt`."""
    out: dict[str, str] = {}
    for ln in description_txt.splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2 and re.fullmatch(r"[0-9a-fA-F]{32,64}", parts[0]):
            out[parts[1].strip()] = parts[0].lower()
    return out


def _extract_steps_from_chemotion_narrative(
    narrative: str,
    *,
    start_index: int,
    default_solvent: str | None,
) -> list[BenchOperationStep]:
    """Extract bench steps (`quench`, `extraction`, `evaporation`, `stirring`) from ELN prose."""
    if not narrative.strip():
        return []
    steps: list[BenchOperationStep] = []
    idx = start_index
    sentences = [s.strip() for s in re.split(r"[.;\n]+", narrative) if s.strip()]
    for sent in sentences:
        low = sent.lower()
        vol_m = _TEXT_VOL_RE.search(sent)
        vol_ml = 0.0
        if vol_m:
            v = float(vol_m.group("val"))
            u = vol_m.group("unit").lower()
            vol_ml = v * 1000.0 if u == "l" else (v * 0.001 if "ul" in u or "\u03bcl" in u or "\u00b5l" in u else v)
        temp_m = _TEXT_TEMP_RE.search(sent)
        temp_c = float(temp_m.group("val")) if temp_m else (0.0 if "ice bath" in low else None)
        dur_m = _TEXT_DUR_RE.search(sent)
        dur_s = 300.0
        if dur_m:
            dv = float(dur_m.group("val"))
            du = dur_m.group("unit").lower()
            dur_s = dv * 3600.0 if du.startswith("h") else (dv * 60.0 if du.startswith("m") else dv)
        dropwise = "dropwise" in low or "slowly" in low

        if "quench" in low:
            steps.append(
                BenchOperationStep(
                    step_index=idx,
                    op_type="quench",
                    reagent_label="aqueous_quench",
                    role="quench",
                    volume_ml=vol_ml if vol_ml > 0 else 10.0,
                    temperature_c=temp_c,
                    duration_s=dur_s,
                    solvent_name="water",
                    boiling_point_c=100.0,
                    is_dropwise=dropwise,
                    notes=sent,
                )
            )
            idx += 1
        elif any(k in low for k in ("extract", "wash with", "separatory", "partition")):
            steps.append(
                BenchOperationStep(
                    step_index=idx,
                    op_type="extraction",
                    reagent_label=default_solvent or "extraction_solvent",
                    role="workup_solvent",
                    volume_ml=vol_ml if vol_ml > 0 else 15.0,
                    temperature_c=temp_c,
                    duration_s=dur_s,
                    solvent_name=default_solvent,
                    notes=sent,
                )
            )
            idx += 1
        elif any(k in low for k in ("evaporat", "rotavap", "concentrat", "in vacuo", "reduced pressure")):
            steps.append(
                BenchOperationStep(
                    step_index=idx,
                    op_type="evaporation",
                    reagent_label=default_solvent or "solvent_removal",
                    role="evaporation",
                    volume_ml=vol_ml,
                    temperature_c=temp_c if temp_c is not None else 40.0,
                    duration_s=dur_s,
                    solvent_name=default_solvent,
                    notes=sent,
                )
            )
            idx += 1
        elif any(k in low for k in ("reflux", "heat", "cool")):
            steps.append(
                BenchOperationStep(
                    step_index=idx,
                    op_type="heating_cooling",
                    reagent_label="thermal_control",
                    role="condition",
                    temperature_c=temp_c if temp_c is not None else (80.0 if "reflux" in low else 25.0),
                    duration_s=dur_s,
                    solvent_name=default_solvent,
                    is_sealed_or_reflux=("reflux" in low or "sealed" in low),
                    notes=sent,
                )
            )
            idx += 1
        elif "stir" in low:
            steps.append(
                BenchOperationStep(
                    step_index=idx,
                    op_type="stirring",
                    reagent_label="stir_reaction",
                    role="condition",
                    temperature_c=temp_c,
                    duration_s=dur_s,
                    solvent_name=default_solvent,
                    notes=sent,
                )
            )
            idx += 1
    return steps


def parse_chemotion_archive(
    source: Mapping[str, Any] | str | Path,
    *,
    archive_license: str | None = "CC-BY-4.0",
    default_vessel_capacity_ml: float = 100.0,
    max_dosing_drift_pct: float = 10.0,
    require_commercial_ok: bool = True,
) -> list[ELNReactionRecord]:
    """Parse a Chemotion ELN archival `.zip` or `export.json` (`10.5281/zenodo.10577628` / `10890293`)."""
    manifest_hashes: dict[str, str] = {}
    zip_member_digests: dict[str, tuple[str, str]] = {}
    source_label = "chemotion_export"

    if isinstance(source, (str, Path)) and not str(source).lstrip().startswith("{"):
        path = Path(source)
        source_label = path.stem
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as zf:
                raw_data = json.loads(zf.read("export.json").decode("utf-8"))
                if "description.txt" in zf.namelist():
                    manifest_hashes = _parse_manifest_checksums(
                        zf.read("description.txt").decode("utf-8", errors="replace")
                    )
                for m_name in zf.namelist():
                    if m_name.startswith("attachments/") and not m_name.endswith("/"):
                        blob = zf.read(m_name)
                        zip_member_digests[Path(m_name).name] = (
                            hashlib.md5(blob).hexdigest(),
                            hashlib.sha256(blob).hexdigest(),
                        )
        else:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
    elif isinstance(source, str):
        raw_data = json.loads(source)
    else:
        raw_data = dict(source)

    if not isinstance(raw_data, Mapping):
        raise TypeError("Chemotion export payload must be a JSON object.")

    prov_block = raw_data.get("_provenance") if isinstance(raw_data.get("_provenance"), Mapping) else {}
    eff_license = (
        raw_data.get("license")
        or (prov_block.get("license") if isinstance(prov_block, Mapping) else None)
        or archive_license
    )

    # 1. Labimotion::ElementKlass revisions
    klasses: list[ElementKlassRevision] = []
    raw_klasses = raw_data.get("Labimotion::ElementKlass") or {}
    if isinstance(raw_klasses, Mapping):
        for kid, krec in raw_klasses.items():
            if not isinstance(krec, Mapping):
                continue
            pt = krec.get("properties_template") or krec.get("properties_release") or {}
            eln_meta = pt.get("eln") if isinstance(pt, Mapping) else {}
            if not isinstance(eln_meta, Mapping):
                eln_meta = {}
            cur_rev = eln_meta.get("current_revision")
            klasses.append(
                ElementKlassRevision(
                    klass_id=str(kid),
                    name=str(krec.get("name") or ""),
                    label=str(krec.get("label") or ""),
                    eln_version=str(eln_meta["version"]) if eln_meta.get("version") is not None else None,
                    base_revision=(
                        str(eln_meta["base_revision"])
                        if eln_meta.get("base_revision") is not None
                        else None
                    ),
                    current_revision=int(cur_rev) if isinstance(cur_rev, int) else None,
                    uuid=str(krec["uuid"]) if krec.get("uuid") else None,
                    released_at=str(krec["released_at"]) if krec.get("released_at") else None,
                )
            )

    # 2. Molecules & Samples
    molecules: dict[str, Mapping[str, Any]] = {}
    if isinstance(raw_data.get("Molecule"), Mapping):
        for mid, mrec in raw_data["Molecule"].items():
            if isinstance(mrec, Mapping):
                molecules[str(mid)] = mrec

    samples_by_id: dict[str, ELNSampleRecord] = {}
    discrepancies_by_id: dict[str, DosingDiscrepancy] = {}
    raw_samples = raw_data.get("Sample") or {}
    if isinstance(raw_samples, Mapping):
        for sid, srec in raw_samples.items():
            if not isinstance(srec, Mapping):
                continue
            mol = molecules.get(str(srec.get("molecule_id") or ""), {})
            dens_raw = srec.get("density")
            if dens_raw in (None, 0, 0.0, ""):
                dens_raw = mol.get("density")
            dens = float(dens_raw) if isinstance(dens_raw, (int, float)) and float(dens_raw) > 0 else None

            bp_c = parse_chemotion_boiling_point_c(srec.get("boiling_point"))
            if bp_c is None:
                bp_c = parse_chemotion_boiling_point_c(mol.get("boiling_point"))

            mw_raw = srec.get("molecular_mass") or mol.get("molecular_weight")
            mw = float(mw_raw) if isinstance(mw_raw, (int, float)) and float(mw_raw) > 0 else None

            t_amt = srec.get("target_amount_value")
            r_amt = srec.get("real_amount_value")
            purity_raw = srec.get("purity")
            sample_obj = ELNSampleRecord(
                sample_id=str(sid),
                short_label=str(srec.get("short_label") or ""),
                external_label=str(srec.get("external_label") or ""),
                name=str(srec.get("name") or mol.get("iupac_name") or ""),
                target_amount_value=float(t_amt) if isinstance(t_amt, (int, float)) else None,
                target_amount_unit=str(srec.get("target_amount_unit") or "g"),
                real_amount_value=float(r_amt) if isinstance(r_amt, (int, float)) else None,
                real_amount_unit=str(srec.get("real_amount_unit") or "g"),
                purity=float(purity_raw) if isinstance(purity_raw, (int, float)) else 1.0,
                density_g_ml=dens,
                boiling_point_c=bp_c,
                deprecated_solvent=str(srec.get("deprecated_solvent") or ""),
                solvent=str(srec.get("solvent") or ""),
                is_top_secret=bool(srec.get("is_top_secret", False)),
                smiles=str(mol["cano_smiles"]) if mol.get("cano_smiles") else None,
                inchikey=str(mol["inchikey"]) if mol.get("inchikey") else None,
                molecular_weight=mw,
                created_at=str(srec["created_at"]) if srec.get("created_at") else None,
                updated_at=str(srec["updated_at"]) if srec.get("updated_at") else None,
            )
            samples_by_id[str(sid)] = sample_obj
            discrepancies_by_id[str(sid)] = audit_sample_dosing(
                sample_obj, max_dosing_drift_pct=max_dosing_drift_pct
            )

    # 3. Container ancestry & Attachment checksums
    raw_containers = raw_data.get("Container") if isinstance(raw_data.get("Container"), Mapping) else {}
    containers = build_container_ancestry_tree(raw_containers)

    attachments: list[AttachmentChecksumRecord] = []
    raw_atts = raw_data.get("Attachment") or {}
    if isinstance(raw_atts, Mapping):
        for aid, arec in raw_atts.items():
            if not isinstance(arec, Mapping):
                continue
            ident = str(arec["identifier"]) if arec.get("identifier") else None
            fname = str(arec.get("filename") or "")
            expected_chk = str(arec["checksum"]).lower() if arec.get("checksum") else None
            verified: bool | None = None
            if expected_chk:
                for cand_name in (fname, f"{ident}{Path(fname).suffix}" if ident else ""):
                    if cand_name and cand_name in zip_member_digests:
                        md5_h, sha256_h = zip_member_digests[cand_name]
                        verified = expected_chk in (md5_h, sha256_h)
                        break
                    for m_path, m_digest in manifest_hashes.items():
                        if cand_name and m_path.endswith(cand_name):
                            verified = expected_chk == m_digest
                            break
            fsize = arec.get("filesize")
            attachments.append(
                AttachmentChecksumRecord(
                    attachment_id=str(aid),
                    filename=fname,
                    identifier=ident,
                    checksum=expected_chk,
                    attachable_id=str(arec["attachable_id"]) if arec.get("attachable_id") else None,
                    attachable_type=(
                        str(arec["attachable_type"]) if arec.get("attachable_type") else None
                    ),
                    filesize=int(fsize) if isinstance(fsize, int) else None,
                    content_type=str(arec["content_type"]) if arec.get("content_type") else None,
                    archive_verified=verified,
                )
            )

    # 4. Extract Reaction records if present, otherwise synthesize bench sample-prep history
    raw_reactions = raw_data.get("Reaction") if isinstance(raw_data.get("Reaction"), Mapping) else {}
    records: list[ELNReactionRecord] = []

    if raw_reactions:
        join_roles = (
            ("ReactionsStartingMaterialSample", "starting_material"),
            ("ReactionsReactantSample", "reactant"),
            ("ReactionsSolventSample", "solvent"),
            ("ReactionsPurificationSolventSample", "workup_solvent"),
            ("ReactionsProductSample", "product"),
        )
        links_by_rxn: dict[str, list[tuple[str, str, Mapping[str, Any]]]] = defaultdict(list)
        for table_name, role_label in join_roles:
            t_map = raw_data.get(table_name)
            if isinstance(t_map, Mapping):
                for jrec in t_map.values():
                    if isinstance(jrec, Mapping) and jrec.get("reaction_id") and jrec.get("sample_id"):
                        links_by_rxn[str(jrec["reaction_id"])].append(
                            (role_label, str(jrec["sample_id"]), jrec)
                        )

        for rxn_id, rxn in raw_reactions.items():
            if not isinstance(rxn, Mapping):
                continue
            rxn_samples: list[ELNSampleRecord] = []
            rxn_discs: list[DosingDiscrepancy] = []
            steps: list[BenchOperationStep] = []
            step_idx = 0

            rxn_solvent = str(rxn.get("solvent") or "").strip() or None
            rxn_bp, _ = lookup_solvent_properties(rxn_solvent)

            for role_label, sid, jrec in links_by_rxn.get(str(rxn_id), ()):
                samp = samples_by_id.get(sid)
                if samp is None:
                    continue
                rxn_samples.append(samp)
                rxn_discs.append(discrepancies_by_id[sid])
                if role_label == "product":
                    continue
                used_amt = samp.real_amount_value if samp.real_amount_value is not None else samp.target_amount_value
                used_unit = samp.real_amount_unit if samp.real_amount_value is not None else samp.target_amount_unit
                s_bp, s_dens = lookup_solvent_properties(samp.name or samp.solvent or samp.deprecated_solvent)
                eff_dens = samp.density_g_ml or s_dens
                eff_bp = samp.boiling_point_c if samp.boiling_point_c is not None else s_bp
                mass_g, vol_ml = _unit_to_grams_or_ml(used_amt, used_unit, eff_dens)
                if vol_ml <= 0.0 and mass_g > 0.0:
                    vol_ml = mass_g
                moles_mmol = (
                    (mass_g / samp.molecular_weight) * 1000.0
                    if (samp.molecular_weight and samp.molecular_weight > 0 and mass_g > 0)
                    else 0.0
                )

                op_t = "extraction" if role_label == "workup_solvent" else "addition"
                solv_tag = (
                    (samp.name or samp.short_label)
                    if role_label in ("solvent", "workup_solvent")
                    else (samp.solvent or samp.deprecated_solvent or rxn_solvent)
                )
                if rxn_solvent is None and role_label == "solvent":
                    rxn_solvent = solv_tag
                    rxn_bp = eff_bp
                steps.append(
                    BenchOperationStep(
                        step_index=step_idx,
                        op_type=op_t,
                        reagent_label=samp.short_label or samp.name or sid,
                        role=role_label,
                        volume_ml=max(vol_ml, 0.1),
                        mass_g=mass_g,
                        moles_mmol=moles_mmol,
                        boiling_point_c=eff_bp,
                        solvent_name=solv_tag,
                        is_dropwise=bool(jrec.get("dropwise", False)),
                    )
                )
                step_idx += 1

            # Temperature & duration condition steps
            temp_field = rxn.get("temperature")
            rxn_temp_c: float | None = None
            if isinstance(temp_field, Mapping):
                ut = str(temp_field.get("userText") or "")
                m_t = _BP_NUMBER_RE.search(ut)
                if m_t:
                    rxn_temp_c = float(m_t.group(1))
                elif isinstance(temp_field.get("data"), Sequence) and temp_field["data"]:
                    first_d = temp_field["data"][0]
                    if isinstance(first_d, Mapping) and first_d.get("value") is not None:
                        rxn_temp_c = float(first_d["value"])
            elif isinstance(temp_field, (int, float)):
                rxn_temp_c = float(temp_field)
            elif isinstance(temp_field, str) and temp_field.strip():
                m_t = _BP_NUMBER_RE.search(temp_field)
                if m_t:
                    rxn_temp_c = float(m_t.group(1))

            dur_s = 3600.0
            dur_raw = str(rxn.get("duration") or "")
            dur_m = _TEXT_DUR_RE.search(dur_raw)
            if dur_m:
                dv = float(dur_m.group("val"))
                du = dur_m.group("unit").lower()
                dur_s = dv * 3600.0 if du.startswith("h") else (dv * 60.0 if du.startswith("m") else dv)

            desc_text = _extract_quill_text(rxn.get("description"))
            obs_text = _extract_quill_text(rxn.get("observation"))
            combined_prose = f"{desc_text}. {obs_text}".strip(". ")

            if rxn_temp_c is not None and abs(rxn_temp_c - 25.0) > 1e-3:
                steps.append(
                    BenchOperationStep(
                        step_index=step_idx,
                        op_type="heating_cooling",
                        reagent_label="reaction_temperature",
                        role="condition",
                        temperature_c=rxn_temp_c,
                        duration_s=min(dur_s, 600.0),
                        solvent_name=rxn_solvent,
                        boiling_point_c=rxn_bp,
                        is_sealed_or_reflux=("reflux" in combined_prose.lower() or "sealed" in combined_prose.lower()),
                    )
                )
                step_idx += 1

            steps.append(
                BenchOperationStep(
                    step_index=step_idx,
                    op_type="stirring",
                    reagent_label="reaction_stir",
                    role="condition",
                    temperature_c=rxn_temp_c if rxn_temp_c is not None else 25.0,
                    duration_s=dur_s,
                    solvent_name=rxn_solvent,
                    boiling_point_c=rxn_bp,
                    is_sealed_or_reflux=("reflux" in combined_prose.lower() or "sealed" in combined_prose.lower()),
                )
            )
            step_idx += 1

            prose_steps = _extract_steps_from_chemotion_narrative(
                combined_prose, start_index=step_idx, default_solvent=rxn_solvent
            )
            steps.extend(prose_steps)
            step_idx += len(prose_steps)

            purif = rxn.get("purification")
            if isinstance(purif, Sequence) and not isinstance(purif, str):
                for p_item in purif:
                    p_low = str(p_item).lower()
                    if "extract" in p_low and not any(s.op_type == "extraction" for s in prose_steps):
                        steps.append(
                            BenchOperationStep(
                                step_index=step_idx,
                                op_type="extraction",
                                reagent_label=rxn_solvent or "workup_extraction",
                                role="workup",
                                volume_ml=15.0,
                                duration_s=300.0,
                                solvent_name=rxn_solvent,
                                boiling_point_c=rxn_bp,
                            )
                        )
                        step_idx += 1
                    elif any(k in p_low for k in ("evaporat", "concentrat", "distill")) and not any(
                        s.op_type == "evaporation" for s in prose_steps
                    ):
                        steps.append(
                            BenchOperationStep(
                                step_index=step_idx,
                                op_type="evaporation",
                                reagent_label=rxn_solvent or "rotavap_concentration",
                                role="workup",
                                temperature_c=40.0,
                                duration_s=600.0,
                                solvent_name=rxn_solvent,
                                boiling_point_c=rxn_bp,
                            )
                        )
                        step_idx += 1

            any_secret = any(s.is_top_secret for s in rxn_samples)
            gate = evaluate_eln_license_gate(
                str(rxn.get("license") or eff_license) if (rxn.get("license") or eff_license) else None,
                require_commercial_ok=require_commercial_ok,
                is_top_secret=any_secret,
            )
            cap_candidates = [c.capacity_ml for c in containers if c.capacity_ml is not None]
            vessel_cap = cap_candidates[0] if cap_candidates else default_vessel_capacity_ml

            records.append(
                ELNReactionRecord(
                    record_id=str(rxn_id),
                    name=str(rxn.get("short_label") or rxn.get("name") or rxn_id),
                    source_format="chemotion_archive",
                    license_gate=gate,
                    vessel_capacity_ml=vessel_cap,
                    steps=tuple(steps),
                    samples=tuple(rxn_samples),
                    dosing_discrepancies=tuple(rxn_discs),
                    element_klasses=tuple(klasses),
                    containers=containers,
                    attachments=tuple(attachments),
                    provenance={
                        "archive": source_label,
                        "rinchi_string": rxn.get("rinchi_string"),
                        "rinchi_web_key": rxn.get("rinchi_web_key"),
                        "timestamp_start": rxn.get("timestamp_start"),
                        "timestamp_stop": rxn.get("timestamp_stop"),
                        "created_at": rxn.get("created_at"),
                        "updated_at": rxn.get("updated_at"),
                    },
                )
            )
    else:
        # Sample-collection archival export (e.g. Chemotion Files Case 001 & Case 002)
        ordered_samples = list(samples_by_id.values())
        ordered_discs = [discrepancies_by_id[s.sample_id] for s in ordered_samples]
        steps = []
        for idx, samp in enumerate(ordered_samples):
            used_amt = (
                samp.real_amount_value
                if samp.real_amount_value is not None
                else (samp.target_amount_value if (samp.target_amount_value or 0.0) > 0 else 1.0)
            )
            _, vol_ml = _unit_to_grams_or_ml(used_amt, samp.target_amount_unit or "mL", samp.density_g_ml)
            steps.append(
                BenchOperationStep(
                    step_index=idx,
                    op_type="addition",
                    reagent_label=samp.short_label or samp.external_label or samp.sample_id,
                    role="sample_aliquot",
                    volume_ml=max(0.5, min(vol_ml, 5.0)),
                    mass_g=used_amt or 0.0,
                    temperature_c=25.0,
                    duration_s=30.0,
                    solvent_name=samp.solvent or samp.deprecated_solvent or samp.short_label,
                    boiling_point_c=samp.boiling_point_c,
                )
            )
        if steps:
            steps.append(
                BenchOperationStep(
                    step_index=len(steps),
                    op_type="stirring",
                    reagent_label="homogenize_panel",
                    role="condition",
                    temperature_c=25.0,
                    duration_s=120.0,
                )
            )
        any_secret = any(s.is_top_secret for s in ordered_samples)
        gate = evaluate_eln_license_gate(
            str(eff_license) if eff_license is not None else None,
            require_commercial_ok=require_commercial_ok,
            is_top_secret=any_secret,
        )
        plan_names = [
            str(p.get("name") or "")
            for p in (raw_data.get("ResearchPlan") or {}).values()
            if isinstance(p, Mapping)
        ]
        records.append(
            ELNReactionRecord(
                record_id=source_label,
                name=plan_names[0] if plan_names and plan_names[0] else source_label,
                source_format="chemotion_archive",
                license_gate=gate,
                vessel_capacity_ml=default_vessel_capacity_ml,
                steps=tuple(steps),
                samples=tuple(ordered_samples),
                dosing_discrepancies=tuple(ordered_discs),
                element_klasses=tuple(klasses),
                containers=containers,
                attachments=tuple(attachments),
                provenance={
                    "archive": source_label,
                    "manifest_entry_count": len(manifest_hashes),
                    "research_plans": plan_names,
                },
            )
        )

    return records


# ---------------------------------------------------------------------------
# Parser 2: Chemotion Repository Public REST API (`/api/v1/public/reactions`)
# ---------------------------------------------------------------------------


def _iso_lead_time_days(queued_at: Any, published_at: Any) -> float | None:
    if not queued_at or not published_at:
        return None
    try:
        q_dt = datetime.fromisoformat(str(queued_at).replace("Z", "+00:00"))
        p_dt = datetime.fromisoformat(str(published_at).replace("Z", "+00:00"))
        if q_dt.tzinfo is None:
            q_dt = q_dt.replace(tzinfo=timezone.utc)
        if p_dt.tzinfo is None:
            p_dt = p_dt.replace(tzinfo=timezone.utc)
        return round((p_dt - q_dt).total_seconds() / 86400.0, 4)
    except ValueError:
        return None


def parse_chemotion_api_reactions(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path,
    *,
    default_vessel_capacity_ml: float = 50.0,
    require_commercial_ok: bool = True,
) -> list[ELNReactionRecord]:
    """Parse Chemotion Repository Public REST API (`/api/v1/public/reactions`) records."""
    if isinstance(source, (str, Path)) and not str(source).lstrip().startswith(("{", "[")):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, str):
        raw = json.loads(source)
    else:
        raw = source

    if isinstance(raw, Mapping) and isinstance(raw.get("reactions"), Sequence):
        items = list(raw["reactions"])
    elif isinstance(raw, Mapping):
        items = [raw]
    elif isinstance(raw, Sequence):
        items = list(raw)
    else:
        raise TypeError("Chemotion API payload must be a reaction dict or {'reactions': [...]}.")

    out: list[ELNReactionRecord] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            continue
        rec_id = str(item.get("id") or item.get("pub_id") or f"chemotion_api_{idx}")
        name = str(item.get("name") or f"Reaction_{rec_id}")
        tag = item.get("taggable_data") if isinstance(item.get("taggable_data"), Mapping) else {}
        raw_lic = tag.get("license") if isinstance(tag, Mapping) else item.get("license")
        gate = evaluate_eln_license_gate(
            str(raw_lic) if raw_lic is not None else None,
            require_commercial_ok=require_commercial_ok,
        )

        rinchi = tag.get("products_rinchi") if isinstance(tag, Mapping) else {}
        if not isinstance(rinchi, Mapping):
            rinchi = {}

        # Extract embedded steps if present, otherwise build canonical bench step trace
        steps: list[BenchOperationStep] = []
        raw_steps = item.get("steps")
        if isinstance(raw_steps, Sequence) and not isinstance(raw_steps, str):
            for s_i, st in enumerate(raw_steps):
                if isinstance(st, Mapping):
                    solv = str(st.get("solvent") or "") or None
                    bp, _ = lookup_solvent_properties(solv or str(st.get("reagent") or ""))
                    steps.append(
                        BenchOperationStep(
                            step_index=s_i,
                            op_type=str(st.get("op_type") or "addition"),
                            reagent_label=str(st.get("reagent") or f"step_{s_i}"),
                            role=str(st.get("role") or "reagent"),
                            volume_ml=float(st.get("volume_ml", 0.0) or 0.0),
                            mass_g=float(st.get("mass_g", 0.0) or 0.0),
                            temperature_c=(
                                float(st["temperature_c"])
                                if st.get("temperature_c") is not None
                                else None
                            ),
                            duration_s=float(st.get("duration_s", 60.0) or 60.0),
                            solvent_name=solv,
                            boiling_point_c=bp,
                            is_sealed_or_reflux=bool(st.get("is_sealed_or_reflux", False)),
                            is_dropwise=bool(st.get("is_dropwise", False)),
                        )
                    )
        if not steps:
            solv_hint = str(item.get("solvent") or "ethanol")
            bp_hint, _ = lookup_solvent_properties(solv_hint)
            steps = [
                BenchOperationStep(
                    step_index=0,
                    op_type="addition",
                    reagent_label=f"{name}_reactants_in_{solv_hint}",
                    role="solvent",
                    volume_ml=10.0,
                    temperature_c=25.0,
                    duration_s=120.0,
                    solvent_name=solv_hint,
                    boiling_point_c=bp_hint,
                ),
                BenchOperationStep(
                    step_index=1,
                    op_type="stirring",
                    reagent_label=f"{name}_stir",
                    role="condition",
                    temperature_c=25.0,
                    duration_s=1800.0,
                    solvent_name=solv_hint,
                    boiling_point_c=bp_hint,
                ),
            ]

        queued_at = tag.get("queued_at") if isinstance(tag, Mapping) else None
        doi_reg_at = tag.get("doi_reg_at") if isinstance(tag, Mapping) else None
        published_at = (
            tag.get("published_at")
            if isinstance(tag, Mapping) and tag.get("published_at")
            else item.get("published_at")
        )
        out.append(
            ELNReactionRecord(
                record_id=rec_id,
                name=name,
                source_format="chemotion_api",
                license_gate=gate,
                vessel_capacity_ml=float(item.get("vessel_capacity_ml") or default_vessel_capacity_ml),
                steps=tuple(steps),
                provenance={
                    "doi": tag.get("doi") if isinstance(tag, Mapping) else None,
                    "pub_id": item.get("pub_id"),
                    "embargo": item.get("embargo"),
                    "queued_at": queued_at,
                    "doi_reg_at": doi_reg_at,
                    "published_at": published_at,
                    "publication_lead_time_days": _iso_lead_time_days(queued_at, published_at),
                    "products_rinchi": dict(rinchi),
                    "original_analysis_ids": list(tag.get("original_analysis_ids") or [])
                    if isinstance(tag, Mapping)
                    else [],
                },
            )
        )
    return out


# ---------------------------------------------------------------------------
# Parser 3: Open Reaction Database (ORD, `CC-BY-SA-4.0`) JSON Procedural Logs
# ---------------------------------------------------------------------------


def _ord_time_seconds(node: Any, default_s: float = 60.0) -> float:
    if not isinstance(node, Mapping) or node.get("value") is None:
        return default_s
    val = float(node["value"])
    unit = str(node.get("units") or "SECOND").upper()
    if "HOUR" in unit:
        return val * 3600.0
    if "MINUTE" in unit:
        return val * 60.0
    if "DAY" in unit:
        return val * 86400.0
    return val


def _ord_temp_celsius(node: Any) -> float | None:
    if not isinstance(node, Mapping):
        return None
    sp = node.get("setpoint") if isinstance(node.get("setpoint"), Mapping) else node
    if not isinstance(sp, Mapping) or sp.get("value") is None:
        return None
    val = float(sp["value"])
    unit = str(sp.get("units") or "CELSIUS").upper()
    if "KELVIN" in unit:
        return val - 273.15
    if "FAHRENHEIT" in unit:
        return (val - 32.0) * (5.0 / 9.0)
    return val


def _ord_component_amount(comp: Mapping[str, Any], name_hint: str) -> tuple[float, float, float]:
    """Extract `(mass_g, volume_ml, moles_mmol)` from an ORD ReactionInput component."""
    amt = comp.get("amount")
    if not isinstance(amt, Mapping):
        return 0.0, 0.0, 0.0
    _, dens_hint = lookup_solvent_properties(name_hint)
    eff_dens = dens_hint or 1.0
    if isinstance(amt.get("volume"), Mapping) and amt["volume"].get("value") is not None:
        v = float(amt["volume"]["value"])
        u = str(amt["volume"].get("units") or "MILLILITER").upper()
        ml = v * 1000.0 if u == "LITER" else (v * 1e-3 if "MICRO" in u else (v * 1e-6 if "NANO" in u else v))
        return ml * eff_dens, ml, 0.0
    if isinstance(amt.get("mass"), Mapping) and amt["mass"].get("value") is not None:
        m = float(amt["mass"]["value"])
        u = str(amt["mass"].get("units") or "GRAM").upper()
        g = m * 1000.0 if "KILO" in u else (m * 1e-3 if "MILLI" in u else (m * 1e-6 if "MICRO" in u else m))
        # Solid reagents occupy ~0.8 mL/g displaced solution volume unless dissolved
        return g, g / max(eff_dens, 0.8), 0.0
    if isinstance(amt.get("moles"), Mapping) and amt["moles"].get("value") is not None:
        mol = float(amt["moles"]["value"])
        u = str(amt["moles"].get("units") or "MILLIMOLE").upper()
        mmol = mol * 1000.0 if u == "MOLE" else (mol * 1e-3 if "MICRO" in u else mol)
        return 0.0, max(0.2, mmol * 0.1), mmol
    return 0.0, 0.0, 0.0


def parse_ord_reactions(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path,
    *,
    dataset_license: str | None = "CC-BY-SA-4.0",
    default_vessel_capacity_ml: float = 100.0,
    require_commercial_ok: bool = True,
) -> list[ELNReactionRecord]:
    """Parse Open Reaction Database (`ORD`, `CC-BY-SA-4.0`) Dataset or Reaction JSON."""
    if isinstance(source, (str, Path)) and not str(source).lstrip().startswith(("{", "[")):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    elif isinstance(source, str):
        raw = json.loads(source)
    else:
        raw = source

    top_license = dataset_license
    if isinstance(raw, Mapping) and isinstance(raw.get("reactions"), Sequence):
        top_license = str(raw.get("license") or dataset_license) if (raw.get("license") or dataset_license) else None
        rxns = list(raw["reactions"])
    elif isinstance(raw, Mapping):
        rxns = [raw]
    elif isinstance(raw, Sequence):
        rxns = list(raw)
    else:
        raise TypeError("ORD payload must be a Dataset dict, Reaction dict, or list of Reactions.")

    records: list[ELNReactionRecord] = []
    for r_idx, rxn in enumerate(rxns):
        if not isinstance(rxn, Mapping):
            continue
        rxn_id = str(rxn.get("reaction_id") or f"ord_rxn_{r_idx + 1}")
        prov = rxn.get("provenance") if isinstance(rxn.get("provenance"), Mapping) else {}
        rec_lic = rxn.get("license") or (prov.get("license") if isinstance(prov, Mapping) else None) or top_license
        gate = evaluate_eln_license_gate(
            str(rec_lic) if rec_lic is not None else None,
            require_commercial_ok=require_commercial_ok,
        )

        # Vessel capacity from setup.vessel.volume if available
        vessel_cap = default_vessel_capacity_ml
        setup = rxn.get("setup") if isinstance(rxn.get("setup"), Mapping) else {}
        vessel = setup.get("vessel") if isinstance(setup, Mapping) and isinstance(setup.get("vessel"), Mapping) else {}
        if isinstance(vessel, Mapping) and isinstance(vessel.get("volume"), Mapping):
            v_val = vessel["volume"].get("value")
            v_unit = str(vessel["volume"].get("units") or "MILLILITER").upper()
            if v_val is not None:
                vessel_cap = float(v_val) * (1000.0 if v_unit == "LITER" else (1e-3 if "MICRO" in v_unit else 1.0))
        is_sealed = (
            isinstance(vessel, Mapping)
            and str(vessel.get("type") or "").upper() in ("PRESSURE_TUBE", "SEALED_TUBE", "AUTOCLAVE", "MICROWAVE_VIAL")
        )

        steps: list[BenchOperationStep] = []
        step_idx = 0
        primary_solvent: str | None = None
        primary_bp: float | None = None

        inputs_map = rxn.get("inputs") if isinstance(rxn.get("inputs"), Mapping) else {}
        ordered_inputs = sorted(
            inputs_map.items(),
            key=lambda kv: (
                int(kv[1].get("addition_order", 999)) if isinstance(kv[1], Mapping) else 999,
                str(kv[0]),
            ),
        )
        for inp_key, inp_val in ordered_inputs:
            if not isinstance(inp_val, Mapping):
                continue
            add_dur_s = _ord_time_seconds(inp_val.get("addition_duration"), default_s=60.0)
            add_temp_c = _ord_temp_celsius(inp_val.get("addition_temperature"))
            add_speed = str((inp_val.get("addition_speed") or {}).get("type") or "").upper() if isinstance(inp_val.get("addition_speed"), Mapping) else ""
            is_dropwise = add_speed in ("DROPWISE", "SLOW") or add_dur_s >= 300.0

            comps = inp_val.get("components") if isinstance(inp_val.get("components"), Sequence) else []
            for comp in comps:
                if not isinstance(comp, Mapping):
                    continue
                idents = comp.get("identifiers") if isinstance(comp.get("identifiers"), Sequence) else []
                c_name = str(inp_key)
                for ident in idents:
                    if isinstance(ident, Mapping) and ident.get("value"):
                        c_name = str(ident["value"])
                        break
                role = str(comp.get("reaction_role") or "REACTANT").lower()
                mass_g, vol_ml, mmol = _ord_component_amount(comp, c_name)
                bp_c, _ = lookup_solvent_properties(c_name)
                if primary_solvent is None and bp_c is not None:
                    primary_solvent = c_name
                    primary_bp = bp_c
                steps.append(
                    BenchOperationStep(
                        step_index=step_idx,
                        op_type="addition",
                        reagent_label=c_name,
                        role=role,
                        volume_ml=vol_ml,
                        mass_g=mass_g,
                        moles_mmol=mmol,
                        temperature_c=add_temp_c,
                        duration_s=add_dur_s,
                        solvent_name=c_name if bp_c is not None else primary_solvent,
                        boiling_point_c=bp_c if bp_c is not None else primary_bp,
                        is_sealed_or_reflux=is_sealed,
                        is_dropwise=is_dropwise,
                    )
                )
                step_idx += 1

        # Reaction conditions (temperature + stirring + outcome reaction_time)
        conds = rxn.get("conditions") if isinstance(rxn.get("conditions"), Mapping) else {}
        cond_temp_c = _ord_temp_celsius(conds.get("temperature")) if isinstance(conds, Mapping) else None
        is_reflux = bool(conds.get("reflux", False)) if isinstance(conds, Mapping) else False

        rxn_time_s = 1800.0
        outcomes = rxn.get("outcomes") if isinstance(rxn.get("outcomes"), Sequence) else []
        if outcomes and isinstance(outcomes[0], Mapping) and outcomes[0].get("reaction_time"):
            rxn_time_s = _ord_time_seconds(outcomes[0]["reaction_time"], default_s=1800.0)

        if cond_temp_c is not None:
            steps.append(
                BenchOperationStep(
                    step_index=step_idx,
                    op_type="heating_cooling",
                    reagent_label="set_reaction_temperature",
                    role="condition",
                    temperature_c=cond_temp_c,
                    duration_s=min(600.0, rxn_time_s * 0.2),
                    solvent_name=primary_solvent,
                    boiling_point_c=primary_bp,
                    is_sealed_or_reflux=(is_sealed or is_reflux),
                )
            )
            step_idx += 1

        if isinstance(conds, Mapping) and (conds.get("stirring") or outcomes):
            steps.append(
                BenchOperationStep(
                    step_index=step_idx,
                    op_type="stirring",
                    reagent_label="stir_reaction_mixture",
                    role="condition",
                    temperature_c=cond_temp_c if cond_temp_c is not None else 25.0,
                    duration_s=rxn_time_s,
                    solvent_name=primary_solvent,
                    boiling_point_c=primary_bp,
                    is_sealed_or_reflux=(is_sealed or is_reflux),
                )
            )
            step_idx += 1

        # Workups (QUENCH, EXTRACTION, WASH, CONCENTRATION / EVAPORATION, TEMPERATURE)
        workups = rxn.get("workups") if isinstance(rxn.get("workups"), Sequence) else []
        for wu in workups:
            if not isinstance(wu, Mapping):
                continue
            w_type = str(wu.get("type") or "CUSTOM").upper()
            w_dur_s = _ord_time_seconds(wu.get("duration"), default_s=180.0)
            w_temp_c = _ord_temp_celsius(wu.get("temperature"))
            w_inp = wu.get("input") if isinstance(wu.get("input"), Mapping) else {}
            w_comps = w_inp.get("components") if isinstance(w_inp, Mapping) and isinstance(w_inp.get("components"), Sequence) else []
            w_vol = 0.0
            w_mass = 0.0
            w_label = w_type.lower()
            w_solv = primary_solvent
            w_bp = primary_bp
            for wc in w_comps:
                if isinstance(wc, Mapping):
                    idents = wc.get("identifiers") if isinstance(wc.get("identifiers"), Sequence) else []
                    if idents and isinstance(idents[0], Mapping) and idents[0].get("value"):
                        w_label = str(idents[0]["value"])
                    mg, ml, _ = _ord_component_amount(wc, w_label)
                    w_mass += mg
                    w_vol += ml
                    bp_c, _ = lookup_solvent_properties(w_label)
                    if bp_c is not None:
                        w_solv = w_label
                        w_bp = bp_c

            is_drop = bool(wu.get("dropwise", False)) or "dropwise" in str(wu.get("details") or "").lower() or w_dur_s >= 300.0
            if w_type == "QUENCH" or (w_type == "ADDITION" and "quench" in str(wu.get("details") or "").lower()):
                op_t = "quench"
            elif w_type in ("EXTRACTION", "WASH"):
                op_t = "extraction"
            elif w_type in ("CONCENTRATION", "EVAPORATION", "DISTILLATION"):
                op_t = "evaporation"
            elif w_type == "TEMPERATURE":
                op_t = "heating_cooling"
            elif w_type in ("STIRRING", "WAIT"):
                op_t = "stirring"
            else:
                op_t = "addition" if w_vol > 0 else "stirring"

            steps.append(
                BenchOperationStep(
                    step_index=step_idx,
                    op_type=op_t,
                    reagent_label=w_label,
                    role="workup",
                    volume_ml=w_vol,
                    mass_g=w_mass,
                    temperature_c=w_temp_c,
                    duration_s=w_dur_s,
                    solvent_name=w_solv,
                    boiling_point_c=w_bp,
                    is_sealed_or_reflux=is_sealed,
                    is_dropwise=is_drop,
                    notes=str(wu.get("details") or ""),
                )
            )
            step_idx += 1

        records.append(
            ELNReactionRecord(
                record_id=rxn_id,
                name=rxn_id,
                source_format="ord_json",
                license_gate=gate,
                vessel_capacity_ml=vessel_cap,
                steps=tuple(steps),
                provenance={
                    "doi": prov.get("doi") if isinstance(prov, Mapping) else None,
                    "city": prov.get("city") if isinstance(prov, Mapping) else None,
                },
            )
        )
    return records


# ---------------------------------------------------------------------------
# Auto-Detecting Dispatcher
# ---------------------------------------------------------------------------


def parse_eln_source(
    source: Mapping[str, Any] | Sequence[Mapping[str, Any]] | str | Path,
    *,
    fmt: str = "auto",
    require_commercial_ok: bool = True,
) -> list[ELNReactionRecord]:
    """Auto-detect ELN format (`chemotion_archive`, `chemotion_api`, `ord_json`) and parse."""
    norm = fmt.lower().strip()
    if norm == "auto":
        if isinstance(source, (str, Path)) and not str(source).lstrip().startswith(("{", "[")):
            path = Path(source)
            if path.suffix.lower() == ".zip":
                return parse_chemotion_archive(path, require_commercial_ok=require_commercial_ok)
            raw = json.loads(path.read_text(encoding="utf-8"))
        elif isinstance(source, str):
            raw = json.loads(source)
        else:
            raw = source

        if isinstance(raw, Mapping):
            if any(
                k in raw
                for k in ("Labimotion::ElementKlass", "Sample", "Container", "ReactionsReactantSample")
            ):
                return parse_chemotion_archive(raw, require_commercial_ok=require_commercial_ok)
            if "reaction_id" in raw or "inputs" in raw:
                return parse_ord_reactions(raw, require_commercial_ok=require_commercial_ok)
            if isinstance(raw.get("reactions"), Sequence) and raw["reactions"]:
                first = raw["reactions"][0]
                if isinstance(first, Mapping) and ("taggable_data" in first or "pub_id" in first):
                    return parse_chemotion_api_reactions(raw, require_commercial_ok=require_commercial_ok)
                return parse_ord_reactions(raw, require_commercial_ok=require_commercial_ok)
            if "taggable_data" in raw or "pub_id" in raw:
                return parse_chemotion_api_reactions(raw, require_commercial_ok=require_commercial_ok)
        return parse_ord_reactions(raw, require_commercial_ok=require_commercial_ok)

    if norm in ("chemotion_archive", "chemotion_export", "chemotion"):
        if isinstance(source, Sequence) and not isinstance(source, (str, bytes)):
            raise TypeError("chemotion_archive expects a zip/json path or export dict.")
        return parse_chemotion_archive(source, require_commercial_ok=require_commercial_ok)
    if norm in ("chemotion_api", "api"):
        return parse_chemotion_api_reactions(source, require_commercial_ok=require_commercial_ok)
    if norm in ("ord", "ord_json"):
        return parse_ord_reactions(source, require_commercial_ok=require_commercial_ok)
    raise ValueError(f"Unsupported ELN log format: {fmt!r}.")


# ---------------------------------------------------------------------------
# Stage 3: Digital-Twin Rehearsal Lowering & Safety Verification
# ---------------------------------------------------------------------------


def _is_reactive_species(label: str) -> bool:
    low = label.lower()
    return any(tok in low for tok in HIGH_EXOTHERM_REAGENTS)


def _estimate_open_evaporation_ml(
    solvent_name: str | None,
    boiling_point_c: float | None,
    temp_c: float,
    duration_s: float,
    current_vol_ml: float,
    *,
    is_sealed_or_reflux: bool,
) -> float:
    """Estimate open-vessel evaporative loss (mL) using Antoine vapor pressure when available."""
    if is_sealed_or_reflux or current_vol_ml <= VOL_EPS or duration_s <= 0.0:
        return 0.0
    dur_min = duration_s / 60.0
    prof = resolve_solvent_profile(solvent_name or "water")
    if prof is not None:
        # Scale open micro-well Antoine rate (~0.35 cm^2) to bench neck aperture (~3.5 cm^2 = 10x)
        ul_per_min = float(antoine_evaporation_rate_ul_per_min(prof.name, temp_c))
        loss_ml = (ul_per_min * 10.0 * dur_min) / 1000.0
    else:
        bp = boiling_point_c if boiling_point_c is not None else 100.0
        volatility = math.exp(max(-4.0, min(3.0, (temp_c - (bp - 45.0)) / 18.0)))
        loss_ml = 0.004 * volatility * dur_min
    return min(current_vol_ml, max(0.0, loss_ml))


def _lower_to_core_micro_steps(
    record: ELNReactionRecord,
    *,
    scale_factor_ul_per_ml: float = 10.0,
) -> tuple[list[dict[str, Any]], DeckSpec]:
    """Lower bench steps into a scaled 96-well micro-assay digital-twin rehearsal deck."""
    start_stock: dict[str, tuple[float, str]] = {}
    res_slot_by_reagent: dict[str, str] = {}
    diluent_names: set[str] = set(DEFAULT_DILUENTS)

    next_res_idx = 1
    ext_wells_used: list[str] = []
    ext_coords = [f"{r}{c}" for r in "ABCDEFGH" for c in range(1, 13)]
    for step in record.steps:
        if step.op_type in ("addition", "quench", "extraction") and step.volume_ml > 0:
            r_key = re.sub(r"[^a-zA-Z0-9_]+", "_", step.reagent_label.strip().lower()).strip("_") or f"reagent_{next_res_idx}"
            if r_key not in res_slot_by_reagent:
                if next_res_idx <= 11:
                    slot = f"res:{next_res_idx}"
                    next_res_idx += 1
                else:
                    ew = ext_coords[len(ext_wells_used) % len(ext_coords)]
                    ext_wells_used.append(ew)
                    slot = f"res_ext:{ew}"
                res_slot_by_reagent[r_key] = slot
                start_stock[slot] = (12000.0, r_key)
                if step.role in ("solvent", "workup_solvent", "quench") or "water" in r_key:
                    diluent_names.add(r_key)

    if not start_stock:
        start_stock["res:1"] = (10000.0, "buffer")

    extra_containers: dict[str, dict[str, Any]] = {}
    if ext_wells_used:
        extra_containers["res_ext"] = {
            "well_max": 15000.0,
            "dead_vol": 100.0,
            "role": "reagent",
            "wells": tuple(ext_wells_used),
        }

    scaled_cap_ul = max(300.0, round(record.vessel_capacity_ml * scale_factor_ul_per_ml, 1))
    spec = DeckSpec(
        well_max=scaled_cap_ul,
        res_max=15000.0,
        pip_min=1.0,
        pip_max=1000.0,
        plate_dead_vol=2.0,
        res_dead_vol=100.0,
        start=start_stock,
        diluents=frozenset(diluent_names),
        waste_locs=DEFAULT_WASTE_LOCS,
        containers=extra_containers,
    )

    micro_steps: list[dict[str, Any]] = []
    rxn_well = "plate:A1"
    is_currently_sealed = False

    for step in record.steps:
        if step.op_type in ("addition", "quench", "extraction") and step.volume_ml > 0:
            if is_currently_sealed:
                # Reaction vessel cannot be pipetted into while sealed; switch workup well
                rxn_well = "plate:A2"
                is_currently_sealed = False
            r_key = re.sub(r"[^a-zA-Z0-9_]+", "_", step.reagent_label.strip().lower()).strip("_")
            src_slot = res_slot_by_reagent.get(r_key, next(iter(start_stock)))
            total_ul = max(2.0, round(step.volume_ml * scale_factor_ul_per_ml, 1))
            rem = total_ul
            micro_steps.append({"op": "pick_up_tip"})
            while rem > VOL_EPS:
                stroke = round(min(rem, 900.0), 1)
                if stroke < 1.0:
                    stroke = 1.0
                    rem = 0.0
                else:
                    rem = round(rem - stroke, 1)
                micro_steps.append({"op": "aspirate", "loc": src_slot, "vol": stroke})
                micro_steps.append(
                    {"op": "dispense", "loc": rxn_well, "vol": stroke, "air_dispense": True}
                )
            micro_steps.append({"op": "drop_tip"})
        elif step.op_type == "heating_cooling" and step.temperature_c is not None:
            clamped_t = max(4.0, min(98.0, float(step.temperature_c)))
            if clamped_t >= 80.0 and not is_currently_sealed:
                micro_steps.append({"op": "seal", "loc": rxn_well})
                is_currently_sealed = True
            dur_int = max(1, min(7200, round(step.duration_s)))
            micro_steps.append(
                {"op": "incubate", "loc": rxn_well, "temp_c": clamped_t, "duration_s": dur_int}
            )
        elif step.op_type == "stirring" and not is_currently_sealed:
            micro_steps.append({"op": "pick_up_tip"})
            micro_steps.append({"op": "mix", "loc": rxn_well, "vol": 5.0, "reps": 3})
            micro_steps.append({"op": "drop_tip", "allow_wet_drop": True})

    return micro_steps, spec


def rehearse_eln_reaction(
    record: ELNReactionRecord,
    *,
    max_working_fill_fraction: float = 0.80,
    min_boiling_point_margin_c: float = 5.0,
    max_quench_rise_c: float = 15.0,
    strict_dosing_audit: bool = True,
) -> ELNRehearsalReport:
    """Run digital-twin trajectory & fail-closed safety rehearsal on an `ELNReactionRecord`."""
    hazards: list[RehearsalHazard] = []

    if not record.license_gate.passed:
        hazards.append(
            RehearsalHazard(
                step_index=0,
                rule="license_gate_denied",
                severity="blocking",
                message=(
                    f"Record '{record.record_id}' rejected by fail-closed license gate: "
                    f"{record.license_gate.reason}"
                ),
            )
        )

    for att in record.attachments:
        if att.archive_verified is False:
            hazards.append(
                RehearsalHazard(
                    step_index=0,
                    rule="attachment_checksum_mismatch",
                    severity="blocking",
                    message=f"Attachment '{att.filename}' failed archive checksum verification.",
                )
            )

    for disc in record.dosing_discrepancies:
        if disc.issue:
            if "excessive_dosing_drift" in disc.issue:
                hazards.append(
                    RehearsalHazard(
                        step_index=0,
                        rule="dosing_mass_volume_discrepancy",
                        severity="blocking" if strict_dosing_audit else "warning",
                        message=f"Sample '{disc.label}' {disc.issue} (target={disc.target_value} {disc.unit}, real={disc.real_value} {disc.unit}).",
                    )
                )
            else:
                hazards.append(
                    RehearsalHazard(
                        step_index=0,
                        rule="sample_audit_notice",
                        severity="warning",
                        message=f"Sample '{disc.label}': {disc.issue}.",
                    )
                )

    if not record.steps:
        hazards.append(
            RehearsalHazard(
                step_index=0,
                rule="empty_operation_history",
                severity="blocking",
                message=f"Record '{record.record_id}' contains zero executable bench operations.",
            )
        )

    cap_ml = max(1.0, float(record.vessel_capacity_ml))
    vol_ml = 0.0
    temp_c = 25.0
    active_solvent: str | None = None
    active_bp_c: float | None = None
    has_unquenched_reactive = False
    reactive_charge_score = 0.0
    cum_evap_ml = 0.0

    snapshots: list[VesselStateSnapshot] = []
    min_bp_margin: float | None = None
    max_quench_delta = 0.0
    peak_vol_ml = 0.0
    peak_fill = 0.0

    for step in record.steps:
        if step.temperature_c is not None:
            temp_c = float(step.temperature_c)

        if step.solvent_name:
            s_bp = step.boiling_point_c
            if s_bp is None:
                s_bp, _ = lookup_solvent_properties(step.solvent_name)
            if s_bp is not None and (active_bp_c is None or s_bp < active_bp_c):
                active_bp_c = s_bp
                active_solvent = step.solvent_name
            elif active_solvent is None:
                active_solvent = step.solvent_name
        elif step.boiling_point_c is not None and (active_bp_c is None or step.boiling_point_c < active_bp_c):
            active_bp_c = step.boiling_point_c

        step_evap_ml = 0.0
        quench_delta_c = 0.0

        if step.op_type == "addition":
            vol_ml += max(0.0, step.volume_ml)
            if _is_reactive_species(step.reagent_label):
                has_unquenched_reactive = True
                reactive_charge_score += max(1.0, step.mass_g * 2.0 + step.moles_mmol * 0.5 + step.volume_ml * 0.3)

        elif step.op_type == "quench":
            q_vol = max(0.0, step.volume_ml)
            prev_vol = max(vol_ml, 1.0)
            vol_ml += q_vol
            # Semi-adiabatic quench exotherm rise model
            reactivity_mult = 2.2 if (has_unquenched_reactive or _is_reactive_species(step.reagent_label)) else 1.0
            rate_factor = 0.35 if (step.is_dropwise or step.duration_s >= 300.0) else 1.0
            cooling_factor = 0.55 if temp_c <= 5.0 else 1.0
            quench_delta_c = (
                18.0 * reactivity_mult * rate_factor * cooling_factor * min(2.5, (q_vol + reactive_charge_score) / max(prev_vol, 2.0))
            )
            max_quench_delta = max(max_quench_delta, quench_delta_c)
            post_quench_temp = temp_c + quench_delta_c
            eff_bp = active_bp_c if active_bp_c is not None else 100.0
            if post_quench_temp >= eff_bp or quench_delta_c > max_quench_rise_c:
                hazards.append(
                    RehearsalHazard(
                        step_index=step.step_index,
                        rule="quench_exotherm_hazard",
                        severity="blocking",
                        message=(
                            f"Step {step.step_index} quench ('{step.reagent_label}') induces "
                            f"+{quench_delta_c:.1f} C exotherm (peak {post_quench_temp:.1f} C vs "
                            f"solvent bp {eff_bp:.1f} C; dropwise={step.is_dropwise})."
                        ),
                    )
                )
            temp_c = post_quench_temp
            has_unquenched_reactive = False
            reactive_charge_score = 0.0

        elif step.op_type == "extraction":
            vol_ml += max(0.0, step.volume_ml)

        elif step.op_type in ("heating_cooling", "stirring"):
            step_evap_ml = _estimate_open_evaporation_ml(
                active_solvent,
                active_bp_c,
                temp_c,
                step.duration_s,
                vol_ml,
                is_sealed_or_reflux=step.is_sealed_or_reflux,
            )
            if vol_ml > 1.0 and step_evap_ml > 0.50 * vol_ml:
                hazards.append(
                    RehearsalHazard(
                        step_index=step.step_index,
                        rule="unintended_solvent_dryout",
                        severity="blocking",
                        message=(
                            f"Step {step.step_index} open-vessel {step.op_type} evaporates "
                            f"{step_evap_ml:.2f} mL ({100.0 * step_evap_ml / vol_ml:.1f}%) of solvent."
                        ),
                    )
                )
            vol_ml = max(0.0, vol_ml - step_evap_ml)
            cum_evap_ml += step_evap_ml

        elif step.op_type == "evaporation":
            removed = step.volume_ml if step.volume_ml > 0 else (vol_ml * 0.85)
            step_evap_ml = min(vol_ml, max(0.0, removed))
            vol_ml = max(0.0, vol_ml - step_evap_ml)
            cum_evap_ml += step_evap_ml

        fill_frac = vol_ml / cap_ml
        peak_vol_ml = max(peak_vol_ml, vol_ml)
        peak_fill = max(peak_fill, fill_frac)

        if vol_ml > cap_ml + 1e-6:
            hazards.append(
                RehearsalHazard(
                    step_index=step.step_index,
                    rule="vessel_overflow",
                    severity="blocking",
                    message=(
                        f"Step {step.step_index} ('{step.reagent_label}') cumulative volume "
                        f"{vol_ml:.2f} mL exceeds container capacity {cap_ml:.2f} mL."
                    ),
                )
            )
        elif fill_frac > max_working_fill_fraction + 1e-6:
            hazards.append(
                RehearsalHazard(
                    step_index=step.step_index,
                    rule="working_headspace_exceeded",
                    severity="blocking",
                    message=(
                        f"Step {step.step_index} fill fraction {fill_frac:.2%} exceeds safe "
                        f"headspace limit {max_working_fill_fraction:.0%} ({vol_ml:.2f}/{cap_ml:.2f} mL)."
                    ),
                )
            )

        bp_margin: float | None = None
        if active_bp_c is not None:
            bp_margin = active_bp_c - temp_c
            if min_bp_margin is None or bp_margin < min_bp_margin:
                min_bp_margin = bp_margin
            if (
                step.op_type != "evaporation"
                and not step.is_sealed_or_reflux
                and bp_margin < min_boiling_point_margin_c
            ):
                hazards.append(
                    RehearsalHazard(
                        step_index=step.step_index,
                        rule="boiling_point_headspace_hazard",
                        severity="blocking",
                        message=(
                            f"Step {step.step_index} vessel temperature {temp_c:.1f} C violates "
                            f"boiling-point margin ({bp_margin:.1f} C < {min_boiling_point_margin_c:.1f} C) "
                            f"for unsealed solvent '{active_solvent}' (bp {active_bp_c:.1f} C)."
                        ),
                    )
                )

        snapshots.append(
            VesselStateSnapshot(
                step_index=step.step_index,
                op_type=step.op_type,
                liquid_volume_ml=vol_ml,
                vessel_capacity_ml=cap_ml,
                fill_fraction=fill_frac,
                temperature_c=temp_c,
                active_solvent=active_solvent,
                active_boiling_point_c=active_bp_c,
                boiling_point_margin_c=bp_margin,
                quench_exotherm_delta_c=quench_delta_c,
                evaporated_ml=step_evap_ml,
                cumulative_evaporated_ml=cum_evap_ml,
            )
        )

    # Lower to lab-rehearsal core micro-step deck and run static verification
    micro_steps, deck_spec = _lower_to_core_micro_steps(record)
    core_passed = True
    core_viols: list[dict[str, Any]] = []
    if micro_steps:
        det_trace, det_end = rehearse(micro_steps, spec=deck_spec)
        core_passed, raw_viols = verify(det_trace, det_end)
        core_viols = [dict(v) for v in raw_viols]
        if not core_passed:
            hazards.append(
                RehearsalHazard(
                    step_index=0,
                    rule="core_microstep_verification_failed",
                    severity="blocking",
                    message=f"Core liquid-handling rehearsal flagged {len(core_viols)} violation(s).",
                )
            )
    p_hash = protocol_hash(micro_steps, spec=deck_spec)

    blocking = [h for h in hazards if h.severity == "blocking"]
    approved = (
        record.license_gate.passed
        and len(blocking) == 0
        and core_passed
        and len(record.steps) > 0
    )

    return ELNRehearsalReport(
        record_id=record.record_id,
        record_name=record.name,
        source_format=record.source_format,
        approved_for_automation=approved,
        license_gate=record.license_gate,
        vessel_capacity_ml=cap_ml,
        peak_volume_ml=peak_vol_ml,
        peak_fill_fraction=peak_fill,
        min_boiling_point_margin_c=min_bp_margin,
        max_quench_exotherm_delta_c=max_quench_delta,
        total_evaporated_ml=cum_evap_ml,
        dosing_discrepancies=record.dosing_discrepancies,
        trajectory=tuple(snapshots),
        hazards=tuple(hazards),
        core_verify_passed=core_passed,
        core_violations=tuple(core_viols),
        lowered_protocol_hash=p_hash,
        provenance=record.provenance,
    )


# ---------------------------------------------------------------------------
# Command-Line Interface (`python -m lab_rehearsal.eln_log_pipeline`)
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for parsing, auditing, and rehearsing ELN / ORD reaction logs."""
    parser = argparse.ArgumentParser(
        prog="python -m lab_rehearsal.eln_log_pipeline",
        description="Ingest Chemotion ELN archives, Chemotion REST API, and ORD reaction logs for pre-automation rehearsal.",
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="Input Chemotion .zip / export.json, Chemotion API JSON, or ORD JSON file(s).",
    )
    parser.add_argument(
        "--format",
        default="auto",
        choices=("auto", "chemotion_archive", "chemotion_api", "ord_json"),
        help="Input ELN format (default: auto-detect).",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Allow non-commercial SPDX licenses (default: require commercial-compatible open license).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON rehearsal reports.",
    )
    parser.add_argument(
        "--strict-exit",
        action="store_true",
        help="Return non-zero exit code if any record is rejected for automation.",
    )
    args = parser.parse_args(argv)

    reports: list[ELNRehearsalReport] = []
    for path in args.input:
        recs = parse_eln_source(
            path,
            fmt=args.format,
            require_commercial_ok=not args.allow_non_commercial,
        )
        for rec in recs:
            reports.append(rehearse_eln_reaction(rec))

    if args.json:
        print(
            json.dumps(
                {
                    "record_count": len(reports),
                    "approved_count": sum(1 for r in reports if r.approved_for_automation),
                    "reports": [r.to_dict() for r in reports],
                },
                indent=2,
            )
        )
    else:
        for r in reports:
            verdict = "APPROVED" if r.approved_for_automation else "DENIED"
            print(
                f"[{verdict}] {r.record_name} ({r.source_format}, {r.license_gate.spdx_license}): "
                f"peak_fill={r.peak_fill_fraction:.1%}, evap={r.total_evaporated_ml:.3f}mL, "
                f"blocking_hazards={len(r.blocking_hazards)}"
            )

    if args.strict_exit and any(not r.approved_for_automation for r in reports):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
