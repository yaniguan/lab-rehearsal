"""Convergent & divergent multi-vessel reaction step DAGs, LLM experimental-section compiler,
and formal cut-invariant digital-twin verifier for ``lab-rehearsal``.

Implements canonical ``autolab-protocol-dag/v1`` multi-vessel synthesis rehearsal:
1. ``ReactionProtocolDAG``: Models parallel multi-flask preparation (e.g. Grignard/organolithium
   generation in ``flask_A`` || substrate dissolution & cooling to ``-78 C`` / ``0 C`` in
   ``flask_B``), convergent ``cannula_transfer`` join nodes, deadline-bounded exothermic
   ``quench`` steps, and divergent ``phase_split`` separatory-funnel workup branches
   (``aqueous_phase_C`` back-extraction || ``organic_phase_D`` drying & rotary evaporation).
2. ``LLMReactionDAGCompiler``: Pluggable OpenAI/Gemini/Anthropic JSON-schema client plus
   rich offline chemistry experimental-section prose parser (handling passive-voice
   ``"To an ice-cooled solution of ... in Flask B was added dropwise a freshly prepared
   solution of ... in Flask A"`` inversions, ``"RT"``/``"ice-cooled"``/``"dry ice/acetone"``
   shorthand, failing closed on unspecified reagent volumes or water-into-organometallic
   quench inversions) with a CEGAR verifier-guided safety-repair loop.
3. ``FormalReactionDAGVerifier``: Formally verifies topological rank acyclicity (``tau(u) < tau(v)``),
   Bernstein vessel-state confluence across topological linearizations, 80% vessel headspace bounds
   across all reachable parallel poset cuts (order ideals), normal-pressure solvent boiling-point
   ceilings (e.g. blocking open ``Et2O`` heating above ``34.6 C``), Antoine vapor-pressure
   evaporation bounds, and Bellman-Ford DBM quench ``max_lag_s`` deadline certificates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import urllib.request
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


SCHEMA_VERSION = "autolab-protocol-dag/v1"
HEADSPACE_FILL_FRACTION_LIMIT = 0.80  # Max 80% liquid fill (>= 20% headspace across all cuts)
DEFAULT_MAX_ANTOINE_EVAP_FRACTION = 0.25
_ORIGIN_VERTEX = "__origin__"
_VOL_TOL_ML = 1e-6
_TEMP_TOL_C = 1e-5


class ReactionDAGError(ValueError):
    """Base exception for invalid or unsafe multi-vessel reaction DAGs."""


class UnspecifiedReagentVolumeError(ReactionDAGError):
    """Raised when experimental prose omits an explicit liquid/solution volume."""


class IncompatibleQuenchInversionError(ReactionDAGError):
    """Raised on unsafe water-into-organometallic/pyrophoric quench inversions."""


@dataclass(frozen=True)
class SolventSpec:
    """Thermophysical & phase-partition properties of a laboratory reaction solvent."""

    canonical_name: str
    boiling_point_c: float
    antoine_a: float
    antoine_b: float
    antoine_c: float
    phase_class: str  # "organic", "miscible_organic", or "aqueous"

    def vapor_pressure_mmhg(self, temp_c: float) -> float:
        """Compute pure-component Antoine vapor pressure in mmHg at ``temp_c``."""
        denom = max(15.0, self.antoine_c + float(temp_c))
        log10_p = self.antoine_a - (self.antoine_b / denom)
        return float(10.0 ** min(6.0, max(-10.0, log10_p)))


SOLVENT_THERMODYNAMICS: dict[str, SolventSpec] = {
    "et2o": SolventSpec("et2o", 34.6, 6.92032, 1064.07, 228.80, "organic"),
    "dcm": SolventSpec("dcm", 39.6, 7.08030, 1138.91, 231.45, "organic"),
    "pentane": SolventSpec("pentane", 36.1, 6.87632, 1075.78, 233.205, "organic"),
    "acetone": SolventSpec("acetone", 56.05, 7.11714, 1210.595, 229.664, "miscible_organic"),
    "meoh": SolventSpec("meoh", 64.7, 8.08097, 1582.27, 239.726, "miscible_organic"),
    "thf": SolventSpec("thf", 66.0, 6.99515, 1202.29, 226.254, "miscible_organic"),
    "hexane": SolventSpec("hexane", 68.7, 6.87776, 1171.53, 224.366, "organic"),
    "etoac": SolventSpec("etoac", 77.1, 7.10179, 1244.95, 217.881, "organic"),
    "etoh": SolventSpec("etoh", 78.37, 8.20417, 1642.89, 230.300, "miscible_organic"),
    "mecn": SolventSpec("mecn", 81.6, 7.11988, 1314.40, 230.000, "miscible_organic"),
    "water": SolventSpec("water", 100.0, 8.07131, 1730.63, 233.426, "aqueous"),
    "sat_nh4cl": SolventSpec("sat_nh4cl", 100.0, 8.07131, 1730.63, 233.426, "aqueous"),
    "aq_hcl": SolventSpec("aq_hcl", 100.0, 8.07131, 1730.63, 233.426, "aqueous"),
    "aq_nahco3": SolventSpec("aq_nahco3", 100.0, 8.07131, 1730.63, 233.426, "aqueous"),
    "brine": SolventSpec("brine", 101.5, 8.07131, 1730.63, 233.426, "aqueous"),
    "toluene": SolventSpec("toluene", 110.6, 6.95464, 1344.80, 219.482, "organic"),
    "dmf": SolventSpec("dmf", 153.0, 6.92800, 1400.87, 196.434, "miscible_organic"),
    "dmso": SolventSpec("dmso", 189.0, 7.23039, 1750.32, 205.000, "miscible_organic"),
}

_SOLVENT_ALIASES: dict[str, str] = {
    "et2o": "et2o",
    "diethyl_ether": "et2o",
    "diethyl ether": "et2o",
    "ether": "et2o",
    "thf": "thf",
    "tetrahydrofuran": "thf",
    "dcm": "dcm",
    "ch2cl2": "dcm",
    "dichloromethane": "dcm",
    "pentane": "pentane",
    "hexane": "hexane",
    "hexanes": "hexane",
    "etoac": "etoac",
    "ethyl_acetate": "etoac",
    "ethyl acetate": "etoac",
    "meoh": "meoh",
    "methanol": "meoh",
    "etoh": "etoh",
    "ethanol": "etoh",
    "acetone": "acetone",
    "mecn": "mecn",
    "ch3cn": "mecn",
    "acetonitrile": "mecn",
    "toluene": "toluene",
    "dmf": "dmf",
    "dmso": "dmso",
    "water": "water",
    "h2o": "water",
    "deionized water": "water",
    "sat. nh4cl": "sat_nh4cl",
    "sat nh4cl": "sat_nh4cl",
    "saturated nh4cl": "sat_nh4cl",
    "sat_nh4cl": "sat_nh4cl",
    "nh4cl": "sat_nh4cl",
    "aq. hcl": "aq_hcl",
    "aq hcl": "aq_hcl",
    "aq_hcl": "aq_hcl",
    "sat. nahco3": "aq_nahco3",
    "aq_nahco3": "aq_nahco3",
    "brine": "brine",
}

ORGANOMETALLIC_PYROPHORIC_TOKENS: tuple[str, ...] = (
    "rmgbr",
    "memgbr",
    "etmgbr",
    "phmgbr",
    "allylmgbr",
    "grignard",
    "nbuli",
    "n-buli",
    "n_buli",
    "s-buli",
    "t-buli",
    "tbuli",
    "organolithium",
    "lialh4",
    "lah",
    "nah",
    "dibal",
    "bh3",
)

NEAT_WATER_TOKENS: frozenset[str] = frozenset({"water", "h2o", "deionized_water"})

_VOLUME_UNIT_TO_ML: dict[str, float] = {
    "nl": 1e-6,
    "ul": 1e-3,
    "μl": 1e-3,
    "µl": 1e-3,
    "ml": 1.0,
    "l": 1000.0,
}

_TIME_UNIT_TO_S: dict[str, float] = {
    "ms": 0.001,
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
}

_VAGUE_AMOUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\ba\s+splash\s+of\b", re.IGNORECASE),
    re.compile(r"\bsome\s+(?:thf|et2o|ether|water|nh4cl|solvent|solution|reagent|etoac|dcm)\b", re.IGNORECASE),
    re.compile(r"\ba\s+few\s+drops\b", re.IGNORECASE),
    re.compile(r"\ban\s+excess\s+volume\b", re.IGNORECASE),
    re.compile(r"\bfor\s+a\s+while\b", re.IGNORECASE),
)


def normalize_solvent_name(raw: str | None) -> str | None:
    """Normalize common chemistry solvent names and abbreviations to canonical keys."""
    if raw is None:
        return None
    cleaned = re.sub(r"\s+", " ", raw.strip().lower())
    if not cleaned:
        return None
    if cleaned in _SOLVENT_ALIASES:
        return _SOLVENT_ALIASES[cleaned]
    underscored = cleaned.replace(" ", "_")
    return _SOLVENT_ALIASES.get(underscored, underscored)


def is_organometallic_species(name: str | None) -> bool:
    """Return True if ``name`` denotes an organometallic or pyrophoric hydride reagent."""
    if not name:
        return False
    low = name.strip().lower()
    return any(tok in low for tok in ORGANOMETALLIC_PYROPHORIC_TOKENS)


def parse_chem_volume_ml(raw: Any) -> float:
    """Parse explicit liquid volume (e.g. ``'10.0 mL'``, ``'500 uL'``) into milliliters."""
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Volume must be finite and >= 0, got {raw!r}.")
        return round(val, 6)
    text = str(raw).strip()
    for pat in _VAGUE_AMOUNT_PATTERNS:
        if pat.search(text):
            raise UnspecifiedReagentVolumeError(f"Vague reagent volume expression: {text!r}.")
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(nl|ul|μl|µl|ml|l)\b", text, re.IGNORECASE)
    if m is None:
        raise UnspecifiedReagentVolumeError(
            f"Explicit volume with unit (nL/uL/mL/L) required, got {text!r}."
        )
    fval = float(m.group(1)) * _VOLUME_UNIT_TO_ML[m.group(2).lower()]
    if fval < 0.0:
        raise ValueError(f"Negative reagent volume {text!r}.")
    return round(fval, 6)


def parse_chem_duration_s(raw: Any, *, default_s: float | None = None) -> float:
    """Parse chemistry step duration (``'30 min'``, ``'60 s'``, ``'overnight'``) to seconds."""
    if raw is None:
        if default_s is not None:
            return default_s
        raise ValueError("Missing step duration.")
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Duration must be finite and >= 0, got {raw!r}.")
        return round(val, 6)
    text = str(raw).strip()
    for pat in _VAGUE_AMOUNT_PATTERNS:
        if pat.search(text):
            raise ReactionDAGError(f"Vague reaction duration {text!r}.")
    low = text.lower()
    if low in ("overnight", "o/n"):
        return 43200.0
    m = re.search(
        r"([+-]?\d+(?:\.\d+)?)\s*(ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours)\b",
        low,
    )
    if m is None:
        if default_s is not None:
            return default_s
        raise ValueError(f"Cannot parse chemistry duration {text!r}.")
    val = float(m.group(1)) * _TIME_UNIT_TO_S[m.group(2)]
    if val < 0.0:
        raise ValueError(f"Negative duration {text!r}.")
    return round(val, 6)


def parse_chem_temperature_c(raw: Any, *, default_c: float | None = None) -> float | None:
    """Normalize chemistry bench temperature shorthand (``'RT'``, ``'ice-cooled'``, ``'-78 C'``)."""
    if raw is None:
        return default_c
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        return round(float(raw), 3)
    text = str(raw).strip()
    if not text:
        return default_c
    low = text.lower()
    if any(k in low for k in ("dry ice/acetone", "dry-ice/acetone")) or re.search(r"(?<![\d.])-78(?![\d.])", low):
        return -78.0
    # Match a bare 0 C only as a whole number: a substring test for "0 c"
    # used to turn "100 C" or "10 C" into 0 C.
    if any(k in low for k in ("ice-cooled", "ice cooled", "ice-bath", "ice bath", "ice-cold", "on ice")) or re.search(
        r"(?<![\d.])0\s*°?\s*c\b", low
    ):
        return 0.0
    if re.search(r"\b(?:rt|r\.t\.|room\s+temperature|room\s+temp|ambient)\b", low):
        return 25.0
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*°?\s*c\b", low)
    if m is not None:
        return round(float(m.group(1)), 3)
    return default_c


# ---------------------------------------------------------------------------
# Vessel Specifications, Step Nodes, Edges & Convergent/Divergent Reaction DAG
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VesselSpec:
    """Physical specification of a reaction flask, separatory funnel, or receiving vessel."""

    vessel_id: str
    capacity_ml: float = 50.0
    pressurized: bool = False
    has_condenser: bool = False
    initial_temp_c: float = 25.0
    initial_species_ml: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.vessel_id.strip():
            raise ValueError("'vessel_id' must be non-empty.")
        if self.capacity_ml <= 0.0 or not math.isfinite(self.capacity_ml):
            raise ValueError(f"Vessel {self.vessel_id!r} capacity_ml must be > 0.")
        object.__setattr__(
            self,
            "initial_species_ml",
            {str(k): round(float(v), 6) for k, v in sorted(self.initial_species_ml.items()) if float(v) > 0},
        )

    @property
    def max_safe_fill_ml(self) -> float:
        """80% working volume ceiling leaving >= 20% thermal/gas-evolution headspace."""
        return round(HEADSPACE_FILL_FRACTION_LIMIT * self.capacity_ml, 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vessel_id": self.vessel_id,
            "capacity_ml": self.capacity_ml,
            "max_safe_fill_ml": self.max_safe_fill_ml,
            "pressurized": self.pressurized,
            "has_condenser": self.has_condenser,
            "initial_temp_c": self.initial_temp_c,
            "initial_species_ml": dict(self.initial_species_ml),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VesselSpec:
        raw_init = data.get("initial_species_ml")
        return cls(
            vessel_id=str(data["vessel_id"]),
            capacity_ml=float(data.get("capacity_ml", 50.0)),
            pressurized=bool(data.get("pressurized", False)),
            has_condenser=bool(data.get("has_condenser", False)),
            initial_temp_c=float(data.get("initial_temp_c", 25.0)),
            initial_species_ml=dict(raw_init) if isinstance(raw_init, Mapping) else {},
        )


@dataclass(frozen=True)
class ReactionStepNode:
    """Single synthesis/workup step node in ``ReactionProtocolDAG`` (``autolab-protocol-dag/v1``)."""

    node_id: str
    op: str
    vessel: str
    duration_s: float = 60.0
    reagent: str | None = None
    solvent: str | None = None
    volume_ml: float = 0.0
    target_temp_c: float | None = None
    from_vessel: str | None = None
    to_vessel: str | None = None
    aqueous_to_vessel: str | None = None
    organic_to_vessel: str | None = None
    dropwise: bool = False
    under_reflux_condenser: bool = False
    reads_resources: tuple[str, ...] = ()
    writes_resources: tuple[str, ...] = ()
    volume_deltas_nl: dict[str, int] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        op_norm = self.op.strip().lower()
        object.__setattr__(self, "op", op_norm)
        norm_solv = normalize_solvent_name(self.solvent)
        object.__setattr__(self, "solvent", norm_solv)

        # Populate canonical resource sets automatically if omitted
        reads = set(self.reads_resources)
        writes = set(self.writes_resources)
        deltas = dict(self.volume_deltas_nl)
        vol_nl = round(self.volume_ml * 1_000_000.0)

        if op_norm in ("cannula_transfer", "transfer", "dropwise_transfer"):
            src_v = self.from_vessel or self.vessel
            dst_v = self.to_vessel or self.vessel
            object.__setattr__(self, "from_vessel", src_v)
            object.__setattr__(self, "to_vessel", dst_v)
            reads.update({f"vessel:{src_v}", f"vessel:{dst_v}"})
            writes.update({f"vessel:{src_v}", f"vessel:{dst_v}"})
            if vol_nl > 0:
                deltas.setdefault(f"vessel:{src_v}", -vol_nl)
                deltas.setdefault(f"vessel:{dst_v}", vol_nl)
        elif op_norm in ("phase_split", "separate"):
            src_v = self.from_vessel or self.vessel
            object.__setattr__(self, "from_vessel", src_v)
            reads.add(f"vessel:{src_v}")
            writes.add(f"vessel:{src_v}")
            if self.aqueous_to_vessel:
                reads.add(f"vessel:{self.aqueous_to_vessel}")
                writes.add(f"vessel:{self.aqueous_to_vessel}")
            if self.organic_to_vessel:
                reads.add(f"vessel:{self.organic_to_vessel}")
                writes.add(f"vessel:{self.organic_to_vessel}")
        else:
            reads.add(f"vessel:{self.vessel}")
            writes.add(f"vessel:{self.vessel}")
            if op_norm in ("charge", "add", "dissolve", "quench", "extract") and vol_nl > 0:
                deltas.setdefault(f"vessel:{self.vessel}", vol_nl)
            if self.reagent:
                reads.add(f"reagent:{self.reagent}")

        object.__setattr__(self, "reads_resources", tuple(sorted(reads)))
        object.__setattr__(self, "writes_resources", tuple(sorted(writes)))
        object.__setattr__(self, "volume_deltas_nl", deltas)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_id": self.node_id,
            "op": self.op,
            "vessel": self.vessel,
            "duration_s": self.duration_s,
            "volume_ml": self.volume_ml,
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
            "volume_deltas_nl": dict(self.volume_deltas_nl),
        }
        if self.reagent is not None:
            out["reagent"] = self.reagent
        if self.solvent is not None:
            out["solvent"] = self.solvent
        if self.target_temp_c is not None:
            out["target_temp_c"] = self.target_temp_c
        if self.from_vessel is not None:
            out["from_vessel"] = self.from_vessel
        if self.to_vessel is not None:
            out["to_vessel"] = self.to_vessel
        if self.aqueous_to_vessel is not None:
            out["aqueous_to_vessel"] = self.aqueous_to_vessel
        if self.organic_to_vessel is not None:
            out["organic_to_vessel"] = self.organic_to_vessel
        if self.dropwise:
            out["dropwise"] = True
        if self.under_reflux_condenser:
            out["under_reflux_condenser"] = True
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReactionStepNode:
        raw_temp = data.get("target_temp_c")
        raw_deltas = data.get("volume_deltas_nl")
        raw_meta = data.get("metadata")
        return cls(
            node_id=str(data["node_id"]),
            op=str(data["op"]),
            vessel=str(data.get("vessel") or data.get("to_vessel") or data.get("from_vessel") or "flask_A"),
            duration_s=float(data.get("duration_s", 60.0)),
            reagent=str(data["reagent"]) if data.get("reagent") is not None else None,
            solvent=str(data["solvent"]) if data.get("solvent") is not None else None,
            volume_ml=float(data.get("volume_ml", 0.0)),
            target_temp_c=float(raw_temp) if raw_temp is not None else None,
            from_vessel=str(data["from_vessel"]) if data.get("from_vessel") is not None else None,
            to_vessel=str(data["to_vessel"]) if data.get("to_vessel") is not None else None,
            aqueous_to_vessel=(
                str(data["aqueous_to_vessel"]) if data.get("aqueous_to_vessel") is not None else None
            ),
            organic_to_vessel=(
                str(data["organic_to_vessel"]) if data.get("organic_to_vessel") is not None else None
            ),
            dropwise=bool(data.get("dropwise", False)),
            under_reflux_condenser=bool(data.get("under_reflux_condenser", False)),
            reads_resources=tuple(str(r) for r in data.get("reads_resources", ())),
            writes_resources=tuple(str(w) for w in data.get("writes_resources", ())),
            volume_deltas_nl=(
                {str(k): int(v) for k, v in raw_deltas.items()}
                if isinstance(raw_deltas, Mapping)
                else {}
            ),
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
        )


@dataclass(frozen=True)
class ReactionDAGEdge:
    """Directed causal dependency & temporal lag constraint ``src -> dst``."""

    src: str
    dst: str
    hazard: str = "RAW"
    resource: str | None = None
    min_lag_s: float = 0.0
    max_lag_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "src": self.src,
            "dst": self.dst,
            "hazard": self.hazard,
            "min_lag_s": self.min_lag_s,
            "max_lag_s": self.max_lag_s,
        }
        if self.resource is not None:
            out["resource"] = self.resource
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReactionDAGEdge:
        raw_max = data.get("max_lag_s")
        raw_res = data.get("resource")
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            hazard=str(data.get("hazard", "RAW")),
            resource=str(raw_res) if raw_res is not None else None,
            min_lag_s=float(data.get("min_lag_s", 0.0)),
            max_lag_s=float(raw_max) if raw_max is not None else None,
        )


def synthesize_vessel_hazard_edges(nodes: Sequence[ReactionStepNode]) -> list[ReactionDAGEdge]:
    """Synthesize Bernstein ``RAW``, ``WAR``, and ``WAW`` vessel edges from step declarations."""
    last_writer: dict[str, str] = {}
    readers_since_write: dict[str, list[str]] = defaultdict(list)
    edges: list[ReactionDAGEdge] = []

    for node in nodes:
        nid = node.node_id
        for res in node.reads_resources:
            if not res.startswith("vessel:"):
                continue  # Stock reagent bottles commute under read-only withdrawal
            writer = last_writer.get(res)
            if writer is not None and writer != nid:
                edges.append(ReactionDAGEdge(src=writer, dst=nid, hazard="RAW", resource=res))
            if res not in node.writes_resources and nid not in readers_since_write[res]:
                readers_since_write[res].append(nid)

        for res in node.writes_resources:
            if not res.startswith("vessel:"):
                continue
            readers = [r for r in readers_since_write.get(res, []) if r != nid]
            if readers:
                for r_id in readers:
                    edges.append(ReactionDAGEdge(src=r_id, dst=nid, hazard="WAR", resource=res))
            else:
                writer = last_writer.get(res)
                if writer is not None and writer != nid:
                    edges.append(ReactionDAGEdge(src=writer, dst=nid, hazard="WAW", resource=res))
            last_writer[res] = nid
            readers_since_write[res] = []

    return edges


def _coalesce_edges(edges: Sequence[ReactionDAGEdge]) -> tuple[ReactionDAGEdge, ...]:
    merged: dict[tuple[str, str], ReactionDAGEdge] = {}
    order: list[tuple[str, str]] = []
    for e in edges:
        key = (e.src, e.dst)
        prev = merged.get(key)
        if prev is None:
            merged[key] = e
            order.append(key)
            continue
        min_l = max(prev.min_lag_s, e.min_lag_s)
        if prev.max_lag_s is None:
            max_l = e.max_lag_s
        elif e.max_lag_s is None:
            max_l = prev.max_lag_s
        else:
            max_l = min(prev.max_lag_s, e.max_lag_s)
        merged[key] = ReactionDAGEdge(
            src=e.src,
            dst=e.dst,
            hazard=prev.hazard if prev.hazard != "EXPLICIT" else e.hazard,
            resource=prev.resource or e.resource,
            min_lag_s=min_l,
            max_lag_s=max_l,
        )
    return tuple(merged[k] for k in order)


@dataclass(frozen=True)
class ReactionProtocolDAG:
    """Convergent & divergent multi-vessel chemical synthesis DAG (``autolab-protocol-dag/v1``)."""

    dag_id: str
    nodes: tuple[ReactionStepNode, ...]
    edges: tuple[ReactionDAGEdge, ...]
    vessels: dict[str, VesselSpec]
    schema_version: str = SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for n in self.nodes:
            if n.node_id in seen:
                raise ReactionDAGError(f"Duplicate node_id {n.node_id!r}.")
            seen.add(n.node_id)
        object.__setattr__(self, "edges", _coalesce_edges(self.edges))
        v_copy = dict(self.vessels)
        for n in self.nodes:
            for vid in (n.vessel, n.from_vessel, n.to_vessel, n.aqueous_to_vessel, n.organic_to_vessel):
                if vid and vid not in v_copy:
                    v_copy[vid] = VesselSpec(vessel_id=vid, capacity_ml=50.0)
        object.__setattr__(self, "vessels", v_copy)
        object.__setattr__(self, "metadata", dict(self.metadata))

    def node_map(self) -> dict[str, ReactionStepNode]:
        return {n.node_id: n for n in self.nodes}

    def find_cycle(self) -> tuple[str, ...] | None:
        nmap = self.node_map()
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            if e.src in nmap and e.dst in nmap:
                if e.src == e.dst:
                    return (e.src, e.dst)
                adj[e.src].append(e.dst)
        color = {nid: 0 for nid in adj}
        parent: dict[str, str] = {}
        for start in adj:
            if color[start] != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            color[start] = 1
            while stack:
                u, idx = stack[-1]
                if idx < len(adj[u]):
                    stack[-1] = (u, idx + 1)
                    v = adj[u][idx]
                    if color[v] == 1:
                        cyc = [v]
                        cur = u
                        while cur != v:
                            cyc.append(cur)
                            cur = parent[cur]
                        cyc.append(v)
                        cyc.reverse()
                        return tuple(cyc)
                    if color[v] == 0:
                        parent[v] = u
                        color[v] = 1
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    stack.pop()
        return None

    def topological_order(self) -> tuple[str, ...]:
        """Return deterministic lexicographic Kahn topological sort."""
        nmap = self.node_map()
        pos = {n.node_id: i for i, n in enumerate(self.nodes)}
        indeg = {n.node_id: 0 for n in self.nodes}
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            if e.src not in nmap or e.dst not in nmap:
                raise ReactionDAGError(f"Edge ({e.src} -> {e.dst}) references missing node.")
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        q = deque(sorted((nid for nid, d in indeg.items() if d == 0), key=lambda x: pos[x]))
        out: list[str] = []
        while q:
            u = q.popleft()
            out.append(u)
            ready = []
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
            for v in sorted(ready, key=lambda x: pos[x]):
                q.append(v)
        if len(out) != len(self.nodes):
            cyc = self.find_cycle()
            raise ReactionDAGError(f"ReactionProtocolDAG is cyclic: {cyc}")
        return tuple(out)

    def reverse_priority_topological_order(self) -> tuple[str, ...]:
        """Return opposite tie-broken topological order to stress-test branch commutativity."""
        pos = {n.node_id: i for i, n in enumerate(self.nodes)}
        indeg = {n.node_id: 0 for n in self.nodes}
        adj: dict[str, list[str]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        ready = sorted((nid for nid, d in indeg.items() if d == 0), key=lambda x: -pos[x])
        out: list[str] = []
        while ready:
            u = ready.pop(0)
            out.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
            ready.sort(key=lambda x: -pos[x])
        return tuple(out)

    def topological_ranks(self) -> dict[str, int]:
        topo = self.topological_order()
        preds: dict[str, list[str]] = defaultdict(list)
        for e in self.edges:
            preds[e.dst].append(e.src)
        ranks: dict[str, int] = {}
        for nid in topo:
            ranks[nid] = (1 + max(ranks[p] for p in preds[nid])) if preds[nid] else 0
        return ranks

    def depth_layers(self) -> tuple[tuple[str, ...], ...]:
        if not self.nodes:
            return ()
        ranks = self.topological_ranks()
        pos = {n.node_id: i for i, n in enumerate(self.nodes)}
        max_r = max(ranks.values(), default=0)
        return tuple(
            tuple(sorted((nid for nid, r in ranks.items() if r == k), key=lambda x: pos[x]))
            for k in range(max_r + 1)
        )

    def transitive_reduction(self) -> ReactionProtocolDAG:
        """Prune redundant multi-hop edges while keeping all finite ``max_lag_s`` constraints."""
        topo = self.topological_order()
        nmap = self.node_map()
        adj: dict[str, list[ReactionDAGEdge]] = defaultdict(list)
        for e in self.edges:
            adj[e.src].append(e)
        t_idx = {nid: i for i, nid in enumerate(topo)}
        kept: list[ReactionDAGEdge] = []
        for u in topo:
            outs = adj[u]
            if len(outs) <= 1:
                kept.extend(outs)
                continue
            best_any = {e.dst: e.min_lag_s for e in outs}
            best_indirect: dict[str, float] = {}
            for p in range(t_idx[u] + 1, len(topo)):
                mid = topo[p]
                if mid not in best_any and mid not in best_indirect:
                    continue
                reach = max(best_any.get(mid, -1e18), best_indirect.get(mid, -1e18))
                for e2 in adj[mid]:
                    cand = reach + nmap[mid].duration_s + e2.min_lag_s
                    if cand > best_indirect.get(e2.dst, -1e18):
                        best_indirect[e2.dst] = cand
            for e in outs:
                if e.max_lag_s is not None:
                    kept.append(e)
                elif e.dst in best_indirect and best_indirect[e.dst] + 1e-9 >= e.min_lag_s:
                    continue
                else:
                    kept.append(e)
        return ReactionProtocolDAG(
            dag_id=self.dag_id,
            nodes=self.nodes,
            edges=tuple(kept),
            vessels=self.vessels,
            schema_version=self.schema_version,
            metadata=self.metadata,
        )

    @property
    def critical_path_s(self) -> float:
        if not self.nodes:
            return 0.0
        topo = self.topological_order()
        nmap = self.node_map()
        inc: dict[str, list[ReactionDAGEdge]] = defaultdict(list)
        for e in self.edges:
            inc[e.dst].append(e)
        es: dict[str, float] = {}
        for nid in topo:
            es[nid] = max(
                (es[e.src] + nmap[e.src].duration_s + e.min_lag_s for e in inc[nid]),
                default=0.0,
            )
        return round(max(es[nid] + nmap[nid].duration_s for nid in topo), 6)

    @property
    def dag_sha256(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "dag_id": self.dag_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "vessels": {k: v.to_dict() for k, v in sorted(self.vessels.items())},
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dag_id": self.dag_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "vessels": {k: v.to_dict() for k, v in sorted(self.vessels.items())},
            "dag_sha256": self.dag_sha256,
        }
        if self.find_cycle() is None:
            out["topological_order"] = list(self.topological_order())
            out["topological_ranks"] = self.topological_ranks()
            out["depth_layers"] = [list(layer) for layer in self.depth_layers()]
            out["critical_path_s"] = self.critical_path_s
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReactionProtocolDAG:
        raw_vessels = data.get("vessels", {})
        vessels = (
            {str(k): VesselSpec.from_dict(v) for k, v in raw_vessels.items()}
            if isinstance(raw_vessels, Mapping)
            else {}
        )
        raw_meta = data.get("metadata")
        return cls(
            dag_id=str(data.get("dag_id", "reaction_dag")),
            nodes=tuple(ReactionStepNode.from_dict(n) for n in data.get("nodes", ())),
            edges=tuple(ReactionDAGEdge.from_dict(e) for e in data.get("edges", ())),
            vessels=vessels,
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            metadata=dict(raw_meta) if isinstance(raw_meta, Mapping) else {},
        )

    @classmethod
    def from_steps(
        cls,
        dag_id: str,
        nodes: Sequence[ReactionStepNode],
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        explicit_edges: Sequence[ReactionDAGEdge] = (),
        reduce_transitive: bool = True,
        metadata: Mapping[str, Any] | None = None,
    ) -> ReactionProtocolDAG:
        haz_edges = synthesize_vessel_hazard_edges(nodes)
        dag = cls(
            dag_id=dag_id,
            nodes=tuple(nodes),
            edges=tuple(haz_edges) + tuple(explicit_edges),
            vessels=dict(vessels) if vessels is not None else {},
            metadata=dict(metadata) if metadata is not None else {},
        )
        if reduce_transitive and dag.find_cycle() is None:
            return dag.transitive_reduction()
        return dag

    def to_mermaid(self) -> str:
        lines = ["flowchart TD"]
        for n in self.nodes:
            lbl = f"{n.node_id}: {n.op} ({n.vessel})"
            if n.volume_ml > 0:
                lbl += f" {n.volume_ml:g}mL"
            if n.target_temp_c is not None:
                lbl += f" @ {n.target_temp_c:g}C"
            lines.append(f'    {n.node_id}["{lbl}"]')
        for e in self.edges:
            tag = e.hazard
            if e.max_lag_s is not None:
                tag += f" <={e.max_lag_s:g}s"
            lines.append(f'    {e.src} -->|"{tag}"| {e.dst}')
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Multi-Vessel Chemical Digital Twin & Cut-Invariant Simulator
# ---------------------------------------------------------------------------


@dataclass
class VesselTwinState:
    """Mutable digital-twin state of one reaction vessel along a DAG execution prefix."""

    vessel_id: str
    capacity_ml: float
    pressurized: bool
    has_condenser: bool
    temp_c: float
    species_ml: dict[str, float]
    active_organometallic: bool = False
    concentrated_pyrophoric: bool = False
    cumulative_evap_loss_ml: float = 0.0
    initial_solvent_ml: float = 0.0

    @property
    def volume_ml(self) -> float:
        liq = sum(v for k, v in self.species_ml.items() if v > 0.0 and not k.startswith("solute:"))
        return round(liq, 6)

    def copy(self) -> VesselTwinState:
        return VesselTwinState(
            vessel_id=self.vessel_id,
            capacity_ml=self.capacity_ml,
            pressurized=self.pressurized,
            has_condenser=self.has_condenser,
            temp_c=self.temp_c,
            species_ml=dict(self.species_ml),
            active_organometallic=self.active_organometallic,
            concentrated_pyrophoric=self.concentrated_pyrophoric,
            cumulative_evap_loss_ml=self.cumulative_evap_loss_ml,
            initial_solvent_ml=self.initial_solvent_ml,
        )

    def canonical_signature(self) -> tuple[Any, ...]:
        clean_sp = tuple(
            (k, round(v, 5)) for k, v in sorted(self.species_ml.items()) if v > _VOL_TOL_ML
        )
        return (
            round(self.volume_ml, 5),
            round(self.temp_c, 4),
            clean_sp,
            self.active_organometallic,
        )


def _init_fleet_state(dag: ReactionProtocolDAG) -> dict[str, VesselTwinState]:
    fleet: dict[str, VesselTwinState] = {}
    for vid, spec in dag.vessels.items():
        init_sp = dict(spec.initial_species_ml)
        init_solv = sum(
            amt for sk, amt in init_sp.items() if normalize_solvent_name(sk) in SOLVENT_THERMODYNAMICS
        )
        has_om = any(is_organometallic_species(sk) for sk in init_sp)
        fleet[vid] = VesselTwinState(
            vessel_id=vid,
            capacity_ml=spec.capacity_ml,
            pressurized=spec.pressurized,
            has_condenser=spec.has_condenser,
            temp_c=spec.initial_temp_c,
            species_ml=init_sp,
            active_organometallic=has_om,
            concentrated_pyrophoric=has_om,
            initial_solvent_ml=init_solv,
        )
    return fleet


def _apply_antoine_evaporation_step(
    vstate: VesselTwinState,
    *,
    temp_c: float,
    duration_s: float,
    under_condenser: bool,
) -> float:
    """Compute open-flask Antoine evaporative loss in mL over ``duration_s`` at ``temp_c``."""
    if vstate.pressurized or vstate.has_condenser or under_condenser:
        return 0.0
    if duration_s <= 0.0 or vstate.volume_ml <= _VOL_TOL_ML:
        return 0.0

    volatile_entries: list[tuple[str, SolventSpec, float]] = []
    for sp_key, amt_ml in vstate.species_ml.items():
        if amt_ml <= _VOL_TOL_ML:
            continue
        norm_s = normalize_solvent_name(sp_key)
        if norm_s and norm_s in SOLVENT_THERMODYNAMICS:
            volatile_entries.append((sp_key, SOLVENT_THERMODYNAMICS[norm_s], amt_ml))

    if not volatile_entries:
        return 0.0

    total_vol_solv = sum(x[2] for x in volatile_entries)
    total_loss = 0.0
    # Empirical open-neck round-bottom flask mass-transfer rate: 2.4 mL/hr at 760 mmHg
    k_neck_ml_per_hr = 2.4
    hours = duration_s / 3600.0

    for sp_key, s_spec, amt_ml in volatile_entries:
        mole_frac_approx = amt_ml / total_vol_solv
        p_mmhg = s_spec.vapor_pressure_mmhg(temp_c) * mole_frac_approx
        loss_i = min(amt_ml, max(0.0, k_neck_ml_per_hr * (p_mmhg / 760.0) * hours))
        new_amt = round(amt_ml - loss_i, 6)
        if new_amt > _VOL_TOL_ML:
            vstate.species_ml[sp_key] = new_amt
        else:
            vstate.species_ml.pop(sp_key, None)
        total_loss += loss_i

    vstate.cumulative_evap_loss_ml = round(vstate.cumulative_evap_loss_ml + total_loss, 6)
    return round(total_loss, 6)


def step_reaction_twin(
    fleet: dict[str, VesselTwinState],
    node: ReactionStepNode,
) -> list[dict[str, Any]]:
    """Advance ``fleet`` in-place across ``node`` and return step-local safety violations."""
    violations: list[dict[str, Any]] = []
    op = node.op

    if op in ("charge", "add", "dissolve", "quench", "extract"):
        vst = fleet[node.vessel]
        reagent_key = (node.reagent or "").strip().lower()
        solv_key = node.solvent

        # Check water-into-organometallic quench inversion BEFORE mutating state
        adding_neat_water = (
            reagent_key in NEAT_WATER_TOKENS
            or (solv_key in NEAT_WATER_TOKENS and not reagent_key)
        )
        adding_aq_into_concentrated = (
            vst.concentrated_pyrophoric
            and (
                adding_neat_water
                or solv_key in ("water", "sat_nh4cl", "aq_hcl", "brine")
                or reagent_key in ("water", "h2o", "sat_nh4cl", "aq_hcl")
            )
        )
        if (vst.active_organometallic and adding_neat_water) or adding_aq_into_concentrated:
            violations.append(
                {
                    "rule_id": "NO_WATER_INTO_ORGANOMETALLIC_INVERSION",
                    "node_id": node.node_id,
                    "vessel": vst.vessel_id,
                    "message": (
                        f"Incompatible water-into-organometallic quench/addition in {vst.vessel_id!r} "
                        f"at step {node.node_id!r}: adding {node.reagent or node.solvent!r} directly "
                        "into active/concentrated organometallic stock risks runaway exotherm/fire."
                    ),
                }
            )

        if node.volume_ml <= 0.0 and not node.metadata.get("solid_only"):
            violations.append(
                {
                    "rule_id": "EXPLICIT_REAGENT_VOLUME_REQUIRED",
                    "node_id": node.node_id,
                    "vessel": vst.vessel_id,
                    "message": f"Step {node.node_id!r} ({op}) has missing/zero liquid volume_ml.",
                }
            )

        if node.target_temp_c is not None:
            vst.temp_c = node.target_temp_c

        if solv_key and node.volume_ml > 0.0:
            vst.species_ml[solv_key] = round(vst.species_ml.get(solv_key, 0.0) + node.volume_ml, 6)
            vst.initial_solvent_ml = round(vst.initial_solvent_ml + node.volume_ml, 6)
            if node.reagent and normalize_solvent_name(node.reagent) != solv_key:
                # Track dissolved solute marker with nominal stoichiometric trace or explicit share
                vst.species_ml.setdefault(f"solute:{reagent_key}", 0.001)
        elif node.reagent and node.volume_ml > 0.0:
            norm_r_solv = normalize_solvent_name(node.reagent)
            key_to_use = norm_r_solv if norm_r_solv in SOLVENT_THERMODYNAMICS else reagent_key
            vst.species_ml[key_to_use] = round(vst.species_ml.get(key_to_use, 0.0) + node.volume_ml, 6)
            if key_to_use in SOLVENT_THERMODYNAMICS:
                vst.initial_solvent_ml = round(vst.initial_solvent_ml + node.volume_ml, 6)

        if is_organometallic_species(node.reagent):
            vst.active_organometallic = True
            has_non_om_substrate = any(
                k.startswith("solute:") and not is_organometallic_species(k)
                for k in vst.species_ml
            )
            if not has_non_om_substrate:
                vst.concentrated_pyrophoric = True

        if op == "quench" and not adding_neat_water and not vst.concentrated_pyrophoric:
            vst.active_organometallic = False

    elif op in ("cool", "heat", "heat_chill", "stir", "equilibrate"):
        vst = fleet[node.vessel]
        if node.target_temp_c is not None:
            vst.temp_c = node.target_temp_c

        # Check solvent boiling-point ceiling in open/unpressurized vessels without reflux condenser
        if not vst.pressurized and not vst.has_condenser and not node.under_reflux_condenser:
            for sp_key, amt in vst.species_ml.items():
                if amt <= _VOL_TOL_ML:
                    continue
                norm_s = normalize_solvent_name(sp_key)
                if norm_s and norm_s in SOLVENT_THERMODYNAMICS:
                    bp_c = SOLVENT_THERMODYNAMICS[norm_s].boiling_point_c
                    if vst.temp_c > bp_c + _TEMP_TOL_C:
                        violations.append(
                            {
                                "rule_id": "SOLVENT_BOILING_POINT_CEILING",
                                "node_id": node.node_id,
                                "vessel": vst.vessel_id,
                                "message": (
                                    f"Step {node.node_id!r} heats open/unpressurized {vst.vessel_id!r} "
                                    f"to {vst.temp_c:g} C above {norm_s!r} boiling point ({bp_c:g} C)."
                                ),
                            }
                        )

        _apply_antoine_evaporation_step(
            vst,
            temp_c=vst.temp_c,
            duration_s=node.duration_s,
            under_condenser=node.under_reflux_condenser,
        )

    elif op in ("cannula_transfer", "transfer", "dropwise_transfer"):
        src_id = node.from_vessel or node.vessel
        dst_id = node.to_vessel or node.vessel
        src = fleet[src_id]
        dst = fleet[dst_id]

        avail = src.volume_ml
        req_vol = node.volume_ml if node.volume_ml > 0.0 else avail
        if req_vol > avail + 1e-3 or avail <= _VOL_TOL_ML:
            violations.append(
                {
                    "rule_id": "VESSEL_UNDERFLOW",
                    "node_id": node.node_id,
                    "vessel": src_id,
                    "message": (
                        f"Transfer {node.node_id!r} requests {req_vol:g} mL from {src_id!r} "
                        f"holding only {avail:g} mL."
                    ),
                }
            )
        else:
            # Guard against transferring aqueous solution into concentrated pyrophoric vessel
            src_has_water = any(
                normalize_solvent_name(k) in ("water", "sat_nh4cl", "aq_hcl", "brine") and v > _VOL_TOL_ML
                for k, v in src.species_ml.items()
            )
            if src_has_water and dst.concentrated_pyrophoric:
                violations.append(
                    {
                        "rule_id": "NO_WATER_INTO_ORGANOMETALLIC_INVERSION",
                        "node_id": node.node_id,
                        "vessel": dst_id,
                        "message": (
                            f"Transfer {node.node_id!r} sends aqueous stream from {src_id!r} "
                            f"into concentrated organometallic stock in {dst_id!r}."
                        ),
                    }
                )

            frac = min(1.0, req_vol / avail) if avail > _VOL_TOL_ML else 0.0
            prev_dst_vol = dst.volume_ml
            for sp_k, sp_amt in list(src.species_ml.items()):
                moved = round(sp_amt * frac, 6)
                rem = round(sp_amt - moved, 6)
                if rem > _VOL_TOL_ML:
                    src.species_ml[sp_k] = rem
                else:
                    src.species_ml.pop(sp_k, None)
                if moved > _VOL_TOL_ML:
                    dst.species_ml[sp_k] = round(dst.species_ml.get(sp_k, 0.0) + moved, 6)

            dst.initial_solvent_ml = round(dst.initial_solvent_ml + src.initial_solvent_ml * frac, 6)
            src.initial_solvent_ml = round(max(0.0, src.initial_solvent_ml * (1.0 - frac)), 6)

            if node.target_temp_c is not None:
                dst.temp_c = node.target_temp_c
            elif not node.dropwise and (prev_dst_vol + req_vol) > _VOL_TOL_ML:
                # Adiabatic volume-weighted mixing temperature when no active cooling bath/dropwise control
                dst.temp_c = round(
                    (prev_dst_vol * dst.temp_c + req_vol * src.temp_c) / (prev_dst_vol + req_vol),
                    4,
                )

            if src.active_organometallic and frac > 0.0:
                dst.active_organometallic = True
                # Once added into substrate solution, no longer neat/unreacted stock
                dst.concentrated_pyrophoric = False
                if frac >= 0.999:
                    src.active_organometallic = False
                    src.concentrated_pyrophoric = False

    elif op in ("phase_split", "separate"):
        src_id = node.from_vessel or node.vessel
        src = fleet[src_id]
        if src.active_organometallic:
            violations.append(
                {
                    "rule_id": "UNQUENCHED_SEPARATORY_WORKUP",
                    "node_id": node.node_id,
                    "vessel": src_id,
                    "message": (
                        f"Cannot perform separatory phase split {node.node_id!r} on {src_id!r} "
                        "while unquenched organometallic reagent remains active."
                    ),
                }
            )
        aq_dst = fleet[node.aqueous_to_vessel] if node.aqueous_to_vessel else None
        org_dst = fleet[node.organic_to_vessel] if node.organic_to_vessel else None

        for sp_k, sp_amt in list(src.species_ml.items()):
            if sp_amt <= _VOL_TOL_ML:
                continue
            norm_s = normalize_solvent_name(sp_k)
            pclass = SOLVENT_THERMODYNAMICS[norm_s].phase_class if norm_s in SOLVENT_THERMODYNAMICS else "organic"
            if pclass == "aqueous":
                if aq_dst is not None:
                    aq_dst.species_ml[sp_k] = round(aq_dst.species_ml.get(sp_k, 0.0) + sp_amt, 6)
                    aq_dst.initial_solvent_ml = round(aq_dst.initial_solvent_ml + sp_amt, 6)
            elif pclass == "miscible_organic":
                # Partition miscible co-solvent (e.g. THF) 30% aqueous / 70% organic when both exist
                if aq_dst is not None and org_dst is not None:
                    aq_part = round(0.30 * sp_amt, 6)
                    org_part = round(sp_amt - aq_part, 6)
                    aq_dst.species_ml[sp_k] = round(aq_dst.species_ml.get(sp_k, 0.0) + aq_part, 6)
                    org_dst.species_ml[sp_k] = round(org_dst.species_ml.get(sp_k, 0.0) + org_part, 6)
                    aq_dst.initial_solvent_ml = round(aq_dst.initial_solvent_ml + aq_part, 6)
                    org_dst.initial_solvent_ml = round(org_dst.initial_solvent_ml + org_part, 6)
                elif org_dst is not None:
                    org_dst.species_ml[sp_k] = round(org_dst.species_ml.get(sp_k, 0.0) + sp_amt, 6)
            else:
                if org_dst is not None:
                    org_dst.species_ml[sp_k] = round(org_dst.species_ml.get(sp_k, 0.0) + sp_amt, 6)
                    if norm_s in SOLVENT_THERMODYNAMICS:
                        org_dst.initial_solvent_ml = round(org_dst.initial_solvent_ml + sp_amt, 6)
            src.species_ml.pop(sp_k, None)

    elif op == "dry":
        vst = fleet[node.vessel]
        # Drying over anhydrous MgSO4 / Na2SO4 removes residual trace water
        for w_key in ("water", "sat_nh4cl"):
            vst.species_ml.pop(w_key, None)

    elif op in ("evaporate", "rotavap", "concentrate"):
        vst = fleet[node.vessel]
        # Controlled rotary evaporation removes volatile organic solvents while retaining solute
        for sp_k in list(vst.species_ml.keys()):
            norm_s = normalize_solvent_name(sp_k)
            if norm_s in SOLVENT_THERMODYNAMICS:
                vst.species_ml.pop(sp_k, None)

    # Check Antoine evaporative boil-off ceiling on open non-evaporation steps
    if op not in ("evaporate", "rotavap", "concentrate", "phase_split", "separate"):
        for vid in {node.vessel, node.from_vessel, node.to_vessel}:
            if not vid:
                continue
            vst_chk = fleet[vid]
            if vst_chk.initial_solvent_ml > 1.0:
                evap_frac = vst_chk.cumulative_evap_loss_ml / vst_chk.initial_solvent_ml
                if evap_frac > DEFAULT_MAX_ANTOINE_EVAP_FRACTION + 1e-6:
                    violations.append(
                        {
                            "rule_id": "ANTOINE_EVAPORATION_BOUND_EXCEEDED",
                            "node_id": node.node_id,
                            "vessel": vid,
                            "message": (
                                f"Vessel {vid!r} lost {100.0 * evap_frac:.1f}% of solvent via "
                                f"open-flask vapor pressure ({vst_chk.cumulative_evap_loss_ml:.2f} mL "
                                f"> {100.0 * DEFAULT_MAX_ANTOINE_EVAP_FRACTION:.0f}% ceiling)."
                            ),
                        }
                    )

    return violations


# ---------------------------------------------------------------------------
# Formal Cut-Invariant Digital-Twin Verifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReactionVerificationReport:
    """Formal safety & cut-invariant rehearsal report for a ``ReactionProtocolDAG``."""

    verified: bool
    topological_ranks: dict[str, int] | None
    rank_certificate_valid: bool
    cycle_witness: tuple[str, ...] | None
    bernstein_races: tuple[dict[str, Any], ...]
    confluence_verified: bool
    confluence_mismatches: tuple[dict[str, Any], ...]
    cuts_checked: int
    headspace_violations: tuple[dict[str, Any], ...]
    chemical_safety_violations: tuple[dict[str, Any], ...]
    dbm_feasible: bool
    quench_schedule_witness: dict[str, float] | None
    deadline_cycle_certificate: dict[str, Any] | None
    final_vessel_states: dict[str, dict[str, Any]]

    def format_cegar_feedback(self) -> str:
        if self.verified:
            return "VERIFIED: all formal cut-invariant, confluence, chemical safety, and quench DBM checks passed."
        msgs: list[str] = []
        if self.cycle_witness:
            msgs.append(f"[CYCLE] {' -> '.join(self.cycle_witness)}")
        for race in self.bernstein_races:
            msgs.append(
                f"[BERNSTEIN_RACE:{race['hazard']}] Unordered conflict on {race['resource']} "
                f"between {race['node_u']} and {race['node_v']}."
            )
        for cm in self.confluence_mismatches:
            msgs.append(f"[CONFLUENCE_MISMATCH] {cm['message']}")
        for hv in self.headspace_violations:
            msgs.append(f"[HEADSPACE_80PCT_CUT] {hv['message']}")
        for cv in self.chemical_safety_violations:
            msgs.append(f"[CHEM_SAFETY:{cv['rule_id']}] {cv['message']}")
        if self.deadline_cycle_certificate:
            msgs.append(
                f"[QUENCH_DBM_INFEASIBLE] Negative cycle {self.deadline_cycle_certificate['cycle_vertices']} "
                f"(weight={self.deadline_cycle_certificate['total_weight_s']}s < 0)."
            )
        return "\n".join(msgs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "topological_ranks": dict(self.topological_ranks) if self.topological_ranks else None,
            "rank_certificate_valid": self.rank_certificate_valid,
            "cycle_witness": list(self.cycle_witness) if self.cycle_witness else None,
            "bernstein_races": [dict(r) for r in self.bernstein_races],
            "confluence_verified": self.confluence_verified,
            "confluence_mismatches": [dict(m) for m in self.confluence_mismatches],
            "cuts_checked": self.cuts_checked,
            "headspace_violations": [dict(h) for h in self.headspace_violations],
            "chemical_safety_violations": [dict(c) for c in self.chemical_safety_violations],
            "dbm_feasible": self.dbm_feasible,
            "quench_schedule_witness": (
                dict(self.quench_schedule_witness) if self.quench_schedule_witness else None
            ),
            "deadline_cycle_certificate": (
                dict(self.deadline_cycle_certificate) if self.deadline_cycle_certificate else None
            ),
            "final_vessel_states": dict(self.final_vessel_states),
        }


class FormalReactionDAGVerifier:
    """Formal verifier checking rank witness, Bernstein confluence, 80% headspace across all
    parallel poset cuts, solvent boiling points, Antoine evaporation, and quench DBM deadlines.
    """

    def __init__(self, *, max_enumerated_cuts: int = 2048) -> None:
        self.max_enumerated_cuts = max_enumerated_cuts

    @staticmethod
    def _check_bernstein_races(
        dag: ReactionProtocolDAG,
        topo: Sequence[str],
    ) -> tuple[dict[str, Any], ...]:
        idx_map = {nid: i for i, nid in enumerate(topo)}
        nmap = dag.node_map()
        adj: list[list[int]] = [[] for _ in topo]
        for e in dag.edges:
            if e.src in idx_map and e.dst in idx_map:
                adj[idx_map[e.src]].append(idx_map[e.dst])

        reach = [1 << i for i in range(len(topo))]
        for i in range(len(topo) - 1, -1, -1):
            m = reach[i]
            for j in adj[i]:
                m |= reach[j]
            reach[i] = m

        vessel_users: dict[str, list[tuple[int, bool, bool]]] = defaultdict(list)
        for i, nid in enumerate(topo):
            node = nmap[nid]
            r_s = {r for r in node.reads_resources if r.startswith("vessel:")}
            w_s = {w for w in node.writes_resources if w.startswith("vessel:")}
            for res in sorted(r_s | w_s):
                vessel_users[res].append((i, res in r_s, res in w_s))

        races: list[dict[str, Any]] = []
        for res, users in sorted(vessel_users.items()):
            for a_i in range(len(users)):
                i, _, w_i = users[a_i]
                for b_i in range(a_i + 1, len(users)):
                    j, _, w_j = users[b_i]
                    if not (w_i or w_j):
                        continue
                    if not (((reach[i] >> j) & 1) or ((reach[j] >> i) & 1)):
                        haz = "WAW" if (w_i and w_j) else ("RAW" if w_i else "WAR")
                        races.append(
                            {"node_u": topo[i], "node_v": topo[j], "resource": res, "hazard": haz}
                        )
        return tuple(races)

    @staticmethod
    def _simulate_order(
        dag: ReactionProtocolDAG,
        order: Sequence[str],
    ) -> tuple[
        dict[str, VesselTwinState],
        dict[str, dict[str, tuple[Any, ...]]],
        list[dict[str, Any]],
    ]:
        fleet = _init_fleet_state(dag)
        nmap = dag.node_map()
        join_pre_snapshots: dict[str, dict[str, tuple[Any, ...]]] = {}
        all_violations: list[dict[str, Any]] = []

        inc_count: dict[str, int] = defaultdict(int)
        for e in dag.edges:
            inc_count[e.dst] += 1

        for nid in order:
            node = nmap[nid]
            if inc_count[nid] >= 2:
                join_pre_snapshots[nid] = {
                    vid: vst.canonical_signature() for vid, vst in sorted(fleet.items())
                }
            step_viols = step_reaction_twin(fleet, node)
            all_violations.extend(step_viols)

        return fleet, join_pre_snapshots, all_violations

    def _verify_all_cuts_headspace(
        self,
        dag: ReactionProtocolDAG,
        topo: Sequence[str],
    ) -> tuple[int, tuple[dict[str, Any], ...]]:
        """Enumerate reachable downward-closed poset cuts (order ideals) and verify ``vol <= 0.80 * cap``."""
        n = len(topo)
        idx_map = {nid: i for i, nid in enumerate(topo)}
        nmap = dag.node_map()

        pred_mask = [0] * n
        for e in dag.edges:
            u_i, v_i = idx_map[e.src], idx_map[e.dst]
            pred_mask[v_i] |= 1 << u_i

        init_fleet = _init_fleet_state(dag)
        violations: list[dict[str, Any]] = []
        seen_vessels_flagged: set[tuple[str, str]] = set()

        for vid, vst in init_fleet.items():
            lim = HEADSPACE_FILL_FRACTION_LIMIT * vst.capacity_ml
            if vst.volume_ml > lim + _VOL_TOL_ML:
                violations.append(
                    {
                        "cut_nodes": [],
                        "vessel": vid,
                        "volume_ml": vst.volume_ml,
                        "max_safe_fill_ml": round(lim, 6),
                        "capacity_ml": vst.capacity_ml,
                        "message": (
                            f"Initial state of {vid!r} holds {vst.volume_ml:g} mL > 80% headspace "
                            f"limit {lim:g} mL (capacity {vst.capacity_ml:g} mL)."
                        ),
                    }
                )

        # BFS over bitmask order ideals I subseteq {0..n-1}
        queue: deque[tuple[int, dict[str, VesselTwinState]]] = deque([(0, init_fleet)])
        visited_masks: set[int] = {0}

        while queue and len(visited_masks) <= self.max_enumerated_cuts:
            mask, cur_fleet = queue.popleft()
            for i in range(n):
                if (mask >> i) & 1:
                    continue
                if (pred_mask[i] & mask) != pred_mask[i]:
                    continue  # Predecessors of node i not yet completed in this cut
                nxt_mask = mask | (1 << i)
                if nxt_mask in visited_masks:
                    continue
                visited_masks.add(nxt_mask)
                nxt_fleet = {k: v.copy() for k, v in cur_fleet.items()}
                node = nmap[topo[i]]
                _ = step_reaction_twin(nxt_fleet, node)

                cut_names = [topo[b] for b in range(n) if (nxt_mask >> b) & 1]
                for vid, vst in nxt_fleet.items():
                    lim = HEADSPACE_FILL_FRACTION_LIMIT * vst.capacity_ml
                    if vst.volume_ml > lim + _VOL_TOL_ML and (vid, node.node_id) not in seen_vessels_flagged:
                        seen_vessels_flagged.add((vid, node.node_id))
                        violations.append(
                            {
                                "cut_nodes": cut_names,
                                "trigger_node": node.node_id,
                                "vessel": vid,
                                "volume_ml": vst.volume_ml,
                                "max_safe_fill_ml": round(lim, 6),
                                "capacity_ml": vst.capacity_ml,
                                "message": (
                                    f"Parallel cut after {node.node_id!r} fills {vid!r} to "
                                    f"{vst.volume_ml:g} mL > 80% headspace limit {lim:g} mL "
                                    f"(capacity {vst.capacity_ml:g} mL; cut={cut_names})."
                                ),
                            }
                        )
                queue.append((nxt_mask, nxt_fleet))

        return len(visited_masks), tuple(violations)

    @staticmethod
    def _solve_quench_dbm(
        dag: ReactionProtocolDAG,
    ) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
        """Verify ``[min_lag_s, max_lag_s]`` temporal feasibility via Bellman-Ford DBM potentials."""
        nmap = dag.node_map()
        verts = [_ORIGIN_VERTEX] + [n.node_id for n in dag.nodes]
        dbm_edges: list[tuple[str, str, float, str]] = []

        for n in dag.nodes:
            dbm_edges.append((n.node_id, _ORIGIN_VERTEX, 0.0, f"t_start({n.node_id}) >= 0s"))

        for e in dag.edges:
            if e.src not in nmap or e.dst not in nmap:
                continue
            u_dur = nmap[e.src].duration_s
            dbm_edges.append(
                (
                    e.dst,
                    e.src,
                    -(u_dur + e.min_lag_s),
                    f"t_start({e.dst}) >= t_end({e.src}) + {e.min_lag_s:g}s",
                )
            )
            if e.max_lag_s is not None:
                dbm_edges.append(
                    (
                        e.src,
                        e.dst,
                        u_dur + e.max_lag_s,
                        f"t_start({e.dst}) <= t_end({e.src}) + {e.max_lag_s:g}s",
                    )
                )

        dist_to_z = {v: float("inf") for v in verts}
        dist_to_z[_ORIGIN_VERTEX] = 0.0
        pot = {v: 0.0 for v in verts}
        pred: dict[str, tuple[str, str, float, str]] = {}
        last_upd: str | None = None

        for it in range(len(verts)):
            last_upd = None
            upd_z = False
            for src, dst, w, desc in dbm_edges:
                if dist_to_z[dst] < float("inf") and w + dist_to_z[dst] < dist_to_z[src] - 1e-9:
                    dist_to_z[src] = w + dist_to_z[dst]
                    upd_z = True
                if pot[src] + w < pot[dst] - 1e-9:
                    pot[dst] = pot[src] + w
                    pred[dst] = (src, dst, w, desc)
                    last_upd = dst
            if last_upd is None and not upd_z and it > 0:
                break

        if last_upd is not None:
            cur = last_upd
            for _ in range(len(verts)):
                cur = pred[cur][0]
            seen_pos: dict[str, int] = {}
            chain: list[tuple[str, str, float, str]] = []
            walk = cur
            while walk not in seen_pos:
                seen_pos[walk] = len(chain)
                pe = pred[walk]
                chain.append(pe)
                walk = pe[0]
            cyc = list(reversed(chain[seen_pos[walk] :]))
            cyc_verts = [cyc[0][0]] + [c[1] for c in cyc]
            tot_w = round(sum(c[2] for c in cyc), 6)
            return None, {
                "cycle_vertices": cyc_verts,
                "constraints": [c[3] for c in cyc],
                "total_weight_s": tot_w,
            }

        starts = {
            n.node_id: (0.0 if abs(dist_to_z[n.node_id]) <= 1e-9 else round(-dist_to_z[n.node_id], 6))
            for n in dag.nodes
        }
        return starts, None

    def verify(self, dag: ReactionProtocolDAG) -> ReactionVerificationReport:
        """Execute full formal verification over ``dag``."""
        chem_violations: list[dict[str, Any]] = []
        if not dag.nodes:
            chem_violations.append(
                {
                    "rule_id": "NON_EMPTY_REACTION_DAG",
                    "node_id": "",
                    "vessel": "",
                    "message": "ReactionProtocolDAG must contain at least one step node.",
                }
            )

        for n in dag.nodes:
            if n.duration_s < 0.0:
                chem_violations.append(
                    {
                        "rule_id": "NON_NEGATIVE_DURATION",
                        "node_id": n.node_id,
                        "vessel": n.vessel,
                        "message": f"Step {n.node_id!r} has negative duration_s={n.duration_s}.",
                    }
                )
            if n.metadata.get("unspecified_volume"):
                chem_violations.append(
                    {
                        "rule_id": "EXPLICIT_REAGENT_VOLUME_REQUIRED",
                        "node_id": n.node_id,
                        "vessel": n.vessel,
                        "message": f"Step {n.node_id!r} omits required liquid volume.",
                    }
                )

        cyc = dag.find_cycle()
        if cyc is not None:
            return ReactionVerificationReport(
                verified=False,
                topological_ranks=None,
                rank_certificate_valid=False,
                cycle_witness=cyc,
                bernstein_races=(),
                confluence_verified=False,
                confluence_mismatches=(),
                cuts_checked=0,
                headspace_violations=(),
                chemical_safety_violations=tuple(chem_violations),
                dbm_feasible=False,
                quench_schedule_witness=None,
                deadline_cycle_certificate=None,
                final_vessel_states={},
            )

        topo_fwd = dag.topological_order()
        topo_rev = dag.reverse_priority_topological_order()
        ranks = dag.topological_ranks()
        rank_ok = all(ranks[e.src] < ranks[e.dst] for e in dag.edges)

        races = self._check_bernstein_races(dag, topo_fwd)

        fleet_fwd, joins_fwd, step_viols_fwd = self._simulate_order(dag, topo_fwd)
        fleet_rev, joins_rev, _ = self._simulate_order(dag, topo_rev)
        chem_violations.extend(step_viols_fwd)

        # Check quench deadline requirement: if any quench step exists, verify incoming edge has finite max_lag_s
        incoming_by_dst: dict[str, list[ReactionDAGEdge]] = defaultdict(list)
        for e in dag.edges:
            incoming_by_dst[e.dst].append(e)
        for n in dag.nodes:
            if n.op == "quench" and n.metadata.get("requires_quench_deadline"):
                inc_edges = incoming_by_dst.get(n.node_id, [])
                if not any(e.max_lag_s is not None for e in inc_edges):
                    chem_violations.append(
                        {
                            "rule_id": "QUENCH_MAX_LAG_REQUIRED",
                            "node_id": n.node_id,
                            "vessel": n.vessel,
                            "message": (
                                f"Exothermic quench step {n.node_id!r} lacks a finite max_lag_s "
                                "deadline edge from preceding reaction step."
                            ),
                        }
                    )

        # Compare terminal AND join-node stoichiometry/temperature across opposite linearizations
        mismatches: list[dict[str, Any]] = []
        for j_nid, snap_f in joins_fwd.items():
            snap_r = joins_rev.get(j_nid, {})
            if snap_f != snap_r:
                mismatches.append(
                    {
                        "location": f"join:{j_nid}",
                        "message": f"Join node {j_nid!r} state depends on branch linearization order.",
                    }
                )
        for vid in sorted(fleet_fwd):
            if fleet_fwd[vid].canonical_signature() != fleet_rev[vid].canonical_signature():
                mismatches.append(
                    {
                        "location": f"terminal:{vid}",
                        "message": (
                            f"Final vessel {vid!r} state diverges across topological orders: "
                            f"{fleet_fwd[vid].canonical_signature()} vs {fleet_rev[vid].canonical_signature()}."
                        ),
                    }
                )

        cuts_checked, headspace_viols = self._verify_all_cuts_headspace(dag, topo_fwd)
        sched_wit, dbm_cert = self._solve_quench_dbm(dag)
        dbm_ok = sched_wit is not None and dbm_cert is None
        confluence_ok = len(races) == 0 and len(mismatches) == 0

        final_summary = {
            vid: {
                "volume_ml": vst.volume_ml,
                "temp_c": vst.temp_c,
                "species_ml": dict(vst.species_ml),
                "active_organometallic": vst.active_organometallic,
                "cumulative_evap_loss_ml": vst.cumulative_evap_loss_ml,
            }
            for vid, vst in sorted(fleet_fwd.items())
        }

        verified = (
            rank_ok
            and confluence_ok
            and len(headspace_viols) == 0
            and len(chem_violations) == 0
            and dbm_ok
        )
        return ReactionVerificationReport(
            verified=verified,
            topological_ranks=ranks,
            rank_certificate_valid=rank_ok,
            cycle_witness=None,
            bernstein_races=races,
            confluence_verified=confluence_ok,
            confluence_mismatches=tuple(mismatches),
            cuts_checked=cuts_checked,
            headspace_violations=headspace_viols,
            chemical_safety_violations=tuple(chem_violations),
            dbm_feasible=dbm_ok,
            quench_schedule_witness=sched_wit,
            deadline_cycle_certificate=dbm_cert,
            final_vessel_states=final_summary,
        )


# ---------------------------------------------------------------------------
# LLM Non-Standard Chemistry Experimental-Section Compiler + CEGAR Repair
# ---------------------------------------------------------------------------


REACTION_DAG_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["dag_id", "nodes", "edges", "vessels"],
    "properties": {
        "dag_id": {"type": "string"},
        "vessels": {"type": "object"},
        "nodes": {"type": "array", "items": {"type": "object"}},
        "edges": {"type": "array", "items": {"type": "object"}},
    },
}


class ReactionLLMBackend(Protocol):
    """Pluggable LLM JSON-schema backend for ``LLMReactionDAGCompiler``."""

    def extract_reaction_dag_payload(
        self,
        experimental_text: str,
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Parse or repair a ``ReactionProtocolDAG`` JSON dictionary from ``experimental_text``."""


class OpenAICompatibleReactionClient:
    """Stdlib HTTPS OpenAI-compatible JSON-schema client for synthesis prose compilation."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.timeout_s = timeout_s

    def extract_reaction_dag_payload(
        self,
        experimental_text: str,
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ReactionDAGError("OPENAI_API_KEY is required for OpenAICompatibleReactionClient.")
        user_msg = f"Experimental procedure:\n{experimental_text}"
        if vessels:
            user_msg += f"\nDeclared vessels: {json.dumps({k: v.to_dict() for k, v in vessels.items()})}"
        if cegar_feedback:
            user_msg += f"\nRepair safety/formal counterexamples:\n{cegar_feedback}\nPrevious:\n{json.dumps(dict(previous_payload or {}))}"
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Compile the chemistry experimental paragraph into a convergent/divergent "
                        "autolab-protocol-dag/v1 ReactionProtocolDAG JSON object."
                    ),
                },
                {"role": "user", "content": user_msg},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "reaction_protocol_dag", "schema": REACTION_DAG_JSON_SCHEMA},
            },
            "temperature": 0.0,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        return dict(json.loads(parsed["choices"][0]["message"]["content"]))


class GeminiReactionClient:
    """Stdlib HTTPS Google Gemini JSON-schema client for synthesis prose compilation."""

    def __init__(self, *, model: str | None = None, api_key: str | None = None, timeout_s: float = 30.0) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s

    def extract_reaction_dag_payload(
        self,
        experimental_text: str,
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ReactionDAGError("GEMINI_API_KEY is required for GeminiReactionClient.")
        _ = vessels
        prompt = f"Compile this chemistry experimental text into autolab-protocol-dag/v1 JSON:\n{experimental_text}"
        if cegar_feedback:
            prompt += f"\nRepair:\n{cegar_feedback}\nPrevious:\n{json.dumps(dict(previous_payload or {}))}"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            f"?key={self.api_key}"
        )
        body = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        return dict(json.loads(parsed["candidates"][0]["content"]["parts"][0]["text"]))


class AnthropicReactionClient:
    """Stdlib HTTPS Anthropic structured tool-JSON client for synthesis prose compilation."""

    def __init__(self, *, model: str | None = None, api_key: str | None = None, timeout_s: float = 30.0) -> None:
        self.model = _resolve_llm_model(model)
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.timeout_s = timeout_s

    def extract_reaction_dag_payload(
        self,
        experimental_text: str,
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise ReactionDAGError("ANTHROPIC_API_KEY is required for AnthropicReactionClient.")
        _ = (vessels, previous_payload)
        prompt = f"Compile chemistry experimental prose into autolab-protocol-dag/v1 JSON:\n{experimental_text}"
        if cegar_feedback:
            prompt += f"\nRepair:\n{cegar_feedback}"
        body = {
            "model": self.model,
            "max_tokens": 4096,
            "tools": [
                {
                    "name": "emit_reaction_dag",
                    "description": "Emit convergent/divergent ReactionProtocolDAG JSON",
                    "input_schema": REACTION_DAG_JSON_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": "emit_reaction_dag"},
            "messages": [{"role": "user", "content": prompt}],
        }
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        for blk in parsed.get("content", ()):
            if blk.get("type") == "tool_use" and blk.get("name") == "emit_reaction_dag":
                return dict(blk["input"])
        raise ReactionDAGError("Anthropic response did not emit tool_use block.")


class CallableReactionLLMClient:
    """Wrapper adapting ``fn(text, feedback, prev) -> dict`` for deterministic CEGAR unit tests."""

    def __init__(
        self,
        fn: Callable[[str, str | None, Mapping[str, Any] | None], dict[str, Any]],
    ) -> None:
        self._fn = fn

    def extract_reaction_dag_payload(
        self,
        experimental_text: str,
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        _ = vessels
        return self._fn(experimental_text, cegar_feedback, previous_payload)


def _normalize_vessel_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip())
    if cleaned.lower().startswith("flask_"):
        suffix = cleaned[6:]
        return f"flask_{suffix.upper() if len(suffix) == 1 else suffix}"
    return cleaned


def _detect_solvent_in_fragment(fragment: str) -> str | None:
    low = fragment.lower()
    for alias in sorted(_SOLVENT_ALIASES.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", low):
            return _SOLVENT_ALIASES[alias]
    return None


def _detect_organometallic_in_fragment(fragment: str) -> str | None:
    for tok in ORGANOMETALLIC_PYROPHORIC_TOKENS:
        m = re.search(rf"\b({re.escape(tok)})\b", fragment, re.IGNORECASE)
        if m:
            return m.group(1)
    return None


def _apply_reaction_cegar_repairs(
    payload: Mapping[str, Any],
    feedback: str,
    locked_vessels: Mapping[str, VesselSpec] | None,
) -> dict[str, Any]:
    """Counterexample-guided structural repair for draft LLM chemistry DAGs."""
    repaired = json.loads(json.dumps(dict(payload)))
    nodes_raw: list[dict[str, Any]] = list(repaired.get("nodes", []))
    edges_raw: list[dict[str, Any]] = list(repaired.get("edges", []))
    vessels_raw: dict[str, dict[str, Any]] = dict(repaired.get("vessels", {}))
    locked_ids = set(locked_vessels.keys()) if locked_vessels else set()

    # 1. Repair inverted precedence cycles relative to node list order
    if "[CYCLE]" in feedback:
        pos = {str(n["node_id"]): idx for idx, n in enumerate(nodes_raw)}
        fixed_edges: list[dict[str, Any]] = []
        for e in edges_raw:
            eu, ev = str(e["src"]), str(e["dst"])
            if eu == ev:
                continue
            if pos.get(eu, 0) > pos.get(ev, 0):
                fl = dict(e)
                fl["src"], fl["dst"] = ev, eu
                fixed_edges.append(fl)
            else:
                fixed_edges.append(e)
        edges_raw = fixed_edges

    # 2. Synthesize missing Bernstein RAW/WAR/WAW vessel hazard edges
    if "[BERNSTEIN_RACE:" in feedback or "[CONFLUENCE_MISMATCH]" in feedback:
        temp_nodes = [ReactionStepNode.from_dict(n) for n in nodes_raw]
        haz = synthesize_vessel_hazard_edges(temp_nodes)
        existing = {(str(e["src"]), str(e["dst"])) for e in edges_raw}
        for he in haz:
            if (he.src, he.dst) not in existing and (he.dst, he.src) not in existing:
                edges_raw.append(he.to_dict())
                existing.add((he.src, he.dst))

    # 3. Upsize unlocked default glassware capacity when 80% headspace cut is exceeded
    if "[HEADSPACE_80PCT_CUT]" in feedback:
        for vid, vdict in vessels_raw.items():
            if vid not in locked_ids:
                cur_cap = float(vdict.get("capacity_ml", 50.0))
                for std_flask in (50.0, 100.0, 250.0, 500.0, 1000.0):
                    if std_flask > cur_cap * 1.25:
                        vdict["capacity_ml"] = std_flask
                        break

    # 4. Attach missing quench max_lag_s=60s deadline if flagged on repairable draft
    if "[CHEM_SAFETY:QUENCH_MAX_LAG_REQUIRED]" in feedback:
        quench_ids = {str(n["node_id"]) for n in nodes_raw if str(n.get("op")) == "quench"}
        for e in edges_raw:
            if str(e["dst"]) in quench_ids and e.get("max_lag_s") is None:
                e["max_lag_s"] = 60.0

    repaired["nodes"] = nodes_raw
    repaired["edges"] = edges_raw
    repaired["vessels"] = vessels_raw
    return repaired


class OfflineChemistryProseBackend:
    """Deterministic organic synthesis experimental-section parser supporting passive-voice
    convergent additions (``"To an ice-cooled solution of ... in Flask B was added dropwise a
    freshly prepared solution of ... in Flask A"``), parallel flask prep, deadline-bounded
    quenches, and divergent separatory-funnel phase splits.
    """

    def extract_reaction_dag_payload(
        self,
        experimental_text: str,
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        cegar_feedback: str | None = None,
        previous_payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if cegar_feedback and previous_payload is not None:
            return _apply_reaction_cegar_repairs(previous_payload, cegar_feedback, vessels)

        text = experimental_text.strip()
        if not text:
            raise ReactionDAGError("Experimental prose cannot be empty.")

        for pat in _VAGUE_AMOUNT_PATTERNS:
            m = pat.search(text)
            if m is not None:
                raise UnspecifiedReagentVolumeError(
                    f"Ambiguous/unspecified amount in experimental prose: {m.group(0)!r}."
                )

        # Fail-closed check for explicit water-into-organometallic quench inversions in prose
        inversion_pat = re.compile(
            r"\b(?:add|pour|charge|dispense|quench\s+by\s+adding)\s+(?:[^;]*?\b(?:water|h2o)\b[^;]*?)\s+"
            r"(?:directly\s+)?(?:to|into|onto)\s+(?:[^;]*?\b(?:rmgbr|memgbr|phmgbr|grignard|n-?buli|t-?buli|organolithium|lialh4|lah|nah)\b)",
            re.IGNORECASE,
        )
        if inversion_pat.search(text):
            raise IncompatibleQuenchInversionError(
                "Incompatible water-into-organometallic quench inversion detected in prose."
            )

        sentences = [
            s.strip()
            for s in re.split(r"(?<!\d)(?<!sat)(?<!aq)(?<!r\.t)\.\s+|;\s+|\n+", text)
            if s and s.strip()
        ]

        nodes: list[ReactionStepNode] = []
        explicit_edges: list[ReactionDAGEdge] = []
        vessel_specs: dict[str, VesselSpec] = dict(vessels) if vessels is not None else {}
        step_num = 0
        current_rxn_vessel = "flask_B"

        def _next_id(prefix: str) -> str:
            nonlocal step_num
            step_num += 1
            return f"rxn_{step_num:02d}_{prefix}"

        def _ensure_vessel(vid: str, min_needed_ml: float = 25.0) -> None:
            if vid in vessel_specs:
                return
            for std_cap in (50.0, 100.0, 250.0, 500.0):
                if std_cap >= min_needed_ml / 0.65:
                    vessel_specs[vid] = VesselSpec(vessel_id=vid, capacity_ml=std_cap)
                    return
            vessel_specs[vid] = VesselSpec(vessel_id=vid, capacity_ml=max(100.0, min_needed_ml * 2.0))

        # Pattern 1: Passive-voice convergent cannula/dropwise addition:
        # "To an <temp> solution of <substrate> (<vol> <solv>) in <Flask B> was added [dropwise]
        #  a [freshly prepared] solution of <reagent> (prepared separately in <Flask A> ...)"
        conv_pat = re.compile(
            r"^To\s+a(?:n)?\s+(?P<b_prefix>[^()]*?)solution\s+of\s+(?P<substrate>[^()]+?)\s*"
            r"(?:\((?P<b_paren>[^)]+)\))?\s+in\s+(?P<vessel_b>Flask\s+[A-Za-z0-9_]+|[A-Za-z0-9_]+)\s+"
            r"was\s+added\s+(?P<add_manner>dropwise\s+)?(?:via\s+cannula\s+)?"
            r"(?:a\s+(?:freshly\s+prepared\s+)?solution\s+of\s+)?(?P<donor_reagent>[A-Za-z0-9_-]+)"
            r"(?:\s*\((?P<a_paren>prepared[^)]+)\))?",
            re.IGNORECASE,
        )

        for sent in sentences:
            m_conv = conv_pat.search(sent)
            if m_conv is not None:
                vessel_b = _normalize_vessel_id(m_conv.group("vessel_b"))
                current_rxn_vessel = vessel_b
                b_paren = m_conv.group("b_paren") or ""
                if not b_paren:
                    raise UnspecifiedReagentVolumeError(
                        f"Missing explicit solvent/reagent volume for {vessel_b} in: {sent!r}"
                    )
                vol_b_ml = parse_chem_volume_ml(b_paren)
                solv_b = _detect_solvent_in_fragment(b_paren) or "thf"
                substrate_name = re.sub(r"\s+", "_", m_conv.group("substrate").strip().lower())
                temp_b = parse_chem_temperature_c(m_conv.group("b_prefix"), default_c=25.0)
                assert temp_b is not None

                donor_reagent = m_conv.group("donor_reagent").strip()
                a_paren = m_conv.group("a_paren") or ""
                dropwise = bool(m_conv.group("add_manner"))

                vol_a_ml = 0.0
                vessel_a = "flask_A"
                if a_paren:
                    va_m = re.search(r"\bin\s+(Flask\s+[A-Za-z0-9_]+|[A-Za-z0-9_]+)\b", a_paren, re.IGNORECASE)
                    if va_m:
                        vessel_a = _normalize_vessel_id(va_m.group(1))
                    vol_a_ml = parse_chem_volume_ml(a_paren)
                    solv_a = _detect_solvent_in_fragment(a_paren) or "et2o"
                    temp_a = parse_chem_temperature_c(a_paren, default_c=25.0)
                    dur_a = parse_chem_duration_s(a_paren, default_s=1800.0)

                    _ensure_vessel(vessel_a, vol_a_ml)
                    # Branch 1: Prepare organometallic/donor reagent in Flask A
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"charge_{vessel_a}"),
                            op="charge",
                            vessel=vessel_a,
                            duration_s=120.0,
                            reagent=donor_reagent,
                            solvent=solv_a,
                            volume_ml=vol_a_ml,
                            target_temp_c=25.0,
                        )
                    )
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"prep_{vessel_a}"),
                            op="stir",
                            vessel=vessel_a,
                            duration_s=dur_a,
                            target_temp_c=temp_a,
                        )
                    )

                _ensure_vessel(vessel_b, vol_b_ml + vol_a_ml + 15.0)
                # Branch 2 (Parallel): Dissolve substrate & pre-cool Flask B
                nodes.append(
                    ReactionStepNode(
                        node_id=_next_id(f"dissolve_{vessel_b}"),
                        op="dissolve",
                        vessel=vessel_b,
                        duration_s=120.0,
                        reagent=substrate_name,
                        solvent=solv_b,
                        volume_ml=vol_b_ml,
                        target_temp_c=25.0,
                    )
                )
                if abs(temp_b - 25.0) > 1e-3:
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"cool_{vessel_b}"),
                            op="cool",
                            vessel=vessel_b,
                            duration_s=300.0,
                            target_temp_c=temp_b,
                        )
                    )

                # Convergent Join Node: Quantitative cannula / dropwise transfer Flask A -> Flask B
                nodes.append(
                    ReactionStepNode(
                        node_id=_next_id(f"cannula_{vessel_a}_to_{vessel_b}"),
                        op="cannula_transfer",
                        vessel=vessel_b,
                        from_vessel=vessel_a,
                        to_vessel=vessel_b,
                        volume_ml=0.0,
                        duration_s=300.0 if dropwise else 120.0,
                        target_temp_c=temp_b,
                        dropwise=dropwise,
                        metadata={"nominal_volume_ml": vol_a_ml},
                    )
                )
                continue

            # Pattern 2: "After stirring <dur>, quench [immediately (<= <lag>)] with <reagent> (<vol>)"
            if re.search(r"\bquench\b", sent, re.IGNORECASE):
                stir_m = re.search(
                    r"\bafter\s+stirring\s+(?:for\s+)?(\d+(?:\.\d+)?\s*(?:s|sec|secs|m|min|mins|minutes|h|hr|hrs|hours))\b",
                    sent,
                    re.IGNORECASE,
                )
                prev_stir_id: str | None = None
                if stir_m is not None:
                    stir_dur = parse_chem_duration_s(stir_m.group(1))
                    prev_stir_id = _next_id(f"stir_{current_rxn_vessel}")
                    nodes.append(
                        ReactionStepNode(
                            node_id=prev_stir_id,
                            op="stir",
                            vessel=current_rxn_vessel,
                            duration_s=stir_dur,
                        )
                    )

                # Extract quench volume — fail closed if unspecified!
                q_clause = sent[sent.lower().find("quench") :]
                vol_q_ml = parse_chem_volume_ml(q_clause)
                q_solv = _detect_solvent_in_fragment(q_clause) or "sat_nh4cl"
                q_reagent = "water" if re.search(r"\b(?:neat\s+)?(?:water|h2o)\b", q_clause, re.IGNORECASE) and "nh4cl" not in q_clause.lower() else q_solv

                lag_m = re.search(
                    r"(?:<=?\s*|at\s+most\s+|within\s+(?:at\s+most\s+)?)(\d+(?:\.\d+)?\s*(?:s|sec|secs|seconds|m|min|mins|minutes))",
                    q_clause,
                    re.IGNORECASE,
                )
                max_lag_s = parse_chem_duration_s(lag_m.group(1)) if lag_m else 60.0

                q_id = _next_id(f"quench_{current_rxn_vessel}")
                nodes.append(
                    ReactionStepNode(
                        node_id=q_id,
                        op="quench",
                        vessel=current_rxn_vessel,
                        duration_s=120.0,
                        reagent=q_reagent,
                        solvent=q_solv,
                        volume_ml=vol_q_ml,
                        metadata={"requires_quench_deadline": True},
                    )
                )
                src_for_lag = prev_stir_id or (nodes[-2].node_id if len(nodes) >= 2 else None)
                if src_for_lag is not None:
                    explicit_edges.append(
                        ReactionDAGEdge(
                            src=src_for_lag,
                            dst=q_id,
                            hazard="RAW",
                            resource=f"vessel:{current_rxn_vessel}",
                            max_lag_s=max_lag_s,
                        )
                    )
                continue

            # Pattern 3: Divergent separatory-funnel phase split
            if re.search(r"\b(?:separate|split)\s+(?:the\s+)?(?:phases|layers)\b", sent, re.IGNORECASE):
                aq_m = re.search(r"aqueous[_\s]+(?:phase|layer|flask)?\s*([A-Za-z0-9_]+)", sent, re.IGNORECASE)
                org_m = re.search(r"organic[_\s]+(?:phase|layer|flask)?\s*([A-Za-z0-9_]+)", sent, re.IGNORECASE)
                aq_v = f"aqueous_phase_{aq_m.group(1)}" if aq_m and not aq_m.group(1).startswith("aqueous") else "aqueous_phase_C"
                org_v = f"organic_phase_{org_m.group(1)}" if org_m and not org_m.group(1).startswith("organic") else "organic_phase_D"
                _ensure_vessel(aq_v, 40.0)
                _ensure_vessel(org_v, 40.0)
                nodes.append(
                    ReactionStepNode(
                        node_id=_next_id("phase_split"),
                        op="phase_split",
                        vessel=current_rxn_vessel,
                        from_vessel=current_rxn_vessel,
                        aqueous_to_vessel=aq_v,
                        organic_to_vessel=org_v,
                        duration_s=180.0,
                    )
                )
                # Check inline parallel workup clauses e.g. "extract aqueous ... while drying organic ..."
                if re.search(r"\bextract\b", sent, re.IGNORECASE):
                    ex_vol = parse_chem_volume_ml(sent)
                    ex_solv = _detect_solvent_in_fragment(sent) or "etoac"
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"extract_{aq_v}"),
                            op="extract",
                            vessel=aq_v,
                            solvent=ex_solv,
                            volume_ml=ex_vol,
                            duration_s=180.0,
                        )
                    )
                if re.search(r"\bdry(?:ing)?\s+.*\bmgso4\b|\bna2so4\b", sent, re.IGNORECASE):
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"dry_{org_v}"),
                            op="dry",
                            vessel=org_v,
                            duration_s=180.0,
                        )
                    )
                if re.search(r"\b(?:rotavap|concentrat|evaporat)\w*\b", sent, re.IGNORECASE):
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"evap_{org_v}"),
                            op="evaporate",
                            vessel=org_v,
                            duration_s=300.0,
                        )
                    )
                continue

            # Pattern 4: Standalone extraction / drying / evaporation workup sentence
            if re.search(r"\b(?:extract|dry(?:ing)?|rotavap|concentrat|evaporat)\b", sent, re.IGNORECASE):
                aq_hit = re.search(r"aqueous[_\s]+(?:phase|layer|flask)?\s*([A-Za-z0-9_]+)", sent, re.IGNORECASE)
                org_hit = re.search(r"organic[_\s]+(?:phase|layer|flask)?\s*([A-Za-z0-9_]+)", sent, re.IGNORECASE)
                aq_target = f"aqueous_phase_{aq_hit.group(1)}" if aq_hit and not aq_hit.group(1).startswith("aqueous") else "aqueous_phase_C"
                org_target = f"organic_phase_{org_hit.group(1)}" if org_hit and not org_hit.group(1).startswith("organic") else "organic_phase_D"

                if re.search(r"\bextract\b", sent, re.IGNORECASE):
                    ex_vol = parse_chem_volume_ml(sent)
                    ex_solv = _detect_solvent_in_fragment(sent) or "etoac"
                    _ensure_vessel(aq_target, ex_vol * 2.0)
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"extract_{aq_target}"),
                            op="extract",
                            vessel=aq_target,
                            reagent=ex_solv,
                            solvent=ex_solv,
                            volume_ml=ex_vol,
                            duration_s=180.0,
                        )
                    )
                if re.search(r"\bdry(?:ing)?\b", sent, re.IGNORECASE):
                    _ensure_vessel(org_target, 40.0)
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"dry_{org_target}"),
                            op="dry",
                            vessel=org_target,
                            duration_s=180.0,
                        )
                    )
                if re.search(r"\b(?:rotavap|concentrat|evaporat)\w*\b", sent, re.IGNORECASE):
                    _ensure_vessel(org_target, 40.0)
                    nodes.append(
                        ReactionStepNode(
                            node_id=_next_id(f"evap_{org_target}"),
                            op="evaporate",
                            vessel=org_target,
                            duration_s=300.0,
                        )
                    )
                continue

            # Generic explicit bench step (e.g. "Heat Flask A to 50 C for 10 min", "Add 5.0 mL THF to Flask A")
            v_match = re.search(r"\b(Flask\s+[A-Za-z0-9_]+|(?:aqueous|organic)_phase_[A-Za-z0-9_]+)\b", sent, re.IGNORECASE)
            target_v = _normalize_vessel_id(v_match.group(1)) if v_match else current_rxn_vessel
            current_rxn_vessel = target_v

            if re.search(r"\b(?:heat|warm|cool|chill)\b", sent, re.IGNORECASE):
                t_c = parse_chem_temperature_c(sent, default_c=25.0)
                dur = parse_chem_duration_s(sent, default_s=300.0)
                under_reflux = bool(re.search(r"\breflux\b|\bcondenser\b", sent, re.IGNORECASE))
                _ensure_vessel(target_v, 30.0)
                nodes.append(
                    ReactionStepNode(
                        node_id=_next_id(f"thermal_{target_v}"),
                        op="heat" if (t_c is not None and t_c > 25.0) else "cool",
                        vessel=target_v,
                        duration_s=dur,
                        target_temp_c=t_c,
                        under_reflux_condenser=under_reflux,
                    )
                )
            elif re.search(r"\b(?:add|charge|dissolve)\b", sent, re.IGNORECASE):
                vol_ml = parse_chem_volume_ml(sent)
                solv = _detect_solvent_in_fragment(sent)
                om = _detect_organometallic_in_fragment(sent)
                _ensure_vessel(target_v, vol_ml * 2.0)
                nodes.append(
                    ReactionStepNode(
                        node_id=_next_id(f"add_{target_v}"),
                        op="add",
                        vessel=target_v,
                        duration_s=120.0,
                        reagent=om or solv or "reagent",
                        solvent=solv,
                        volume_ml=vol_ml,
                    )
                )
            elif re.search(r"\bstir\b", sent, re.IGNORECASE):
                dur = parse_chem_duration_s(sent, default_s=600.0)
                t_c = parse_chem_temperature_c(sent, default_c=None)
                _ensure_vessel(target_v, 30.0)
                nodes.append(
                    ReactionStepNode(
                        node_id=_next_id(f"stir_{target_v}"),
                        op="stir",
                        vessel=target_v,
                        duration_s=dur,
                        target_temp_c=t_c,
                    )
                )

        dag = ReactionProtocolDAG.from_steps(
            "compiled_reaction_dag",
            nodes,
            vessels=vessel_specs,
            explicit_edges=explicit_edges,
            reduce_transitive=True,
            metadata={"source_format": "experimental_prose"},
        )
        return dag.to_dict()


@dataclass(frozen=True)
class ReactionCompilationResult:
    """Output of ``LLMReactionDAGCompiler.compile`` with CEGAR safety-repair audit trace."""

    verified: bool
    dag: ReactionProtocolDAG | None
    report: ReactionVerificationReport | None
    cegar_iterations: int
    cegar_trace: tuple[dict[str, Any], ...]
    halted_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": self.verified,
            "dag": self.dag.to_dict() if self.dag is not None else None,
            "report": self.report.to_dict() if self.report is not None else None,
            "cegar_iterations": self.cegar_iterations,
            "cegar_trace": [dict(t) for t in self.cegar_trace],
            "halted_reason": self.halted_reason,
        }


class LLMReactionDAGCompiler:
    """Compiles messy chemistry experimental sections into formally verified ``ReactionProtocolDAG``s."""

    def __init__(
        self,
        backend: ReactionLLMBackend | None = None,
        verifier: FormalReactionDAGVerifier | None = None,
    ) -> None:
        self.backend: ReactionLLMBackend = backend or OfflineChemistryProseBackend()
        self.verifier = verifier or FormalReactionDAGVerifier()

    def compile(
        self,
        experimental_text: str,
        *,
        vessels: Mapping[str, VesselSpec] | None = None,
        max_repairs: int = 3,
        strict: bool = False,
    ) -> ReactionCompilationResult:
        """Compile ``experimental_text`` with bounded CEGAR verifier-feedback safety repair."""
        feedback: str | None = None
        prev_payload: dict[str, Any] | None = None
        trace: list[dict[str, Any]] = []
        last_dag: ReactionProtocolDAG | None = None
        last_report: ReactionVerificationReport | None = None

        non_repairable_rules = frozenset(
            {
                "NO_WATER_INTO_ORGANOMETALLIC_INVERSION",
                "EXPLICIT_REAGENT_VOLUME_REQUIRED",
                "SOLVENT_BOILING_POINT_CEILING",
            }
        )

        for attempt in range(max_repairs + 1):
            try:
                payload = self.backend.extract_reaction_dag_payload(
                    experimental_text,
                    vessels=vessels,
                    cegar_feedback=feedback,
                    previous_payload=prev_payload,
                )
                if attempt > 0 and feedback and payload == prev_payload:
                    payload = _apply_reaction_cegar_repairs(payload, feedback, vessels)
                last_dag = ReactionProtocolDAG.from_dict(payload)
                last_report = self.verifier.verify(last_dag)
            except (UnspecifiedReagentVolumeError, IncompatibleQuenchInversionError) as exc:
                if strict:
                    raise
                trace.append({"iteration": attempt, "verified": False, "feedback": str(exc)})
                return ReactionCompilationResult(
                    verified=False,
                    dag=None,
                    report=None,
                    cegar_iterations=len(trace),
                    cegar_trace=tuple(trace),
                    halted_reason=str(exc),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                feedback = f"[SCHEMA_ERROR] {exc}"
                trace.append({"iteration": attempt, "verified": False, "feedback": feedback})
                continue

            feedback = last_report.format_cegar_feedback()
            trace.append(
                {"iteration": attempt, "verified": last_report.verified, "feedback": feedback}
            )
            if last_report.verified:
                return ReactionCompilationResult(
                    verified=True,
                    dag=last_dag,
                    report=last_report,
                    cegar_iterations=len(trace),
                    cegar_trace=tuple(trace),
                    halted_reason=None,
                )

            # Fail closed immediately on non-repairable chemical safety hazards
            fatal = [
                v["rule_id"]
                for v in last_report.chemical_safety_violations
                if v["rule_id"] in non_repairable_rules
            ]
            if fatal:
                if strict:
                    if "NO_WATER_INTO_ORGANOMETALLIC_INVERSION" in fatal:
                        raise IncompatibleQuenchInversionError(feedback)
                    if "EXPLICIT_REAGENT_VOLUME_REQUIRED" in fatal:
                        raise UnspecifiedReagentVolumeError(feedback)
                    raise ReactionDAGError(feedback)
                return ReactionCompilationResult(
                    verified=False,
                    dag=last_dag,
                    report=last_report,
                    cegar_iterations=len(trace),
                    cegar_trace=tuple(trace),
                    halted_reason=feedback,
                )

            prev_payload = payload

        halt_reason = feedback or "Formal reaction DAG verification failed."
        if strict:
            raise ReactionDAGError(halt_reason)
        return ReactionCompilationResult(
            verified=False,
            dag=last_dag,
            report=last_report,
            cegar_iterations=len(trace),
            cegar_trace=tuple(trace),
            halted_reason=halt_reason,
        )


# ---------------------------------------------------------------------------
# Built-in Showcase & CLI Entrypoint (python -m lab_rehearsal.protocol_dag)
# ---------------------------------------------------------------------------


def build_reference_grignard_convergent_divergent_dag() -> ReactionProtocolDAG:
    """Build the canonical convergent/divergent multi-vessel Grignard synthesis & workup DAG."""
    vessels = {
        "flask_A": VesselSpec("flask_A", capacity_ml=50.0),
        "flask_B": VesselSpec("flask_B", capacity_ml=100.0),
        "aqueous_phase_C": VesselSpec("aqueous_phase_C", capacity_ml=100.0),
        "organic_phase_D": VesselSpec("organic_phase_D", capacity_ml=100.0),
    }
    nodes = (
        # Branch 1: Prepare RMgBr in Flask A (Et2O at RT)
        ReactionStepNode(
            "prep_a_charge",
            "charge",
            "flask_A",
            duration_s=120.0,
            reagent="RMgBr",
            solvent="et2o",
            volume_ml=15.0,
            target_temp_c=25.0,
        ),
        ReactionStepNode("prep_a_stir", "stir", "flask_A", duration_s=1800.0, target_temp_c=25.0),
        # Branch 2: Dissolve substrate ketone & cool Flask B to -78 C in parallel
        ReactionStepNode(
            "prep_b_dissolve",
            "dissolve",
            "flask_B",
            duration_s=120.0,
            reagent="ketone_1",
            solvent="thf",
            volume_ml=15.0,
            target_temp_c=25.0,
        ),
        ReactionStepNode("prep_b_cool", "cool", "flask_B", duration_s=600.0, target_temp_c=-78.0),
        # Join Node: Quantitative cannula transfer Flask A -> Flask B at -78 C
        ReactionStepNode(
            "join_cannula",
            "cannula_transfer",
            "flask_B",
            from_vessel="flask_A",
            to_vessel="flask_B",
            volume_ml=0.0,
            duration_s=300.0,
            target_temp_c=-78.0,
            dropwise=True,
            metadata={"nominal_volume_ml": 15.0},
        ),
        ReactionStepNode("rxn_stir", "stir", "flask_B", duration_s=900.0, target_temp_c=0.0),
        # Exothermic Quench within max_lag_s <= 60s
        ReactionStepNode(
            "rxn_quench",
            "quench",
            "flask_B",
            duration_s=120.0,
            reagent="sat_nh4cl",
            solvent="sat_nh4cl",
            volume_ml=20.0,
            target_temp_c=0.0,
            metadata={"requires_quench_deadline": True},
        ),
        # Split Node: Separatory funnel phase split into aqueous_phase_C || organic_phase_D
        ReactionStepNode(
            "workup_split",
            "phase_split",
            "flask_B",
            from_vessel="flask_B",
            aqueous_to_vessel="aqueous_phase_C",
            organic_to_vessel="organic_phase_D",
            duration_s=180.0,
        ),
        # Parallel Workup Branch 1: Back-extract aqueous_phase_C with EtOAc
        ReactionStepNode(
            "aq_back_extract",
            "extract",
            "aqueous_phase_C",
            duration_s=180.0,
            reagent="etoac",
            solvent="etoac",
            volume_ml=15.0,
        ),
        # Parallel Workup Branch 2: Dry organic_phase_D over MgSO4 + rotary evaporation
        ReactionStepNode("org_dry_mgso4", "dry", "organic_phase_D", duration_s=180.0),
        ReactionStepNode("org_rotavap", "evaporate", "organic_phase_D", duration_s=300.0),
    )
    explicit = (
        ReactionDAGEdge("rxn_stir", "rxn_quench", hazard="RAW", resource="vessel:flask_B", max_lag_s=60.0),
    )
    return ReactionProtocolDAG.from_steps(
        "grignard_convergent_divergent_v1",
        nodes,
        vessels=vessels,
        explicit_edges=explicit,
    )


def _select_reaction_backend(name: str) -> ReactionLLMBackend:
    norm = name.strip().lower()
    if norm == "offline":
        return OfflineChemistryProseBackend()
    if norm == "openai":
        return OpenAICompatibleReactionClient()
    if norm == "gemini":
        return GeminiReactionClient()
    if norm == "anthropic":
        return AnthropicReactionClient()
    raise ValueError(f"Unsupported backend {name!r}.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lab_rehearsal.protocol_dag",
        description="Compile and formally verify convergent/divergent multi-vessel reaction DAGs.",
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="Run convergent/divergent Grignard DAG + experimental prose demo.")

    p_comp = sub.add_parser("compile", help="Compile and verify a chemistry experimental paragraph.")
    p_comp.add_argument("text_or_path", type=str, help="Experimental prose or .txt path.")
    p_comp.add_argument("--backend", default="offline", choices=["offline", "openai", "gemini", "anthropic"])
    p_comp.add_argument("--max-repairs", type=int, default=3)

    p_ver = sub.add_parser("verify", help="Verify an autolab-protocol-dag/v1 reaction JSON file.")
    p_ver.add_argument("path", type=Path, help="Path to reaction DAG JSON.")

    args = parser.parse_args(list(argv) if argv is not None else None)
    verifier = FormalReactionDAGVerifier()

    if args.cmd in (None, "demo"):
        ref_dag = build_reference_grignard_convergent_divergent_dag()
        ref_rep = verifier.verify(ref_dag)
        prose = (
            "To an ice-cooled solution of ketone 1 (5.0 mL THF) in Flask B was added dropwise "
            "a freshly prepared solution of RMgBr (prepared separately in Flask A from Mg turnings "
            "and 10.0 mL Et2O at RT for 30 min). After stirring 15 min, quench immediately (<= 60 s) "
            "with sat. NH4Cl (10 mL)."
        )
        comp = LLMReactionDAGCompiler(verifier=verifier).compile(prose)
        print(
            json.dumps(
                {
                    "schema_version": SCHEMA_VERSION,
                    "reference_grignard_dag": {
                        "dag_id": ref_dag.dag_id,
                        "verified": ref_rep.verified,
                        "cuts_checked": ref_rep.cuts_checked,
                        "confluence_verified": ref_rep.confluence_verified,
                        "critical_path_s": ref_dag.critical_path_s,
                    },
                    "experimental_prose_demo": {
                        "verified": comp.verified,
                        "cegar_iterations": comp.cegar_iterations,
                        "depth_layers": [list(layer) for layer in comp.dag.depth_layers()] if comp.dag else [],
                    },
                },
                indent=2,
            )
        )
        return 0 if (ref_rep.verified and comp.verified) else 1

    if args.cmd == "compile":
        p = Path(args.text_or_path)
        raw_text = p.read_text(encoding="utf-8") if p.is_file() else args.text_or_path
        compiler = LLMReactionDAGCompiler(
            backend=_select_reaction_backend(args.backend),
            verifier=verifier,
        )
        res = compiler.compile(raw_text, max_repairs=args.max_repairs)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.verified else 1

    if args.cmd == "verify":
        dag = ReactionProtocolDAG.from_dict(json.loads(args.path.read_text(encoding="utf-8")))
        rep = verifier.verify(dag)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.verified else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
