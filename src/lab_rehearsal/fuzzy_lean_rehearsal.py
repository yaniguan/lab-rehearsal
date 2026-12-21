"""Verifiable Fuzzy-Modal Rehearsal IR (`FuzzyRehearsalIR`), `Π/N` Tail Detector & `.lean` Transpiler.

Models trapezoidal fuzzy volumes, irreducible hardware pipette tolerances (`±pip_tol_nl`),
unsealed thermal `alpha`-cut evaporation (`evap_interval`), biological cargo shear fragility
(`~gently` vs `~vigorously`), and exothermic quench lag deadlines (`~immediately`), while
transpiling `demo/protocols/*.json` (including `good_serial_dilution.json`) and fuzzy rehearsal
specifications into standalone Lean 4.36.0 `rehearsal_protocol` DSL modules.

Maintains 100% bit-exact differential parity with `LabRehearsalLean.rehearseFuzzyProtocol`
and `LabRehearsalLean.autoSealOrNarrow` (`lean/LabRehearsalLean.lean`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

from .core import DEFAULT_DECK_SPEC, DeckSpec

VERDICT_NECESSARILY_SAFE = "NECESSARILY_SAFE"
VERDICT_CORE_SAFE_NEEDS_NARROWING = "CORE_SAFE_NEEDS_NARROWING"
VERDICT_SEAL_REPAIRABLE = "SEAL_REPAIRABLE"
VERDICT_NECESSARILY_UNSAFE = "NECESSARILY_UNSAFE"

FRAGILITY_ROBUST_BUFFER = "robustBuffer"
FRAGILITY_PROTEIN_COMPLEX = "proteinComplex"
FRAGILITY_FRAGILE_GENOMIC_OR_CELL = "fragileGenomicOrCell"

FRAGILITY_MAX_SHEAR: dict[str, int] = {
    FRAGILITY_ROBUST_BUFFER: 3000,
    FRAGILITY_PROTEIN_COMPLEX: 600,
    FRAGILITY_FRAGILE_GENOMIC_OR_CELL: 350,
}


def _ensure_elan_on_path() -> tuple[str | None, str | None]:
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        cur = os.environ.get("PATH", "")
        if str(elan_bin) not in cur.split(os.pathsep):
            os.environ["PATH"] = f"{elan_bin}{os.pathsep}{cur}"
    return shutil.which("lean"), shutil.which("lake")


def _find_lean_checker_bin() -> Path | None:
    lean_dir = Path(__file__).resolve().parents[2] / "lean"
    for rel in (
        Path(".lake/build/bin/lab-rehearsal-check.exe"),
        Path(".lake/build/bin/lab-rehearsal-check"),
    ):
        cand = lean_dir / rel
        if cand.is_file():
            return cand
    return None


def _lean_int_lit(v: int) -> str:
    return f"({v} : Int)" if v < 0 else str(v)


def _escape_lean_str(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


# ---------------------------------------------------------------------------
# 1. Exact Fixed-Point Intervals & Trapezoidal Fuzzy Quantities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FuzzyInterval:
    """Closed integer interval `[lo, hi]` in exact scaled units (`nL`, `s`, `0.1 C`, `s^-1`)."""

    lo: int
    hi: int

    def mem(self, x: int) -> bool:
        return self.lo <= x <= self.hi

    def add(self, other: FuzzyInterval) -> FuzzyInterval:
        return FuzzyInterval(self.lo + other.lo, self.hi + other.hi)

    def sub(self, other: FuzzyInterval) -> FuzzyInterval:
        return FuzzyInterval(self.lo - other.hi, self.hi - other.lo)

    def intersect(self, other: FuzzyInterval) -> FuzzyInterval | None:
        lo = max(self.lo, other.lo)
        hi = min(self.hi, other.hi)
        return FuzzyInterval(lo, hi) if lo <= hi else None


@dataclass(frozen=True)
class FuzzyVal:
    """Trapezoidal fuzzy quantity `<supp_lo, core_lo, core_hi, supp_hi>` over exact integers."""

    supp_lo: int
    core_lo: int
    core_hi: int
    supp_hi: int
    label: str = "crisp"

    def wf(self) -> bool:
        return self.supp_lo <= self.core_lo <= self.core_hi <= self.supp_hi

    @classmethod
    def crisp(cls, v: int, label: str = "crisp") -> FuzzyVal:
        iv = int(v)
        return cls(iv, iv, iv, iv, label=label)

    @classmethod
    def with_tol(cls, v: int, tol: int, label: str = "tol") -> FuzzyVal:
        iv = int(v)
        t = max(0, int(tol))
        return cls(iv - t, iv, iv, iv + t, label=label)

    def core_interval(self) -> FuzzyInterval:
        return FuzzyInterval(self.core_lo, self.core_hi)

    def support_interval(self) -> FuzzyInterval:
        return FuzzyInterval(self.supp_lo, self.supp_hi)

    def defuzz_core(self) -> int:
        return (self.core_lo + self.core_hi) // 2

    def alpha_cut(self, alpha_permille: int) -> FuzzyInterval:
        if alpha_permille < 0:
            raise ValueError("alpha_permille must be non-negative")
        a = min(int(alpha_permille), 1000)
        lo = self.supp_lo + ((self.core_lo - self.supp_lo) * a) // 1000
        hi = self.supp_hi - ((self.supp_hi - self.core_hi) * a) // 1000
        return FuzzyInterval(lo, hi)

    def meet(self, other: FuzzyVal) -> FuzzyVal | None:
        supp = self.support_interval().intersect(other.support_interval())
        if supp is None:
            return None
        core = self.core_interval().intersect(other.core_interval())
        lbl = f"{self.label}⊓{other.label}"
        if core is not None:
            return FuzzyVal(
                supp_lo=supp.lo,
                core_lo=max(supp.lo, core.lo),
                core_hi=min(supp.hi, core.hi),
                supp_hi=supp.hi,
                label=lbl,
            )
        return FuzzyVal(supp.lo, supp.lo, supp.hi, supp.hi, label=lbl)

    def clamp_to_core(self) -> FuzzyVal:
        return FuzzyVal(
            supp_lo=self.core_lo,
            core_lo=self.core_lo,
            core_hi=self.core_hi,
            supp_hi=self.core_hi,
            label=f"{self.label}[core]",
        )

    def to_dsl_qty(self) -> str:
        """Render inside a `rehearsal_step` slot (`rehearsal_qty` syntax category)."""
        if self.supp_lo == self.core_lo == self.core_hi == self.supp_hi:
            return f"crisp({_lean_int_lit(self.core_lo)})"
        for tok, lex_val in _DSL_LEXICON_TOKENS.items():
            if (
                self.supp_lo == lex_val.supp_lo
                and self.core_lo == lex_val.core_lo
                and self.core_hi == lex_val.core_hi
                and self.supp_hi == lex_val.supp_hi
            ):
                return f"~{tok}"
        return (
            f"trap({_lean_int_lit(self.supp_lo)}, {_lean_int_lit(self.core_lo)}, "
            f"{_lean_int_lit(self.core_hi)}, {_lean_int_lit(self.supp_hi)}; "
            f'"{_escape_lean_str(self.label)}")'
        )

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "suppLo": self.supp_lo,
            "coreLo": self.core_lo,
            "coreHi": self.core_hi,
            "suppHi": self.supp_hi,
            "label": self.label,
        }


# Grounded wet-lab fuzzy lexicon (`nL`, `s`, `0.1 C`, `s^-1`)
FUZZY_ROOM_TEMP = FuzzyVal(180, 210, 240, 270, label="~RT")
FUZZY_COLD_ROOM = FuzzyVal(20, 35, 50, 80, label="~cold_room")
FUZZY_ON_ICE = FuzzyVal(0, 0, 20, 40, label="~on_ice")
FUZZY_BODY_37C = FuzzyVal(365, 368, 372, 375, label="~37C")
FUZZY_OVERNIGHT = FuzzyVal(28800, 43200, 50400, 64800, label="~overnight(8-18h)")
FUZZY_BRIEFLY_WASH = FuzzyVal(10, 20, 45, 90, label="~briefly_wash")
FUZZY_BRIEFLY_DRY = FuzzyVal(180, 600, 900, 1200, label="~briefly_dry")
FUZZY_IMMEDIATELY_LAG = FuzzyVal(0, 0, 5, 15, label="~immediately")
FUZZY_GENTLY_MIX = FuzzyVal(40, 80, 160, 240, label="~gently")
FUZZY_WELL_MIX = FuzzyVal(180, 300, 500, 750, label="~mix_well")
FUZZY_VIGOROUSLY_VORTEX = FuzzyVal(800, 1200, 1800, 2500, label="~vigorously")
# Extended entries aligned with auto-lab catalog/fuzzy_lexicon_v1.json
FUZZY_QUICKLY_LAG = FuzzyVal(0, 5, 15, 30, label="~quickly")
FUZZY_BRIEFLY_SPIN = FuzzyVal(2, 5, 10, 15, label="~brieflySpin")
FUZZY_BRIEFLY_VORTEX = FuzzyVal(2, 5, 10, 20, label="~brieflyVortex")
FUZZY_DRY_ICE = FuzzyVal(-800, -790, -780, -760, label="~dryIce")
FUZZY_FREEZER_20 = FuzzyVal(-250, -220, -180, -150, label="~freezer20")
FUZZY_ULTRA_LOW_80 = FuzzyVal(-860, -820, -780, -700, label="~ultraLow80")
FUZZY_WARM = FuzzyVal(300, 350, 420, 500, label="~warm")
FRAGILITY_VISCOUS_GLYCEROL = "viscousGlycerol"
FRAGILITY_VISCOUS_GLYCEROL_MAX_SHEAR = 900

_DSL_LEXICON_TOKENS: dict[str, FuzzyVal] = {
    "roomTemp": FUZZY_ROOM_TEMP,
    "coldRoom": FUZZY_COLD_ROOM,
    "onIce": FUZZY_ON_ICE,
    "body37C": FUZZY_BODY_37C,
    "overnight": FUZZY_OVERNIGHT,
    "brieflyWash": FUZZY_BRIEFLY_WASH,
    "brieflyDry": FUZZY_BRIEFLY_DRY,
    "immediately": FUZZY_IMMEDIATELY_LAG,
    "gently": FUZZY_GENTLY_MIX,
    "mixWell": FUZZY_WELL_MIX,
    "vigorously": FUZZY_VIGOROUSLY_VORTEX,
}

FUZZY_LEXICON: dict[str, FuzzyVal] = {
    "rt": FUZZY_ROOM_TEMP,
    "~rt": FUZZY_ROOM_TEMP,
    "room temperature": FUZZY_ROOM_TEMP,
    "cold room": FUZZY_COLD_ROOM,
    "~cold_room": FUZZY_COLD_ROOM,
    "on ice": FUZZY_ON_ICE,
    "~on_ice": FUZZY_ON_ICE,
    "37c": FUZZY_BODY_37C,
    "~37c": FUZZY_BODY_37C,
    "~body37c": FUZZY_BODY_37C,
    "overnight": FUZZY_OVERNIGHT,
    "~overnight": FUZZY_OVERNIGHT,
    "o/n": FUZZY_OVERNIGHT,
    "briefly": FUZZY_BRIEFLY_WASH,
    "~briefly": FUZZY_BRIEFLY_WASH,
    "dry briefly": FUZZY_BRIEFLY_DRY,
    "immediately": FUZZY_IMMEDIATELY_LAG,
    "~immediately": FUZZY_IMMEDIATELY_LAG,
    "gently": FUZZY_GENTLY_MIX,
    "~gently": FUZZY_GENTLY_MIX,
    "mix well": FUZZY_WELL_MIX,
    "~mix_well": FUZZY_WELL_MIX,
    "vigorously": FUZZY_VIGOROUSLY_VORTEX,
    "~vigorously": FUZZY_VIGOROUSLY_VORTEX,
}

_APPROX_NUM_RE = re.compile(
    r"^(~|approx\.?\s*|about\s*)?(-?\d+(?:\.\d+)?)\s*([A-Za-z\u03bc\u00b5\u00b0]*)$"
)


def parse_fuzzy_duration_s(raw: int | float | str | FuzzyVal) -> FuzzyVal:
    if isinstance(raw, FuzzyVal):
        return raw
    if isinstance(raw, (int, float)):
        return FuzzyVal.crisp(round(float(raw)))
    norm = " ".join(raw.strip().lower().split())
    if norm in FUZZY_LEXICON:
        return FUZZY_LEXICON[norm]
    m = _APPROX_NUM_RE.match(raw.strip())
    if m is not None:
        approx = m.group(1) is not None
        val = float(m.group(2))
        unit = (m.group(3) or "s").lower()
        scale = {"s": 1.0, "sec": 1.0, "m": 60.0, "min": 60.0, "h": 3600.0, "hr": 3600.0}.get(unit)
        if scale is None:
            raise ValueError(f"unsupported duration unit in {raw!r}")
        center = round(val * scale)
        if approx:
            c_pad = max(1, round(center * 0.05))
            s_pad = max(2, round(center * 0.20))
            return FuzzyVal(max(0, center - s_pad), max(0, center - c_pad), center + c_pad, center + s_pad, raw.strip())
        return FuzzyVal.crisp(center, label=raw.strip())
    raise ValueError(f"unrecognized fuzzy duration: {raw!r}")


def parse_fuzzy_temp_deci_c(raw: int | float | str | FuzzyVal) -> FuzzyVal:
    if isinstance(raw, FuzzyVal):
        return raw
    if isinstance(raw, (int, float)):
        return FuzzyVal.crisp(round(float(raw) * 10.0))
    norm = " ".join(raw.strip().lower().split())
    if norm in FUZZY_LEXICON:
        return FUZZY_LEXICON[norm]
    cleaned = norm.replace("\u00b0c", "c")
    if cleaned in FUZZY_LEXICON:
        return FUZZY_LEXICON[cleaned]
    m = _APPROX_NUM_RE.match(raw.strip())
    if m is not None:
        approx = m.group(1) is not None
        deci = round(float(m.group(2)) * 10.0)
        if approx:
            return FuzzyVal(deci - 10, deci - 3, deci + 3, deci + 10, label=raw.strip())
        return FuzzyVal.crisp(deci, label=raw.strip())
    raise ValueError(f"unrecognized fuzzy temperature: {raw!r}")


def parse_fuzzy_volume_ul_to_nl(raw: int | float | str | FuzzyVal) -> FuzzyVal:
    """Parse microliter numeric values (matching `demo/protocols/*.json`) or unit strings into `nL`."""
    if isinstance(raw, FuzzyVal):
        return raw
    if isinstance(raw, (int, float)):
        return FuzzyVal.crisp(round(float(raw) * 1000.0))
    m = _APPROX_NUM_RE.match(raw.strip())
    if m is None:
        raise ValueError(f"unrecognized fuzzy volume: {raw!r}")
    approx = m.group(1) is not None
    val = float(m.group(2))
    unit = (m.group(3) or "ul").lower()
    scale = {"nl": 1.0, "ul": 1000.0, "\u03bcl": 1000.0, "\u00b5l": 1000.0, "ml": 1_000_000.0}.get(unit)
    if scale is None:
        raise ValueError(f"unsupported volume unit in {raw!r}")
    center = round(val * scale)
    if approx:
        c_pad = max(1, round(center * 0.02))
        s_pad = max(1, round(center * 0.10))
        return FuzzyVal(max(0, center - s_pad), max(0, center - c_pad), center + c_pad, center + s_pad, raw.strip())
    return FuzzyVal.crisp(center, label=raw.strip())


def parse_fuzzy_shear(raw: int | float | str | FuzzyVal | None) -> FuzzyVal:
    if raw is None:
        return FUZZY_GENTLY_MIX
    if isinstance(raw, FuzzyVal):
        return raw
    if isinstance(raw, (int, float)):
        return FuzzyVal.crisp(round(float(raw)))
    norm = " ".join(raw.strip().lower().split())
    if norm in FUZZY_LEXICON:
        return FUZZY_LEXICON[norm]
    raise ValueError(f"unrecognized fuzzy shear modifier: {raw!r}")


# ---------------------------------------------------------------------------
# 2. `FuzzyRehearsalIR` Data Structures & `alpha`-Cut Physics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FuzzyWellSpec:
    well_id: int
    name: str
    init_vol_nl: int
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool = False
    frozen: bool = False
    sealable: bool = True
    is_waste: bool = False
    fragility: str = FRAGILITY_ROBUST_BUFFER

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "wellId": self.well_id,
            "name": self.name,
            "initVolNl": self.init_vol_nl,
            "deadVolNl": self.dead_vol_nl,
            "capVolNl": self.cap_vol_nl,
            "sealed": self.sealed,
            "frozen": self.frozen,
            "sealable": self.sealable,
            "isWaste": self.is_waste,
            "fragility": self.fragility,
        }


@dataclass(frozen=True)
class FuzzyRehearsalStep:
    kind: str
    src_id: int | None = None
    dst_id: int | None = None
    well_id: int | None = None
    vol_nl: FuzzyVal | None = None
    pip_tol_nl: int = 0
    lag_s: FuzzyVal = field(default_factory=lambda: FuzzyVal.crisp(0))
    max_quench_lag_s: int | None = None
    shear_rate: FuzzyVal | None = None
    strokes: FuzzyVal | None = None
    temp_deci_c: FuzzyVal | None = None
    dur_s: FuzzyVal | None = None
    evap_nl_per_hour: int = 1500

    def clamp_to_core(self) -> FuzzyRehearsalStep:
        return FuzzyRehearsalStep(
            kind=self.kind,
            src_id=self.src_id,
            dst_id=self.dst_id,
            well_id=self.well_id,
            vol_nl=None if self.vol_nl is None else self.vol_nl.clamp_to_core(),
            pip_tol_nl=self.pip_tol_nl,
            lag_s=self.lag_s.clamp_to_core(),
            max_quench_lag_s=self.max_quench_lag_s,
            shear_rate=None if self.shear_rate is None else self.shear_rate.clamp_to_core(),
            strokes=None if self.strokes is None else self.strokes.clamp_to_core(),
            temp_deci_c=None if self.temp_deci_c is None else self.temp_deci_c.clamp_to_core(),
            dur_s=None if self.dur_s is None else self.dur_s.clamp_to_core(),
            evap_nl_per_hour=self.evap_nl_per_hour,
        )

    def to_dsl_step(self) -> str:
        if self.kind == "pickTip":
            return "pick_tip"
        if self.kind == "dropTip":
            return "drop_tip"
        if self.kind == "aspirate":
            assert self.src_id is not None and self.vol_nl is not None
            return (
                f"aspirate_well {self.src_id} with_vol {self.vol_nl.to_dsl_qty()} "
                f"pip_tol {_lean_int_lit(self.pip_tol_nl)}"
            )
        if self.kind == "dispense":
            assert self.dst_id is not None and self.vol_nl is not None
            return (
                f"dispense_well {self.dst_id} with_vol {self.vol_nl.to_dsl_qty()} "
                f"pip_tol {_lean_int_lit(self.pip_tol_nl)}"
            )
        if self.kind == "transfer":
            assert self.src_id is not None and self.dst_id is not None and self.vol_nl is not None
            if self.max_quench_lag_s is not None:
                return (
                    f"xfer_quench_well {self.src_id} -> {self.dst_id} "
                    f"with_vol {self.vol_nl.to_dsl_qty()} pip_tol {_lean_int_lit(self.pip_tol_nl)} "
                    f"with_lag {self.lag_s.to_dsl_qty()} quench_deadline {_lean_int_lit(self.max_quench_lag_s)}"
                )
            return (
                f"xfer_well {self.src_id} -> {self.dst_id} "
                f"with_vol {self.vol_nl.to_dsl_qty()} pip_tol {_lean_int_lit(self.pip_tol_nl)}"
            )
        if self.kind == "mix":
            assert (
                self.well_id is not None
                and self.vol_nl is not None
                and self.shear_rate is not None
                and self.strokes is not None
            )
            return (
                f"mix_in_well {self.well_id} with_vol {self.vol_nl.to_dsl_qty()} "
                f"with_shear {self.shear_rate.to_dsl_qty()} with_strokes {self.strokes.to_dsl_qty()}"
            )
        if self.kind == "sealWell":
            assert self.well_id is not None
            return f"seal_plate_well {self.well_id}"
        if self.kind == "thawWell":
            assert self.well_id is not None
            return f"thaw_plate_well {self.well_id}"
        if self.kind == "incubate":
            assert self.well_id is not None and self.temp_deci_c is not None and self.dur_s is not None
            return (
                f"incubate_plate_well {self.well_id} at_temp {self.temp_deci_c.to_dsl_qty()} "
                f"for_dur {self.dur_s.to_dsl_qty()} evap_rate {_lean_int_lit(self.evap_nl_per_hour)}"
            )
        raise ValueError(f"unsupported step kind: {self.kind!r}")

    def to_json_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": self.kind}
        if self.src_id is not None:
            out["srcId"] = self.src_id
        if self.dst_id is not None:
            out["dstId"] = self.dst_id
        if self.well_id is not None:
            out["wellId"] = self.well_id
        if self.vol_nl is not None:
            out["volNl"] = self.vol_nl.to_json_dict()
        if self.kind in {"aspirate", "dispense", "transfer"}:
            out["pipTolNl"] = self.pip_tol_nl
        if self.kind == "transfer":
            out["lagS"] = self.lag_s.to_json_dict()
            out["maxQuenchLagS"] = self.max_quench_lag_s
        if self.shear_rate is not None:
            out["shearRate"] = self.shear_rate.to_json_dict()
        if self.strokes is not None:
            out["strokes"] = self.strokes.to_json_dict()
        if self.temp_deci_c is not None:
            out["tempDeciC"] = self.temp_deci_c.to_json_dict()
        if self.dur_s is not None:
            out["durS"] = self.dur_s.to_json_dict()
        if self.kind == "incubate":
            out["evapNlPerHour"] = self.evap_nl_per_hour
        return out


@dataclass(frozen=True)
class FuzzyRehearsalProg:
    name: str
    wells: tuple[FuzzyWellSpec, ...]
    steps: tuple[FuzzyRehearsalStep, ...]
    pip_min_nl: int = 1000
    pip_max_nl: int = 300_000

    def to_json_case(self, case_id: str | None = None) -> dict[str, Any]:
        return {
            "id": case_id or self.name,
            "pipMinNl": self.pip_min_nl,
            "pipMaxNl": self.pip_max_nl,
            "wells": [w.to_json_dict() for w in self.wells],
            "steps": [s.to_json_dict() for s in self.steps],
        }


@dataclass(frozen=True)
class FuzzyRehearsalVerdict:
    status: str
    approved: bool
    preserved_slack_s: int = 0
    hazard_rule: str | None = None
    repaired_prog: FuzzyRehearsalProg | None = None
    violation_detail: str | None = None


def evap_interval(sealed: bool, evap_nl_per_hour: int, dur_iv: FuzzyInterval) -> FuzzyInterval:
    """Exact mirror of `LabRehearsalLean.evapInterval`."""
    if sealed or evap_nl_per_hour <= 0:
        return FuzzyInterval(0, 0)
    lo = (evap_nl_per_hour * max(0, dur_iv.lo)) // 3600
    hi = (evap_nl_per_hour * max(0, dur_iv.hi) + 3599) // 3600
    return FuzzyInterval(lo, hi)


@dataclass
class _WellRt:
    vol_nl: FuzzyInterval
    dead_vol_nl: int
    cap_vol_nl: int
    sealed: bool
    frozen: bool
    sealable: bool
    is_waste: bool
    fragility: str


def run_fuzzy_rehearsal_at_alpha(
    alpha_permille: int, prog: FuzzyRehearsalProg
) -> tuple[bool, tuple[str, str] | None, dict[int, FuzzyInterval]]:
    """Exact mirror of `LabRehearsalLean.runFuzzyRehearsalAtAlpha`."""
    if not (0 < prog.pip_min_nl <= prog.pip_max_nl):
        return (False, ("fuzzy_invalid_pipette_bounds", "invalid [pipMinNl, pipMaxNl]"), {})

    wells_rt: dict[int, _WellRt] = {}
    for w in prog.wells:
        if not (
            0 <= w.init_vol_nl <= w.cap_vol_nl
            and 0 <= w.dead_vol_nl <= w.cap_vol_nl
            and w.fragility in FRAGILITY_MAX_SHEAR
        ):
            return (
                False,
                ("fuzzy_invalid_initial_well_bounds", f"invalid initial bounds on well {w.well_id}"),
                {},
            )
        wells_rt[w.well_id] = _WellRt(
            vol_nl=FuzzyInterval(w.init_vol_nl, w.init_vol_nl),
            dead_vol_nl=w.dead_vol_nl,
            cap_vol_nl=w.cap_vol_nl,
            sealed=w.sealed,
            frozen=w.frozen,
            sealable=w.sealable,
            is_waste=w.is_waste,
            fragility=w.fragility,
        )

    tip_mounted = False
    piston_iv = FuzzyInterval(0, 0)
    liquid_iv = FuzzyInterval(0, 0)

    for st in prog.steps:
        if st.kind == "pickTip":
            if tip_mounted:
                return (False, ("fuzzy_pick_tip_requires_empty_mount", "tip already mounted"), {})
            tip_mounted = True
            piston_iv = FuzzyInterval(0, 0)
            liquid_iv = FuzzyInterval(0, 0)

        elif st.kind == "dropTip":
            if not tip_mounted:
                return (False, ("fuzzy_drop_tip_requires_mounted_tip", "no tip mounted"), {})
            if piston_iv.hi > 0 or piston_iv.lo < 0:
                return (
                    False,
                    ("fuzzy_drop_tip_nonempty_barrel", f"non-zero piston [{piston_iv.lo}, {piston_iv.hi}]"),
                    {},
                )
            tip_mounted = False
            piston_iv = FuzzyInterval(0, 0)
            liquid_iv = FuzzyInterval(0, 0)

        elif st.kind == "aspirate":
            assert st.src_id is not None and st.vol_nl is not None
            if not st.vol_nl.wf():
                return (False, ("fuzzy_malformed_trapezoid", "malformed FuzzyVal on aspirate"), {})
            if not tip_mounted:
                return (False, ("fuzzy_tip_present", "aspirate requires a mounted tip"), {})
            src = wells_rt.get(st.src_id)
            if src is None:
                return (False, ("fuzzy_known_well_id", f"undeclared source well {st.src_id}"), {})
            if src.frozen:
                return (False, ("fuzzy_thawed_before_pipetting", "source well is frozen"), {})
            if src.sealed:
                return (False, ("fuzzy_unsealed_before_pipetting", "source well is sealed"), {})
            if src.is_waste:
                return (False, ("fuzzy_no_aspirate_from_waste", "cannot aspirate from waste"), {})

            tol = max(0, st.pip_tol_nl)
            base_iv = st.vol_nl.alpha_cut(alpha_permille)
            eff_iv = FuzzyInterval(base_iv.lo - tol, base_iv.hi + tol)
            new_piston = piston_iv.add(base_iv)
            new_liquid = liquid_iv.add(eff_iv)
            new_src_vol = src.vol_nl.sub(eff_iv)

            if eff_iv.lo < prog.pip_min_nl or eff_iv.hi > prog.pip_max_nl:
                return (False, ("fuzzy_pipette_volume_range", "aspirate outside pipette bounds"), {})
            if new_liquid.hi > prog.pip_max_nl:
                return (False, ("fuzzy_pipette_barrel_capacity", "barrel exceeds pipMax"), {})
            if new_src_vol.lo < src.dead_vol_nl:
                return (False, ("fuzzy_source_dead_volume_underflow", "source dead-volume underflow"), {})

            src.vol_nl = new_src_vol
            piston_iv = new_piston
            liquid_iv = new_liquid

        elif st.kind == "dispense":
            assert st.dst_id is not None and st.vol_nl is not None
            if not st.vol_nl.wf():
                return (False, ("fuzzy_malformed_trapezoid", "malformed FuzzyVal on dispense"), {})
            if not tip_mounted:
                return (False, ("fuzzy_tip_present", "dispense requires a mounted tip"), {})
            dst = wells_rt.get(st.dst_id)
            if dst is None:
                return (False, ("fuzzy_known_well_id", f"undeclared dest well {st.dst_id}"), {})
            if dst.frozen:
                return (False, ("fuzzy_thawed_before_pipetting", "dest well is frozen"), {})
            if dst.sealed:
                return (False, ("fuzzy_unsealed_before_pipetting", "dest well is sealed"), {})

            tol = max(0, st.pip_tol_nl)
            base_iv = st.vol_nl.alpha_cut(alpha_permille)
            eff_iv = FuzzyInterval(base_iv.lo - tol, base_iv.hi + tol)
            next_piv_lo = piston_iv.lo - base_iv.hi
            next_piv_hi = piston_iv.hi - base_iv.lo

            if eff_iv.lo < prog.pip_min_nl or eff_iv.hi > prog.pip_max_nl:
                return (False, ("fuzzy_pipette_volume_range", "dispense outside pipette bounds"), {})
            if next_piv_lo < 0:
                return (False, ("fuzzy_enough_barrel_liquid", "barrel underflow on dispense"), {})

            full_blowout = next_piv_lo == 0 and next_piv_hi == 0
            if not full_blowout and liquid_iv.lo < eff_iv.hi:
                return (
                    False,
                    ("fuzzy_multi_dispense_tolerance_underflow", "multi-dispense tolerance underflow"),
                    {},
                )
            delivered_iv = liquid_iv if full_blowout else eff_iv
            next_liv = (
                FuzzyInterval(0, 0)
                if full_blowout
                else FuzzyInterval(max(0, liquid_iv.lo - eff_iv.hi), max(0, liquid_iv.hi - eff_iv.lo))
            )
            new_dst_vol = dst.vol_nl.add(delivered_iv)
            if new_dst_vol.hi > dst.cap_vol_nl:
                return (False, ("fuzzy_well_capacity_overflow", "well capacity overflow"), {})

            dst.vol_nl = new_dst_vol
            piston_iv = FuzzyInterval(next_piv_lo, max(0, next_piv_hi))
            liquid_iv = next_liv

        elif st.kind == "transfer":
            assert st.src_id is not None and st.dst_id is not None and st.vol_nl is not None
            if not st.vol_nl.wf() or not st.lag_s.wf():
                return (False, ("fuzzy_malformed_trapezoid", "malformed FuzzyVal on transfer"), {})
            if st.src_id == st.dst_id:
                return (False, ("fuzzy_distinct_transfer_wells", "self-transfer disallowed"), {})
            if not tip_mounted:
                return (False, ("fuzzy_tip_present", "transfer requires a mounted tip"), {})
            src = wells_rt.get(st.src_id)
            dst = wells_rt.get(st.dst_id)
            if src is None or dst is None:
                return (False, ("fuzzy_known_well_id", "undeclared well in transfer"), {})
            if piston_iv.hi > 0:
                return (False, ("fuzzy_transfer_requires_empty_barrel", "non-empty barrel before transfer"), {})
            if src.frozen or dst.frozen:
                return (False, ("fuzzy_thawed_before_pipetting", "frozen well in transfer"), {})
            if src.sealed or dst.sealed:
                return (False, ("fuzzy_unsealed_before_pipetting", "sealed well in transfer"), {})
            if src.is_waste:
                return (False, ("fuzzy_no_aspirate_from_waste", "cannot transfer from waste"), {})

            tol = max(0, st.pip_tol_nl)
            base_iv = st.vol_nl.alpha_cut(alpha_permille)
            eff_iv = FuzzyInterval(base_iv.lo - tol, base_iv.hi + tol)
            new_src_vol = src.vol_nl.sub(eff_iv)
            new_dst_vol = dst.vol_nl.add(eff_iv)

            if eff_iv.lo < prog.pip_min_nl or eff_iv.hi > prog.pip_max_nl:
                return (False, ("fuzzy_pipette_volume_range", "transfer outside pipette bounds"), {})
            if new_src_vol.lo < src.dead_vol_nl:
                return (False, ("fuzzy_source_dead_volume_underflow", "source dead-volume underflow"), {})
            if new_dst_vol.hi > dst.cap_vol_nl:
                return (False, ("fuzzy_well_capacity_overflow", "well capacity overflow"), {})
            if st.max_quench_lag_s is not None and st.lag_s.alpha_cut(alpha_permille).hi > st.max_quench_lag_s:
                return (False, ("fuzzy_quench_lag_exceeded", "quench lag exceeded deadline"), {})

            src.vol_nl = new_src_vol
            dst.vol_nl = new_dst_vol

        elif st.kind == "mix":
            assert (
                st.well_id is not None
                and st.vol_nl is not None
                and st.shear_rate is not None
                and st.strokes is not None
            )
            if not (st.vol_nl.wf() and st.shear_rate.wf() and st.strokes.wf()):
                return (False, ("fuzzy_malformed_trapezoid", "malformed FuzzyVal on mix"), {})
            if not tip_mounted:
                return (False, ("fuzzy_tip_present", "mix requires a mounted tip"), {})
            ws = wells_rt.get(st.well_id)
            if ws is None:
                return (False, ("fuzzy_known_well_id", f"undeclared well {st.well_id}"), {})
            if ws.frozen:
                return (False, ("fuzzy_thawed_before_pipetting", "frozen well in mix"), {})
            if ws.sealed:
                return (False, ("fuzzy_unsealed_before_pipetting", "sealed well in mix"), {})

            vol_iv = st.vol_nl.alpha_cut(alpha_permille)
            shear_iv = st.shear_rate.alpha_cut(alpha_permille)
            stroke_iv = st.strokes.alpha_cut(alpha_permille)
            if vol_iv.lo < prog.pip_min_nl or vol_iv.hi > prog.pip_max_nl:
                return (False, ("fuzzy_pipette_volume_range", "mix volume outside pipette bounds"), {})
            if ws.vol_nl.lo < ws.dead_vol_nl + vol_iv.hi:
                return (False, ("fuzzy_mix_dead_volume_underflow", "insufficient well volume for mix"), {})
            if shear_iv.hi > FRAGILITY_MAX_SHEAR[ws.fragility]:
                return (False, ("fuzzy_cargo_shear_exceeded", "cargo shear limit exceeded"), {})
            if stroke_iv.lo < 2:
                return (False, ("fuzzy_insufficient_mix_strokes", "mix strokes < 2"), {})

        elif st.kind == "sealWell":
            assert st.well_id is not None
            ws = wells_rt.get(st.well_id)
            if ws is None:
                return (False, ("fuzzy_known_well_id", f"undeclared well {st.well_id}"), {})
            if not ws.sealable:
                return (False, ("fuzzy_well_not_sealable", "well is not sealable"), {})
            if ws.sealed:
                return (False, ("fuzzy_already_sealed", "well already sealed"), {})
            ws.sealed = True

        elif st.kind == "thawWell":
            assert st.well_id is not None
            ws = wells_rt.get(st.well_id)
            if ws is None:
                return (False, ("fuzzy_known_well_id", f"undeclared well {st.well_id}"), {})
            if not ws.frozen:
                return (False, ("fuzzy_thaw_requires_frozen", "well already thawed"), {})
            ws.frozen = False

        elif st.kind == "incubate":
            assert st.well_id is not None and st.temp_deci_c is not None and st.dur_s is not None
            if not (st.temp_deci_c.wf() and st.dur_s.wf()):
                return (False, ("fuzzy_malformed_trapezoid", "malformed FuzzyVal on incubate"), {})
            ws = wells_rt.get(st.well_id)
            if ws is None:
                return (False, ("fuzzy_known_well_id", f"undeclared well {st.well_id}"), {})
            temp_iv = st.temp_deci_c.alpha_cut(alpha_permille)
            dur_iv = st.dur_s.alpha_cut(alpha_permille)
            if dur_iv.lo < 0:
                return (False, ("fuzzy_negative_duration", "negative incubation duration"), {})
            if temp_iv.hi >= 800 and not ws.sealed:
                return (False, ("fuzzy_high_temp_requires_seal", "high-temp incubation requires seal"), {})
            ev_iv = evap_interval(ws.sealed, st.evap_nl_per_hour, dur_iv)
            new_vol = ws.vol_nl.sub(ev_iv)
            if new_vol.lo < ws.dead_vol_nl:
                return (
                    False,
                    ("fuzzy_evaporation_dead_volume_underflow", "unsealed evaporation underflows deadVol"),
                    {},
                )
            ws.vol_nl = new_vol

        else:
            return (False, ("fuzzy_unknown_step", f"unknown step kind {st.kind}"), {})

    if tip_mounted:
        return (False, ("fuzzy_tip_left_mounted_at_end", "tip left mounted at end"), {})

    return (True, None, {wid: wrt.vol_nl for wid, wrt in wells_rt.items()})


# ---------------------------------------------------------------------------
# 3. Auto-Narrowing, Seal Insertion, 4-Valued Classifier & `auto_seal_or_narrow`
# ---------------------------------------------------------------------------


def narrow_fuzzy_rehearsal_to_core(prog: FuzzyRehearsalProg) -> FuzzyRehearsalProg:
    return FuzzyRehearsalProg(
        name=f"{prog.name} [Core-Narrowed]",
        wells=prog.wells,
        steps=tuple(s.clamp_to_core() for s in prog.steps),
        pip_min_nl=prog.pip_min_nl,
        pip_max_nl=prog.pip_max_nl,
    )


def _step_touches_pipette_well(wid: int, st: FuzzyRehearsalStep) -> bool:
    if st.kind == "aspirate":
        return st.src_id == wid
    if st.kind == "dispense":
        return st.dst_id == wid
    if st.kind == "transfer":
        return st.src_id == wid or st.dst_id == wid
    if st.kind == "mix":
        return st.well_id == wid
    return False


def insert_pre_incubate_seals(prog: FuzzyRehearsalProg) -> FuzzyRehearsalProg:
    sealable = {w.well_id for w in prog.wells if w.sealable}
    already_sealed = {w.well_id for w in prog.wells if w.sealed}
    new_steps: list[FuzzyRehearsalStep] = []
    steps_list = list(prog.steps)
    for idx, st in enumerate(steps_list):
        if st.kind == "sealWell" and st.well_id is not None:
            already_sealed.add(st.well_id)
            new_steps.append(st)
        elif st.kind == "incubate" and st.well_id is not None:
            wid = st.well_id
            rest = steps_list[idx + 1 :]
            can_seal = (
                wid in sealable
                and wid not in already_sealed
                and not any(_step_touches_pipette_well(wid, later) for later in rest)
            )
            if can_seal:
                new_steps.append(FuzzyRehearsalStep(kind="sealWell", well_id=wid))
                already_sealed.add(wid)
            new_steps.append(st)
        else:
            new_steps.append(st)

    return FuzzyRehearsalProg(
        name=f"{prog.name} [Auto-Sealed]",
        wells=prog.wells,
        steps=tuple(new_steps),
        pip_min_nl=prog.pip_min_nl,
        pip_max_nl=prog.pip_max_nl,
    )


def fuzzy_rehearsal_slack_s(steps: Sequence[FuzzyRehearsalStep]) -> int:
    slack = 0
    for st in steps:
        if st.kind == "incubate" and st.dur_s is not None:
            sp = st.dur_s.supp_hi - st.dur_s.supp_lo
            if sp > 0:
                slack += sp
    return slack


def rehearse_fuzzy_protocol(prog: FuzzyRehearsalProg) -> FuzzyRehearsalVerdict:
    """Exact 4-valued mirror of `LabRehearsalLean.rehearseFuzzyProtocol`."""
    ok0, viol0, _ = run_fuzzy_rehearsal_at_alpha(0, prog)
    if ok0:
        return FuzzyRehearsalVerdict(
            status=VERDICT_NECESSARILY_SAFE,
            approved=True,
            preserved_slack_s=fuzzy_rehearsal_slack_s(prog.steps),
        )
    assert viol0 is not None

    narrowed = narrow_fuzzy_rehearsal_to_core(prog)
    ok_nar, viol_nar, _ = run_fuzzy_rehearsal_at_alpha(0, narrowed)
    if ok_nar:
        return FuzzyRehearsalVerdict(
            status=VERDICT_CORE_SAFE_NEEDS_NARROWING,
            approved=True,
            hazard_rule=viol0[0],
            repaired_prog=narrowed,
        )
    assert viol_nar is not None

    sealed_prog = insert_pre_incubate_seals(prog)
    ok_seal, _, _ = run_fuzzy_rehearsal_at_alpha(0, sealed_prog)
    if ok_seal:
        return FuzzyRehearsalVerdict(
            status=VERDICT_SEAL_REPAIRABLE,
            approved=True,
            hazard_rule=viol0[0],
            repaired_prog=sealed_prog,
        )

    return FuzzyRehearsalVerdict(
        status=VERDICT_NECESSARILY_UNSAFE,
        approved=False,
        hazard_rule=viol_nar[0],
        violation_detail=viol_nar[1],
    )


def auto_seal_or_narrow(prog: FuzzyRehearsalProg) -> FuzzyRehearsalProg | None:
    """Exact mirror of `LabRehearsalLean.autoSealOrNarrow`."""
    ok0, _, _ = run_fuzzy_rehearsal_at_alpha(0, prog)
    if ok0:
        return prog
    sealed_prog = insert_pre_incubate_seals(prog)
    ok_seal, _, _ = run_fuzzy_rehearsal_at_alpha(0, sealed_prog)
    if ok_seal:
        return sealed_prog
    narrowed = narrow_fuzzy_rehearsal_to_core(prog)
    ok_nar, _, _ = run_fuzzy_rehearsal_at_alpha(0, narrowed)
    if ok_nar:
        return narrowed
    return None


# ---------------------------------------------------------------------------
# 4. `demo/protocols/*.json` & Fuzzy Spec -> `.lean` `rehearsal_protocol` Transpiler
# ---------------------------------------------------------------------------


def transpile_rehearsal_steps_to_fuzzy_ir(
    raw_steps: Sequence[Mapping[str, Any]],
    *,
    name: str = "TranspiledRehearsalProtocol",
    spec: DeckSpec = DEFAULT_DECK_SPEC,
    default_pip_tol_nl: int = 0,
    well_fragility: Mapping[str, str] | None = None,
    unsealable_locs: Sequence[str] = (),
) -> FuzzyRehearsalProg:
    """Transpile `lab-rehearsal` JSON step dicts (e.g. `good_serial_dilution.json`) into `FuzzyRehearsalProg`."""
    frag_map = dict(well_fragility or {})
    unsealable_set = set(unsealable_locs)

    # Discover all referenced locations in deterministic order
    ordered_locs: list[str] = []
    seen_locs: set[str] = set()
    for loc_k in sorted(spec.start.keys()):
        ordered_locs.append(loc_k)
        seen_locs.add(loc_k)
    for st in raw_steps:
        for key in ("loc", "src", "dst"):
            loc_v = st.get(key)
            if isinstance(loc_v, str) and loc_v not in seen_locs:
                ordered_locs.append(loc_v)
                seen_locs.add(loc_v)

    loc_to_id = {loc: idx for idx, loc in enumerate(ordered_locs)}
    wells: list[FuzzyWellSpec] = []
    for loc, wid in loc_to_id.items():
        start_vol_ul = float(spec.start[loc][0]) if loc in spec.start else 0.0
        is_waste = loc in spec.waste_locs
        is_res = loc.startswith("res:") or loc.startswith("trash:")
        cap_ul = spec.trash_max if loc.startswith("trash:") else (spec.res_max if is_res else spec.well_max)
        dead_ul = 0.0 if is_waste else (spec.res_dead_vol if is_res else spec.plate_dead_vol)
        wells.append(
            FuzzyWellSpec(
                well_id=wid,
                name=loc,
                init_vol_nl=round(start_vol_ul * 1000.0),
                dead_vol_nl=round(dead_ul * 1000.0),
                cap_vol_nl=round(cap_ul * 1000.0),
                sealed=loc in spec.sealed_locs,
                frozen=loc in spec.frozen_locs,
                sealable=loc not in unsealable_set,
                is_waste=is_waste,
                fragility=frag_map.get(loc, FRAGILITY_ROBUST_BUFFER),
            )
        )

    ir_steps: list[FuzzyRehearsalStep] = []
    for st in raw_steps:
        op = str(st["op"]).strip()
        tol_nl = int(st.get("pip_tol_nl", default_pip_tol_nl))
        if op == "pick_up_tip":
            ir_steps.append(FuzzyRehearsalStep(kind="pickTip"))
        elif op == "drop_tip":
            ir_steps.append(FuzzyRehearsalStep(kind="dropTip"))
        elif op == "aspirate":
            ir_steps.append(
                FuzzyRehearsalStep(
                    kind="aspirate",
                    src_id=loc_to_id[str(st["loc"])],
                    vol_nl=parse_fuzzy_volume_ul_to_nl(st["vol"]),
                    pip_tol_nl=tol_nl,
                )
            )
        elif op == "dispense":
            ir_steps.append(
                FuzzyRehearsalStep(
                    kind="dispense",
                    dst_id=loc_to_id[str(st["loc"])],
                    vol_nl=parse_fuzzy_volume_ul_to_nl(st["vol"]),
                    pip_tol_nl=tol_nl,
                )
            )
        elif op == "transfer":
            lag_fv = parse_fuzzy_duration_s(st.get("lag_s", 0))
            max_q = st.get("max_quench_lag_s")
            ir_steps.append(
                FuzzyRehearsalStep(
                    kind="transfer",
                    src_id=loc_to_id[str(st["src"])],
                    dst_id=loc_to_id[str(st["dst"])],
                    vol_nl=parse_fuzzy_volume_ul_to_nl(st["vol"]),
                    pip_tol_nl=tol_nl,
                    lag_s=lag_fv,
                    max_quench_lag_s=None if max_q is None else int(max_q),
                )
            )
        elif op == "mix":
            reps_raw = st.get("reps", 3)
            strokes_fv = (
                reps_raw
                if isinstance(reps_raw, FuzzyVal)
                else FuzzyVal.crisp(int(reps_raw), label="reps")
            )
            ir_steps.append(
                FuzzyRehearsalStep(
                    kind="mix",
                    well_id=loc_to_id[str(st["loc"])],
                    vol_nl=parse_fuzzy_volume_ul_to_nl(st["vol"]),
                    shear_rate=parse_fuzzy_shear(st.get("shear")),
                    strokes=strokes_fv,
                )
            )
        elif op == "seal":
            ir_steps.append(FuzzyRehearsalStep(kind="sealWell", well_id=loc_to_id[str(st["loc"])]))
        elif op == "thaw":
            ir_steps.append(FuzzyRehearsalStep(kind="thawWell", well_id=loc_to_id[str(st["loc"])]))
        elif op == "incubate":
            ir_steps.append(
                FuzzyRehearsalStep(
                    kind="incubate",
                    well_id=loc_to_id[str(st["loc"])],
                    temp_deci_c=parse_fuzzy_temp_deci_c(st["temp_c"]),
                    dur_s=parse_fuzzy_duration_s(st["duration_s"]),
                    evap_nl_per_hour=int(st.get("evap_nl_per_hour", 1500)),
                )
            )
        else:
            raise ValueError(f"unsupported protocol op for FuzzyRehearsalIR transpilation: {op!r}")

    return FuzzyRehearsalProg(
        name=name,
        wells=tuple(wells),
        steps=tuple(ir_steps),
        pip_min_nl=round(spec.pip_min * 1000.0),
        pip_max_nl=round(spec.pip_max * 1000.0),
    )


def load_and_transpile_protocol_json(
    json_path: str | Path,
    *,
    spec: DeckSpec = DEFAULT_DECK_SPEC,
    default_pip_tol_nl: int = 0,
) -> FuzzyRehearsalProg:
    """Load a `demo/protocols/*.json` file and transpile it into `FuzzyRehearsalProg`."""
    p = Path(json_path)
    steps = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(steps, list):
        raise ValueError(f"expected JSON step list in {p}")
    return transpile_rehearsal_steps_to_fuzzy_ir(
        steps,
        name=p.stem,
        spec=spec,
        default_pip_tol_nl=default_pip_tol_nl,
    )


def emit_rehearsal_lean_module(
    prog: FuzzyRehearsalProg,
    *,
    def_name: str = "transpiledRehearsalProg",
    include_verdict_guard: bool = True,
) -> str:
    """Emit a standalone Lean 4.36.0 `.lean` module using the `rehearsal_protocol` embedded DSL."""
    def _b(v: bool) -> str:
        return "true" if v else "false"

    wells_lines = [
        f'      {{ wellId := {w.well_id}, name := "{_escape_lean_str(w.name)}", '
        f"initVolNl := {_lean_int_lit(w.init_vol_nl)}, deadVolNl := {_lean_int_lit(w.dead_vol_nl)}, "
        f"capVolNl := {_lean_int_lit(w.cap_vol_nl)}, sealed := {_b(w.sealed)}, "
        f"frozen := {_b(w.frozen)}, sealable := {_b(w.sealable)}, "
        f"isWaste := {_b(w.is_waste)}, fragility := .{w.fragility} }}"
        for w in prog.wells
    ]
    steps_lines = [f"      {st.to_dsl_step()}" for st in prog.steps]

    lines = [
        "import LabRehearsalLean",
        "open LabRehearsalLean",
        "",
        f"def {def_name} : FuzzyRehearsalProg :=",
        f'  rehearsal_protocol "{_escape_lean_str(prog.name)}"',
        f"    pip_bounds ({_lean_int_lit(prog.pip_min_nl)}, {_lean_int_lit(prog.pip_max_nl)})",
        "    with_wells [",
        ",\n".join(wells_lines),
        "    ]",
        "    do_steps [",
        ",\n".join(steps_lines),
        "    ]",
    ]

    if include_verdict_guard:
        verdict = rehearse_fuzzy_protocol(prog)
        lines.append("")
        if verdict.status == VERDICT_NECESSARILY_SAFE:
            lines.append(
                f"#guard match rehearseFuzzyProtocol {def_name} with\n"
                f"  | .necessarilySafe slack => slack == {_lean_int_lit(verdict.preserved_slack_s)}\n"
                f"  | _ => false"
            )
        elif verdict.status == VERDICT_CORE_SAFE_NEEDS_NARROWING:
            lines.append(
                f"#guard match rehearseFuzzyProtocol {def_name} with\n"
                f'  | .coreSafeNeedsNarrowing rule np => rule == "{verdict.hazard_rule}" && (runFuzzyRehearsalAtAlpha 0 np).isOk\n'
                f"  | _ => false"
            )
        elif verdict.status == VERDICT_SEAL_REPAIRABLE:
            lines.append(
                f"#guard match rehearseFuzzyProtocol {def_name} with\n"
                f'  | .sealRepairable rule sp => rule == "{verdict.hazard_rule}" && (runFuzzyRehearsalAtAlpha 0 sp).isOk\n'
                f"  | _ => false"
            )
        else:
            lines.append(
                f"#guard match rehearseFuzzyProtocol {def_name} with\n"
                f'  | .necessarilyUnsafe v => v.rule == "{verdict.hazard_rule}"\n'
                f"  | _ => false"
            )

    return "\n".join(lines) + "\n"


def verify_emitted_rehearsal_lean(
    prog: FuzzyRehearsalProg,
    *,
    def_name: str = "transpiledRehearsalProg",
    timeout_s: float = 60.0,
) -> tuple[bool, str]:
    """Type-check and evaluate an emitted `.lean` `rehearsal_protocol` module via `lake env lean`."""
    lean_bin, lake_bin = _ensure_elan_on_path()
    if lean_bin is None or lake_bin is None:
        raise RuntimeError("Lean 4 toolchain (`lean`/`lake`) not found on PATH")

    lean_dir = Path(__file__).resolve().parents[2] / "lean"
    src = emit_rehearsal_lean_module(prog, def_name=def_name, include_verdict_guard=True)
    with tempfile.TemporaryDirectory(prefix="fuzzy_rehearsal_dsl_") as tmp_dir:
        lean_file = Path(tmp_dir) / "TranspiledRehearsal.lean"
        lean_file.write_text(src, encoding="utf-8", newline="\n")
        proc = subprocess.run(
            [lake_bin, "env", lean_bin, str(lean_file)],
            cwd=str(lean_dir),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        diag = (proc.stdout + "\n" + proc.stderr).strip()
        return (proc.returncode == 0 and "warning:" not in diag.lower(), diag)


def crosscheck_fuzzy_rehearsal_lean_batch(
    progs: Sequence[FuzzyRehearsalProg],
    *,
    timeout_s: float = 30.0,
) -> list[dict[str, Any]]:
    """Run compiled `lab-rehearsal-check --fuzzy <cases.json>` over a batch of `FuzzyRehearsalProg`s."""
    if not progs:
        return []
    _ensure_elan_on_path()
    checker_bin = _find_lean_checker_bin()
    if checker_bin is None:
        raise RuntimeError("compiled `lab-rehearsal-check` binary not found; run `cd lean && lake build`")

    payload = {
        "cases": [p.to_json_case(case_id=f"case_{idx}") for idx, p in enumerate(progs)]
    }
    with tempfile.TemporaryDirectory(prefix="fuzzy_rehearsal_batch_") as tmp_dir:
        in_file = Path(tmp_dir) / "fuzzy_cases.json"
        in_file.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [str(checker_bin), "--fuzzy", str(in_file)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"lab-rehearsal-check --fuzzy failed (rc={proc.returncode}): {proc.stdout}\n{proc.stderr}"
            )
        parsed = json.loads(proc.stdout)
        return list(parsed["results"])
