"""Vectorized NumPy SIMD & PyTorch (CPU/CUDA) Batched Monte Carlo Wet-Lab Physics Engine.

Simulates M parallel stochastic wet-lab trajectories (e.g. M = 1,024 worlds) across
[M, N_wells] deck states in < 5 ms before real robot execution, modeling:
  1. Pipette systematic channel bias (+-1.5%) + volume-dependent random CV (+-2.0% at < 5 uL),
  2. Volatile solvent open-well evaporation (water, ethanol, acetonitrile, acetone, DMSO,
     methanol) via Antoine saturation vapor pressure + Raoult's Law over open-plate dwell time,
  3. V-bottom vs U-bottom vs flat-bottom plate & trough dead-volume aspiration starvation,
  4. Wetted-tip meniscus film carryover across multi-well transfers and serial dilutions,
  5. Peltier ramp-rate lag, liquid Newton thermal inertia, and PID thermal overshoot
     denaturation risk.

Computes tail failure probabilities P(aspirate_starvation), P(well_overflow),
P(concentration_drift > tol), and P(thermal_denaturation), continuous CVaR (Expected
Shortfall), and exact Clopper-Pearson + Wilson score upper confidence bounds to gate
physical liquid-handler execution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Any, Literal, Mapping, Sequence

from .core import (
    DEFAULT_DECK_SPEC,
    DEFAULT_EVAP_COEFFS,
    LIQUID_OPS,
    THERMAL_STATE_OPS,
    VOLATILE_CARRIERS,
    VOL_EPS,
    DeckSpec,
    Violation,
    _PLATE_PREFIX_RE,
    _PLATE_ROW_A_RE,
    _conc_map,
    _is_finite_number,
    _resolve_step_pipette,
    new_deck,
    rehearse,
    verify,
)

try:
    import numpy as _np
except ImportError:  # pragma: no cover - optional if running stdlib-only core
    _np = None  # type: ignore[assignment]

try:
    import torch as _torch
except ImportError:  # pragma: no cover - optional in CPU-minimal CI environments
    _torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Physical Solvent Antoine Vapor-Pressure & Labware Dead-Volume Profiles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AntoineSolventProfile:
    """NIST/CRC Antoine vapor-pressure constants log10(P_mmHg) = A - B / (C + T_C)."""

    name: str
    antoine_a: float
    antoine_b: float
    antoine_c: float
    mol_weight_g_mol: float
    density_g_ml: float
    viscosity_cp: float = 1.0
    activity_factor: float = 1.0
    ambient_rh_coupled: bool = False

    @property
    def molar_volume_ml_mol(self) -> float:
        return self.mol_weight_g_mol / max(self.density_g_ml, 1e-6)


ANTOINE_SOLVENT_PROFILES: dict[str, AntoineSolventProfile] = {
    "water": AntoineSolventProfile(
        name="water",
        antoine_a=8.07131,
        antoine_b=1730.63,
        antoine_c=233.426,
        mol_weight_g_mol=18.015,
        density_g_ml=0.998,
        viscosity_cp=1.00,
        activity_factor=1.00,
        ambient_rh_coupled=True,
    ),
    "buffer": AntoineSolventProfile(
        name="buffer",
        antoine_a=8.07131,
        antoine_b=1730.63,
        antoine_c=233.426,
        mol_weight_g_mol=18.015,
        density_g_ml=1.005,
        viscosity_cp=1.02,
        activity_factor=0.985,
        ambient_rh_coupled=True,
    ),
    "pbs": AntoineSolventProfile(
        name="pbs",
        antoine_a=8.07131,
        antoine_b=1730.63,
        antoine_c=233.426,
        mol_weight_g_mol=18.015,
        density_g_ml=1.006,
        viscosity_cp=1.02,
        activity_factor=0.985,
        ambient_rh_coupled=True,
    ),
    "diluent": AntoineSolventProfile(
        name="diluent",
        antoine_a=8.07131,
        antoine_b=1730.63,
        antoine_c=233.426,
        mol_weight_g_mol=18.015,
        density_g_ml=1.000,
        viscosity_cp=1.00,
        activity_factor=0.99,
        ambient_rh_coupled=True,
    ),
    "ethanol": AntoineSolventProfile(
        name="ethanol",
        antoine_a=8.20417,
        antoine_b=1642.89,
        antoine_c=230.300,
        mol_weight_g_mol=46.068,
        density_g_ml=0.789,
        viscosity_cp=1.10,
        activity_factor=1.00,
        ambient_rh_coupled=False,
    ),
    "ethanol_70pct": AntoineSolventProfile(
        name="ethanol_70pct",
        antoine_a=8.20417,
        antoine_b=1642.89,
        antoine_c=230.300,
        mol_weight_g_mol=41.200,
        density_g_ml=0.885,
        viscosity_cp=2.20,
        activity_factor=0.76,
        ambient_rh_coupled=False,
    ),
    "acetonitrile": AntoineSolventProfile(
        name="acetonitrile",
        antoine_a=7.11988,
        antoine_b=1314.40,
        antoine_c=230.000,
        mol_weight_g_mol=41.052,
        density_g_ml=0.786,
        viscosity_cp=0.35,
        activity_factor=1.00,
        ambient_rh_coupled=False,
    ),
    "acetone": AntoineSolventProfile(
        name="acetone",
        antoine_a=7.02447,
        antoine_b=1161.00,
        antoine_c=224.000,
        mol_weight_g_mol=58.080,
        density_g_ml=0.784,
        viscosity_cp=0.31,
        activity_factor=1.00,
        ambient_rh_coupled=False,
    ),
    "methanol": AntoineSolventProfile(
        name="methanol",
        antoine_a=8.08097,
        antoine_b=1582.27,
        antoine_c=239.726,
        mol_weight_g_mol=32.042,
        density_g_ml=0.792,
        viscosity_cp=0.55,
        activity_factor=1.00,
        ambient_rh_coupled=False,
    ),
    "dmso": AntoineSolventProfile(
        name="dmso",
        antoine_a=7.23039,
        antoine_b=1750.32,
        antoine_c=205.000,
        mol_weight_g_mol=78.130,
        density_g_ml=1.100,
        viscosity_cp=2.00,
        activity_factor=1.00,
        ambient_rh_coupled=False,
    ),
    "dmso_90pct": AntoineSolventProfile(
        name="dmso_90pct",
        antoine_a=7.23039,
        antoine_b=1750.32,
        antoine_c=205.000,
        mol_weight_g_mol=72.100,
        density_g_ml=1.090,
        viscosity_cp=3.10,
        activity_factor=0.92,
        ambient_rh_coupled=False,
    ),
    "glycerol_50pct": AntoineSolventProfile(
        name="glycerol_50pct",
        antoine_a=8.07131,
        antoine_b=1730.63,
        antoine_c=233.426,
        mol_weight_g_mol=36.000,
        density_g_ml=1.126,
        viscosity_cp=6.00,
        activity_factor=0.72,
        ambient_rh_coupled=True,
    ),
    "peg_400": AntoineSolventProfile(
        name="peg_400",
        antoine_a=8.07131,
        antoine_b=1730.63,
        antoine_c=233.426,
        mol_weight_g_mol=60.000,
        density_g_ml=1.128,
        viscosity_cp=18.00,
        activity_factor=0.45,
        ambient_rh_coupled=True,
    ),
    "whole_serum": AntoineSolventProfile(
        name="whole_serum",
        antoine_a=8.07131,
        antoine_b=1730.63,
        antoine_c=233.426,
        mol_weight_g_mol=20.000,
        density_g_ml=1.025,
        viscosity_cp=1.80,
        activity_factor=0.92,
        ambient_rh_coupled=True,
    ),
}

PLATE_DEAD_VOL_GEOMETRIES_UL: dict[str, tuple[float, float]] = {
    # (mean_dead_vol_ul, std_dead_vol_ul)
    "v_bottom": (2.5, 0.55),
    "u_bottom": (5.5, 1.10),
    "flat_bottom": (13.5, 2.60),
}

RESERVOIR_DEAD_VOL_GEOMETRIES_UL: dict[str, tuple[float, float]] = {
    # (mean_dead_vol_ul, std_dead_vol_ul)
    "v_bottom": (180.0, 28.0),
    "flat_bottom": (680.0, 85.0),
}


def resolve_solvent_profile(liquid_name: str) -> AntoineSolventProfile | None:
    """Resolve a liquid identifier to its Antoine vapor-pressure profile, if volatile."""
    key = liquid_name.strip().lower()
    if key in ANTOINE_SOLVENT_PROFILES:
        return ANTOINE_SOLVENT_PROFILES[key]
    for prefix in ("acetone", "acetonitrile", "methanol", "ethanol", "dmso", "water", "pbs", "buffer"):
        if key.startswith(prefix):
            return ANTOINE_SOLVENT_PROFILES[prefix]
    return None


def antoine_vapor_pressure_mmhg(solvent: str, temp_c: Any) -> Any:
    """Compute saturation vapor pressure P_sat (mmHg) via Antoine's equation."""
    prof = resolve_solvent_profile(solvent)
    if prof is None:
        raise KeyError(f"Unknown volatile solvent {solvent!r} for Antoine vapor pressure")
    if _torch is not None and isinstance(temp_c, _torch.Tensor):
        t_safe = _torch.clamp(temp_c, min=-prof.antoine_c + 1.0)
        return _torch.pow(10.0, prof.antoine_a - prof.antoine_b / (prof.antoine_c + t_safe))
    if _np is not None and isinstance(temp_c, _np.ndarray):
        t_safe = _np.maximum(temp_c, -prof.antoine_c + 1.0)
        return _np.power(10.0, prof.antoine_a - prof.antoine_b / (prof.antoine_c + t_safe))
    t_f = max(float(temp_c), -prof.antoine_c + 1.0)
    return 10.0 ** (prof.antoine_a - prof.antoine_b / (prof.antoine_c + t_f))


def antoine_evaporation_rate_ul_per_min(
    solvent: str,
    temp_c: Any,
    *,
    ambient_temp_c: float = 22.0,
    relative_humidity: float = 0.45,
    mass_transfer_k: float = 0.080,
) -> Any:
    """Compute pure-solvent open-well evaporation rate (uL/min) in a 96-well plate."""
    prof = resolve_solvent_profile(solvent)
    if prof is None:
        return 0.0
    p_sat = antoine_vapor_pressure_mmhg(solvent, temp_c)
    p_amb_back = 0.0
    if prof.ambient_rh_coupled and relative_humidity > 0.0:
        p_amb_sat = 10.0 ** (
            prof.antoine_a - prof.antoine_b / (prof.antoine_c + max(ambient_temp_c, -200.0))
        )
        p_amb_back = float(relative_humidity) * p_amb_sat

    scale = float(mass_transfer_k) * prof.activity_factor * prof.molar_volume_ml_mol
    if _torch is not None and isinstance(temp_c, _torch.Tensor):
        dp = _torch.clamp(p_sat - p_amb_back, min=0.0)
        tk = _torch.clamp(temp_c + 273.15, min=200.0)
        return scale * dp / tk
    if _np is not None and isinstance(temp_c, _np.ndarray):
        dp = _np.maximum(p_sat - p_amb_back, 0.0)
        tk = _np.maximum(temp_c + 273.15, 200.0)
        return scale * dp / tk
    dp_f = max(0.0, float(p_sat) - p_amb_back)
    tk_f = max(200.0, float(temp_c) + 273.15)
    return scale * dp_f / tk_f


# ---------------------------------------------------------------------------
# Exact Statistical Confidence Bounds & Tail CVaR (Zero-SciPy, Safeguarded Newton)
# ---------------------------------------------------------------------------


def _incomplete_beta_cf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b) (NIST DLMF 8.17.22)."""
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if -fpmin < d < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if -fpmin < d < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if -fpmin < c < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if -fpmin < d < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if -fpmin < c < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if -eps <= (delta - 1.0) <= eps:
            break
    return h


def _regularized_incomplete_beta_with_pdf(x: float, a: float, b: float, ln_beta: float) -> tuple[float, float]:
    """Return `(I_x(a, b), dI_x/dx)` simultaneously for safeguarded Newton root-finding."""
    if x <= 0.0:
        return 0.0, 0.0
    if x >= 1.0:
        return 1.0, 0.0
    log_x = math.log(x)
    log_1mx = math.log(1.0 - x)
    front = math.exp(a * log_x + b * log_1mx - ln_beta)
    pdf = math.exp((a - 1.0) * log_x + (b - 1.0) * log_1mx - ln_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        cdf = front * _incomplete_beta_cf(a, b, x) / a
    else:
        cdf = 1.0 - front * _incomplete_beta_cf(b, a, 1.0 - x) / b
    return cdf, pdf


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Compute exact regularized incomplete beta function I_x(a, b) to float64 precision."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    cdf, _ = _regularized_incomplete_beta_with_pdf(x, a, b, ln_beta)
    return cdf


@lru_cache(maxsize=512)
def _standard_normal_ppf(p: float) -> float:
    """Exact standard normal quantile Phi^{-1}(p) via cached erfc bisection."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"probability p must be in (0, 1), got {p}")
    lo, hi = -10.0, 10.0
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(-mid * inv_sqrt2) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@lru_cache(maxsize=8192)
def wilson_upper_bound(failures: int, n_trials: int, confidence: float = 0.95) -> float:
    """One-sided Wilson score upper confidence bound on binomial failure probability."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if failures < 0 or failures > n_trials:
        raise ValueError(f"failures {failures} outside [0, {n_trials}]")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if failures == n_trials:
        return 1.0
    z = _standard_normal_ppf(confidence)
    z2 = z * z
    n = float(n_trials)
    p_hat = failures / n
    denom = 1.0 + z2 / n
    center = p_hat + z2 / (2.0 * n)
    rad = z * math.sqrt(max(0.0, p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)))
    return min(1.0, (center + rad) / denom)


@lru_cache(maxsize=8192)
def clopper_pearson_upper_bound(failures: int, n_trials: int, confidence: float = 0.95) -> float:
    """One-sided exact Clopper-Pearson upper confidence bound via safeguarded Newton-Raphson."""
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if failures < 0 or failures > n_trials:
        raise ValueError(f"failures {failures} outside [0, {n_trials}]")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if failures == n_trials:
        return 1.0
    alpha = 1.0 - confidence
    if failures == 0:
        return 1.0 - (alpha ** (1.0 / n_trials))

    a = float(failures + 1)
    b = float(n_trials - failures)
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    lo = failures / float(n_trials)
    hi = 1.0
    # Warm-start from Wilson score bound (already within ~5e-4 of exact Clopper-Pearson root)
    p = min(1.0 - 1e-12, max(lo + 1e-12, wilson_upper_bound(failures, n_trials, confidence)))
    for _ in range(32):
        cdf, pdf = _regularized_incomplete_beta_with_pdf(p, a, b, ln_beta)
        diff = cdf - confidence
        if abs(diff) <= 1e-15 or (hi - lo) <= 1e-15:
            return p
        if diff < 0.0:
            lo = p
        else:
            hi = p
        if pdf > 1e-30:
            p_new = p - diff / pdf
            p = p_new if (lo < p_new < hi) else 0.5 * (lo + hi)
        else:
            p = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def compute_upper_cvar(values_1d: Any, alpha: float = 0.95) -> float:
    """Compute exact Rockafellar-Uryasev upper-tail CVaR (Expected Shortfall) at `alpha`."""
    tail_frac = max(1e-12, min(1.0, round(1.0 - float(alpha), 12)))
    if _np is None:
        vals = sorted(float(x) for x in values_1d)
        if not vals:
            return 0.0
        m_tail = tail_frac * len(vals)
        k_full = int(math.floor(m_tail + 1e-12))
        rem = max(0.0, m_tail - k_full)
        if k_full >= len(vals):
            return float(sum(vals) / len(vals))
        total = sum(vals[len(vals) - k_full :]) if k_full > 0 else 0.0
        if rem > 1e-12:
            total += rem * vals[len(vals) - k_full - 1]
        return float(total / m_tail)

    arr = _np.asarray(values_1d).ravel()
    n = arr.size
    if n == 0:
        return 0.0
    if float(arr.max()) == float(arr.min()):
        return float(arr[0])
    m_tail = tail_frac * n
    k_full = int(math.floor(m_tail + 1e-12))
    rem = max(0.0, m_tail - k_full)
    if k_full >= n:
        return float(arr.mean(dtype=_np.float64))
    need = k_full + (1 if rem > 1e-12 else 0)
    part = _np.partition(arr, n - need)[n - need :]
    if rem > 1e-12:
        # After partition at n - need, part[0] is the exact (n - k_full - 1)-th order statistic (VaR_alpha)
        total = float(part[1:].sum(dtype=_np.float64)) + rem * float(part[0])
        return float(total / m_tail)
    return float(part.mean(dtype=_np.float64))


# ---------------------------------------------------------------------------
# Physics Configuration & Pre-Compiled Bytecode Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MonteCarloPhysicsConfig:
    """Physical tolerance & hazard-gating configuration for batched wet-lab rehearsal."""

    # Pipetting systematic & volume-dependent random CV (ISO 8655 + <5 uL regime)
    systematic_cv: float = 0.015
    systematic_bias_shift: float = 0.0
    random_cv_high_vol: float = 0.005
    random_cv_low_vol: float = 0.020
    low_vol_threshold_ul: float = 5.0

    # Volatile solvent evaporation & open-plate dwell time
    evap_model: Literal["antoine", "core_linear"] = "antoine"
    ambient_temp_c: float = 22.0
    ambient_temp_sigma_c: float = 0.5
    relative_humidity: float = 0.45
    open_dwell_s_per_step: float = 2.5
    extra_open_dwell_s: float = 0.0
    evap_rate_cv: float = 0.12
    antoine_mass_transfer_k: float = 0.080

    # Labware bottom geometry & dead-volume starvation
    plate_geometry: Literal["spec_default", "v_bottom", "u_bottom", "flat_bottom"] = "spec_default"
    reservoir_geometry: Literal["spec_default", "v_bottom", "flat_bottom"] = "spec_default"
    dead_vol_cv: float = 0.15
    dead_vol_stops_aspiration: bool = True

    # Wetted-tip meniscus carryover
    meniscus_carryover_mean_ul: float = 0.20
    meniscus_carryover_cv: float = 0.30

    # Peltier ramp lag, liquid thermal inertia & denaturation ceiling
    peltier_ramp_rate_c_per_s: float = 1.8
    peltier_ramp_cv: float = 0.12
    liquid_thermal_tau_s: float = 8.0
    peltier_overshoot_frac: float = 0.03
    peltier_overshoot_sigma_c: float = 0.6
    denaturation_temp_c: float = 65.0

    # Statistical risk gating thresholds
    conc_drift_threshold: float = 0.05
    confidence_level: float = 0.95
    cvar_alpha: float = 0.95
    max_allowed_failure_ucb: float = 0.05

    @classmethod
    def zero_noise(
        cls,
        *,
        evap_model: Literal["antoine", "core_linear"] = "core_linear",
        open_dwell_s_per_step: float = 0.0,
        extra_open_dwell_s: float = 0.0,
        plate_geometry: Literal["spec_default", "v_bottom", "u_bottom", "flat_bottom"] = "spec_default",
        reservoir_geometry: Literal["spec_default", "v_bottom", "flat_bottom"] = "spec_default",
    ) -> MonteCarloPhysicsConfig:
        """Return a deterministic zero-noise config matching `core.py` when `evap_model='core_linear'`."""
        return cls(
            systematic_cv=0.0,
            systematic_bias_shift=0.0,
            random_cv_high_vol=0.0,
            random_cv_low_vol=0.0,
            evap_model=evap_model,
            ambient_temp_sigma_c=0.0,
            open_dwell_s_per_step=open_dwell_s_per_step,
            extra_open_dwell_s=extra_open_dwell_s,
            evap_rate_cv=0.0,
            plate_geometry=plate_geometry,
            reservoir_geometry=reservoir_geometry,
            dead_vol_cv=0.0,
            dead_vol_stops_aspiration=(evap_model != "core_linear"),
            meniscus_carryover_mean_ul=0.0,
            meniscus_carryover_cv=0.0,
            peltier_ramp_rate_c_per_s=1e9,
            peltier_ramp_cv=0.0,
            liquid_thermal_tau_s=0.0,
            peltier_overshoot_frac=0.0,
            peltier_overshoot_sigma_c=0.0,
        )

    def scaled_noise(self, sigma_scale: float) -> MonteCarloPhysicsConfig:
        """Scale all stochastic standard deviations / CVs by `sigma_scale >= 0`."""
        s = max(0.0, float(sigma_scale))
        if s == 0.0:
            return replace(
                self,
                systematic_cv=0.0,
                random_cv_high_vol=0.0,
                random_cv_low_vol=0.0,
                ambient_temp_sigma_c=0.0,
                evap_rate_cv=0.0,
                dead_vol_cv=0.0,
                meniscus_carryover_cv=0.0,
                peltier_ramp_cv=0.0,
                peltier_overshoot_sigma_c=0.0,
            )
        return replace(
            self,
            systematic_cv=self.systematic_cv * s,
            random_cv_high_vol=self.random_cv_high_vol * s,
            random_cv_low_vol=self.random_cv_low_vol * s,
            ambient_temp_sigma_c=self.ambient_temp_sigma_c * s,
            evap_rate_cv=self.evap_rate_cv * s,
            dead_vol_cv=self.dead_vol_cv * s,
            meniscus_carryover_cv=self.meniscus_carryover_cv * s,
            peltier_ramp_cv=self.peltier_ramp_cv * s,
            peltier_overshoot_sigma_c=self.peltier_overshoot_sigma_c * s,
        )


DEFAULT_MC_PHYSICS_CONFIG = MonteCarloPhysicsConfig()


def stroke_random_cv(vol_ul: float, cfg: MonteCarloPhysicsConfig) -> float:
    """Compute volume-dependent stroke random CV (>= random_cv_low_vol below low_vol_threshold_ul)."""
    if cfg.random_cv_high_vol <= 0.0 and cfg.random_cv_low_vol <= 0.0:
        return 0.0
    v = max(float(vol_ul), 0.5)
    v_thresh = max(float(cfg.low_vol_threshold_ul), 0.5)
    if v <= v_thresh:
        return float(cfg.random_cv_low_vol) * math.sqrt(v_thresh / v)
    span = max(0.0, float(cfg.random_cv_low_vol) - float(cfg.random_cv_high_vol))
    return float(cfg.random_cv_high_vol) + span * ((v_thresh / v) ** 0.75)


_OP_PICK_TIP = 1
_OP_DROP_TIP = 2
_OP_ASPIRATE_1 = 3
_OP_DISPENSE_1 = 4
_OP_MIX_1 = 5
_OP_ASPIRATE_8_TROUGH = 6
_OP_DISPENSE_8_TROUGH = 7
_OP_MIX_8_TROUGH = 8
_OP_ASPIRATE_8_PLATE = 9
_OP_DISPENSE_8_PLATE = 10
_OP_MIX_8_PLATE = 11
_OP_SEAL = 12
_OP_THAW = 13
_OP_INCUBATE = 14

_ROLE_WELL = 0
_ROLE_REAGENT = 1
_ROLE_WASTE = 2


@dataclass(frozen=True)
class _CompiledInstruction:
    opcode: int
    mount_idx: int
    channels: int
    well_idx: int
    well_group: tuple[int, ...]
    vol: float
    pip_min: float
    pip_max: float
    air_dispense: bool
    allow_wet_drop: bool
    temp_c: float
    duration_s: float
    rand_slot_a: int
    rand_slot_b: int
    full_blowout: bool = False


@dataclass(frozen=True)
class CompiledProtocolPlan:
    """Pre-compiled vectorized execution plan for `[M, N_wells]` Monte Carlo rehearsal."""

    spec: DeckSpec
    deterministic_approved: bool
    deterministic_violations: tuple[Violation, ...]
    nominal_plate_volumes: Mapping[str, float]
    nominal_deck_volumes: tuple[float, ...]

    well_names: tuple[str, ...]
    active_to_full_well: tuple[int, ...]
    active_well_names: tuple[str, ...]
    active_roles: tuple[int, ...]
    active_is_plate: tuple[bool, ...]
    active_well_max: tuple[float, ...]
    active_spec_dead_vol: tuple[float, ...]
    active_init_vol: tuple[float, ...]
    active_init_amounts: tuple[tuple[float, ...], ...]
    active_init_frozen: tuple[bool, ...]
    active_init_sealed: tuple[bool, ...]

    reagent_names: tuple[str, ...]
    reagent_is_carrier: tuple[bool, ...]
    reagent_is_solute: tuple[bool, ...]
    reagent_linear_evap_coeff: tuple[float, ...]
    reagent_has_antoine: tuple[bool, ...]
    reagent_antoine_a: tuple[float, ...]
    reagent_antoine_b: tuple[float, ...]
    reagent_antoine_c: tuple[float, ...]
    reagent_molar_vol: tuple[float, ...]
    reagent_activity: tuple[float, ...]
    reagent_rh_coupled: tuple[bool, ...]
    reagent_viscosity_cp: tuple[float, ...]

    eval_plate_active_indices: tuple[int, ...]
    eval_solute_indices: tuple[int, ...]
    nominal_eval_concs: tuple[tuple[float, ...], ...]
    nominal_eval_vols: tuple[float, ...]

    num_mounts: int
    uses_8ch: bool
    instructions: tuple[_CompiledInstruction, ...]
    total_rand_slots: int
    stroke_slots: tuple[int, ...] = ()
    stroke_vols: tuple[float, ...] = ()
    stroke_mounts: tuple[int, ...] = ()
    stroke_nozzles: tuple[int, ...] = ()
    film_slots: tuple[int, ...] = ()


def _fingerprint_steps_and_spec(steps: Any, spec: DeckSpec) -> tuple[Any, ...] | None:
    """Build an O(len(steps)) hashable cache key without JSON serialization overhead."""
    if type(steps) is not list:
        return None
    step_keys: list[tuple[tuple[str, str, Any], ...]] = []
    for s in steps:
        if type(s) is not dict:
            return None
        try:
            # Include the value type: True == 1 and 8.0 == 8 hash alike, but the schema
            # check treats them differently, so they must not share a cached verdict.
            items = tuple(sorted((k, type(v).__name__, v) for k, v in s.items()))
            hash(items)
        except TypeError:
            return None
        step_keys.append(items)

    if spec is DEFAULT_DECK_SPEC:
        spec_fp: tuple[Any, ...] = ("_default",)
    else:
        try:
            spec_fp = (
                spec.well_max,
                spec.res_max,
                spec.trash_max,
                spec.pip_min,
                spec.pip_max,
                spec.tip_rack,
                spec.plate_dead_vol,
                spec.res_dead_vol,
                tuple(sorted((k, float(v[0]), str(v[1])) for k, v in spec.start.items())),
                spec.diluents,
                spec.waste_locs,
                spec.channels,
                tuple(sorted((k, tuple(v)) for k, v in spec.pipettes.items())),
                spec.frozen_locs,
                spec.sealed_locs,
                tuple(sorted(spec.evap_coeffs.items())),
                spec.strict_tenths,
                bool(spec.containers),
                spec.tipracks,
                spec.require_declared_start,
            )
            if spec.containers:
                return None
            hash(spec_fp)
        except TypeError:
            return None
    return (tuple(step_keys), spec_fp)


_PLAN_CACHE: dict[tuple[Any, ...], CompiledProtocolPlan] = {}
_PLAN_CACHE_MAX = 128


def compile_protocol_plan(
    steps: Any,
    spec: DeckSpec = DEFAULT_DECK_SPEC,
    *,
    use_cache: bool = True,
) -> CompiledProtocolPlan:
    """Compile a protocol step list and `DeckSpec` into a reusable bytecode plan."""
    fp = _fingerprint_steps_and_spec(steps, spec) if use_cache else None
    if fp is not None:
        cached = _PLAN_CACHE.get(fp)
        if cached is not None:
            return cached

    init_deck = new_deck(spec)
    # Snapshot initial well definitions before rehearse() mutates deck in-place
    well_names = tuple(k for k in init_deck.keys() if type(k) is str and not k.startswith("_"))
    init_snapshots = {
        k: (
            init_deck[k]["role"],
            float(init_deck[k]["max"]),
            float(init_deck[k]["dead_vol"]),
            float(init_deck[k]["vol"]),
            dict(init_deck[k]["amounts"]),
            bool(init_deck[k].get("frozen", False)),
            bool(init_deck[k].get("sealed", False)),
        )
        for k in well_names
    }

    det_trace, det_end = rehearse(steps, spec=spec, deck=init_deck)
    det_approved, det_violations = verify(det_trace, det_end)
    nom_deck = det_end["deck"]

    well_to_full = {k: idx for idx, k in enumerate(well_names)}
    nominal_deck_volumes = tuple(float(nom_deck[k]["vol"]) for k in well_names)
    nominal_plate_volumes = {
        k: float(nom_deck[k]["vol"])
        for k in well_names
        if (k.startswith("plate:") or k.startswith("plate_")) and float(nom_deck[k]["vol"]) > VOL_EPS
    }

    reagent_list: list[str] = []
    seen_reagents: set[str] = set()
    for _, (_, r_name) in sorted(spec.start.items()):
        if r_name and str(r_name) not in seen_reagents:
            seen_reagents.add(str(r_name))
            reagent_list.append(str(r_name))
    if not reagent_list:
        reagent_list.append("buffer")
    reagent_names = tuple(reagent_list)
    reagent_to_idx = {r: idx for idx, r in enumerate(reagent_names)}

    diluents_lc = {d.lower() for d in spec.diluents}
    evap_map = dict(DEFAULT_EVAP_COEFFS)
    for k, v in spec.evap_coeffs.items():
        evap_map[str(k)] = float(v)

    r_is_carrier: list[bool] = []
    r_is_solute: list[bool] = []
    r_lin_evap: list[float] = []
    r_has_ant: list[bool] = []
    r_ant_a: list[float] = []
    r_ant_b: list[float] = []
    r_ant_c: list[float] = []
    r_mvol: list[float] = []
    r_act: list[float] = []
    r_rh: list[bool] = []
    r_visc: list[float] = []

    for r_name in reagent_names:
        rl = r_name.lower()
        prof = resolve_solvent_profile(r_name)
        is_dil = rl in diluents_lc
        is_car = (rl in VOLATILE_CARRIERS) or is_dil or (prof is not None)
        r_is_carrier.append(is_car)
        r_is_solute.append(not is_dil and (prof is None or rl not in ("water", "buffer", "pbs", "diluent")))
        lin_c = float(evap_map.get(r_name, 0.0))
        r_lin_evap.append(lin_c)
        if prof is not None:
            r_has_ant.append(True)
            r_ant_a.append(prof.antoine_a)
            r_ant_b.append(prof.antoine_b)
            r_ant_c.append(prof.antoine_c)
            r_mvol.append(prof.molar_volume_ml_mol)
            default_lin = DEFAULT_EVAP_COEFFS.get(r_name)
            scale_override = (
                (lin_c / default_lin)
                if (r_name in spec.evap_coeffs and default_lin and default_lin > 0.0)
                else 1.0
            )
            r_act.append(prof.activity_factor * scale_override)
            r_rh.append(prof.ambient_rh_coupled)
            r_visc.append(prof.viscosity_cp)
        elif lin_c > 0.0:
            w_prof = ANTOINE_SOLVENT_PROFILES["water"]
            r_has_ant.append(True)
            r_ant_a.append(w_prof.antoine_a)
            r_ant_b.append(w_prof.antoine_b)
            r_ant_c.append(w_prof.antoine_c)
            r_mvol.append(w_prof.molar_volume_ml_mol)
            r_act.append(lin_c / 0.08)
            r_rh.append(False)
            r_visc.append(1.0)
        else:
            r_has_ant.append(False)
            r_ant_a.append(0.0)
            r_ant_b.append(1.0)
            r_ant_c.append(273.15)
            r_mvol.append(100.0)
            r_act.append(0.0)
            r_rh.append(False)
            r_visc.append(1.0)

    touched_full_set: set[int] = set()
    for w_name in well_names:
        if init_snapshots[w_name][3] > VOL_EPS:
            touched_full_set.add(well_to_full[w_name])

    valid_steps = steps if isinstance(steps, list) else []
    for raw_s in valid_steps:
        if type(raw_s) is not dict and not isinstance(raw_s, Mapping):
            continue
        op = raw_s.get("op")
        loc = raw_s.get("loc")
        if type(op) is not str or type(loc) is not str:
            continue
        _, _, ch = _resolve_step_pipette(raw_s, spec)
        if op in LIQUID_OPS:
            if ch == 8 and (loc.startswith("plate:") or loc.startswith("plate_")):
                m_pa = _PLATE_ROW_A_RE.match(loc)
                if m_pa:
                    p_pref, p_col = m_pa.group(1), int(m_pa.group(2))
                    for r_ch in "ABCDEFGH":
                        rk = f"{p_pref}:{r_ch}{p_col}"
                        if rk in well_to_full:
                            touched_full_set.add(well_to_full[rk])
            elif loc in well_to_full:
                touched_full_set.add(well_to_full[loc])
        elif op in THERMAL_STATE_OPS:
            # Whole-plate seal/thaw/incubate only affects wells that hold initial stock or
            # participate in liquid operations; permanently dry untouched wells stay 0.0 uL.
            if not _PLATE_PREFIX_RE.match(loc) and loc in well_to_full:
                if init_snapshots[loc][3] > VOL_EPS:
                    touched_full_set.add(well_to_full[loc])

    if not touched_full_set and well_names:
        touched_full_set.add(0)

    active_to_full = tuple(sorted(touched_full_set))
    full_to_active = {f_idx: a_idx for a_idx, f_idx in enumerate(active_to_full)}
    active_well_names = tuple(well_names[f_idx] for f_idx in active_to_full)

    act_roles: list[int] = []
    act_is_plate: list[bool] = []
    act_max: list[float] = []
    act_dead: list[float] = []
    act_init_v: list[float] = []
    act_init_amts: list[tuple[float, ...]] = []
    act_frozen: list[bool] = []
    act_sealed: list[bool] = []

    n_reag = len(reagent_names)
    for w_name in active_well_names:
        role_s, w_mx, w_dv, w_iv, w_amts, w_frz, w_sld = init_snapshots[w_name]
        if role_s == "waste":
            act_roles.append(_ROLE_WASTE)
        elif role_s == "reagent":
            act_roles.append(_ROLE_REAGENT)
        else:
            act_roles.append(_ROLE_WELL)
        act_is_plate.append(w_name.startswith("plate:") or w_name.startswith("plate_"))
        act_max.append(w_mx)
        act_dead.append(w_dv)
        act_init_v.append(w_iv)
        amts = [0.0] * n_reag
        for rk, rv in w_amts.items():
            if rk in reagent_to_idx:
                amts[reagent_to_idx[rk]] = float(rv)
        act_init_amts.append(tuple(amts))
        act_frozen.append(w_frz)
        act_sealed.append(w_sld)

    mounts_map: dict[str, int] = {"_default": 0}
    dispenses_since_aspirate: dict[int, int] = {}
    uses_8ch = False
    rand_cursor = 0
    instructions: list[_CompiledInstruction] = []

    for idx_s, raw_s in enumerate(valid_steps):
        tf: Mapping[str, Any] = {}
        if idx_s < len(det_trace):
            tf = det_trace[idx_s]
            if not tf.get("known") or tf.get("schema_error") is not None:
                continue
        if type(raw_s) is not dict and not isinstance(raw_s, Mapping):
            continue

        op = str(raw_s["op"])
        raw_m = raw_s.get("pipette")
        m_key = raw_m.strip() if isinstance(raw_m, str) and raw_m.strip() else "_default"
        if m_key not in mounts_map:
            mounts_map[m_key] = len(mounts_map)
        m_idx = mounts_map[m_key]
        pip_min, pip_max, ch = _resolve_step_pipette(raw_s, spec)
        if ch == 8:
            uses_8ch = True

        if op == "pick_up_tip":
            dispenses_since_aspirate[m_idx] = 0
            instructions.append(
                _CompiledInstruction(
                    opcode=_OP_PICK_TIP,
                    mount_idx=m_idx,
                    channels=ch,
                    well_idx=-1,
                    well_group=(),
                    vol=0.0,
                    pip_min=pip_min,
                    pip_max=pip_max,
                    air_dispense=False,
                    allow_wet_drop=False,
                    temp_c=0.0,
                    duration_s=0.0,
                    rand_slot_a=-1,
                    rand_slot_b=-1,
                )
            )
        elif op == "drop_tip":
            dispenses_since_aspirate[m_idx] = 0
            instructions.append(
                _CompiledInstruction(
                    opcode=_OP_DROP_TIP,
                    mount_idx=m_idx,
                    channels=ch,
                    well_idx=-1,
                    well_group=(),
                    vol=0.0,
                    pip_min=pip_min,
                    pip_max=pip_max,
                    air_dispense=False,
                    allow_wet_drop=bool(raw_s.get("allow_wet_drop", False)),
                    temp_c=0.0,
                    duration_s=0.0,
                    rand_slot_a=-1,
                    rand_slot_b=-1,
                )
            )
        elif op in LIQUID_OPS:
            loc = str(raw_s["loc"])
            vol = float(raw_s["vol"]) if _is_finite_number(raw_s.get("vol")) else 0.0
            air_d = bool(raw_s.get("air_dispense", False))
            is_fb = False
            if op == "aspirate":
                dispenses_since_aspirate[m_idx] = 0
            elif op == "dispense":
                if "nozzle_facts" in tf and tf["nozzle_facts"]:
                    in_pip_nom = min(float(nf.get("in_pipette", 0.0)) for nf in tf["nozzle_facts"])
                    max_pip_nom = max(float(nf.get("in_pipette", 0.0)) for nf in tf["nozzle_facts"])
                else:
                    in_pip_nom = float(tf.get("in_pipette", 0.0))
                    max_pip_nom = in_pip_nom
                is_fb = (
                    dispenses_since_aspirate.get(m_idx, 0) == 0
                    and vol > VOL_EPS
                    and in_pip_nom >= vol - VOL_EPS
                    and vol >= max_pip_nom - VOL_EPS
                )
                dispenses_since_aspirate[m_idx] = dispenses_since_aspirate.get(m_idx, 0) + 1

            if ch == 1:
                a_idx = full_to_active[well_to_full[loc]]
                slot_a = rand_cursor
                slot_b = rand_cursor + 1
                rand_cursor += 2
                opc = (
                    _OP_ASPIRATE_1
                    if op == "aspirate"
                    else (_OP_DISPENSE_1 if op == "dispense" else _OP_MIX_1)
                )
                instructions.append(
                    _CompiledInstruction(
                        opcode=opc,
                        mount_idx=m_idx,
                        channels=1,
                        well_idx=a_idx,
                        well_group=(),
                        vol=vol,
                        pip_min=pip_min,
                        pip_max=pip_max,
                        air_dispense=air_d,
                        allow_wet_drop=False,
                        temp_c=0.0,
                        duration_s=0.0,
                        rand_slot_a=slot_a,
                        rand_slot_b=slot_b,
                        full_blowout=is_fb,
                    )
                )
            else:
                shared_trough = not (loc.startswith("plate:") or loc.startswith("plate_"))
                slot_a = rand_cursor
                slot_b = rand_cursor + 8
                rand_cursor += 16
                if shared_trough:
                    a_idx = full_to_active[well_to_full[loc]]
                    opc = (
                        _OP_ASPIRATE_8_TROUGH
                        if op == "aspirate"
                        else (_OP_DISPENSE_8_TROUGH if op == "dispense" else _OP_MIX_8_TROUGH)
                    )
                    instructions.append(
                        _CompiledInstruction(
                            opcode=opc,
                            mount_idx=m_idx,
                            channels=8,
                            well_idx=a_idx,
                            well_group=(),
                            vol=vol,
                            pip_min=pip_min,
                            pip_max=pip_max,
                            air_dispense=air_d,
                            allow_wet_drop=False,
                            temp_c=0.0,
                            duration_s=0.0,
                            rand_slot_a=slot_a,
                            rand_slot_b=slot_b,
                            full_blowout=is_fb,
                        )
                    )
                else:
                    m_pa = _PLATE_ROW_A_RE.match(loc)
                    assert m_pa is not None
                    p_pref, p_col = m_pa.group(1), int(m_pa.group(2))
                    w_grp = tuple(
                        full_to_active[well_to_full[f"{p_pref}:{r_ch}{p_col}"]]
                        for r_ch in "ABCDEFGH"
                    )
                    opc = (
                        _OP_ASPIRATE_8_PLATE
                        if op == "aspirate"
                        else (_OP_DISPENSE_8_PLATE if op == "dispense" else _OP_MIX_8_PLATE)
                    )
                    instructions.append(
                        _CompiledInstruction(
                            opcode=opc,
                            mount_idx=m_idx,
                            channels=8,
                            well_idx=-1,
                            well_group=w_grp,
                            vol=vol,
                            pip_min=pip_min,
                            pip_max=pip_max,
                            air_dispense=air_d,
                            allow_wet_drop=False,
                            temp_c=0.0,
                            duration_s=0.0,
                            rand_slot_a=slot_a,
                            rand_slot_b=slot_b,
                            full_blowout=is_fb,
                        )
                    )
        elif op in THERMAL_STATE_OPS:
            loc = str(raw_s["loc"])
            if _PLATE_PREFIX_RE.match(loc):
                pref_colon = f"{loc}:"
                w_grp = tuple(
                    a_idx
                    for a_idx, wn in enumerate(active_well_names)
                    if wn.startswith(pref_colon)
                )
            else:
                f_idx_w = well_to_full.get(loc, -1)
                w_grp = (full_to_active[f_idx_w],) if f_idx_w in full_to_active else ()

            if op == "seal":
                instructions.append(
                    _CompiledInstruction(
                        opcode=_OP_SEAL,
                        mount_idx=0,
                        channels=1,
                        well_idx=-1,
                        well_group=w_grp,
                        vol=0.0,
                        pip_min=pip_min,
                        pip_max=pip_max,
                        air_dispense=False,
                        allow_wet_drop=False,
                        temp_c=0.0,
                        duration_s=0.0,
                        rand_slot_a=-1,
                        rand_slot_b=-1,
                    )
                )
            elif op == "thaw":
                instructions.append(
                    _CompiledInstruction(
                        opcode=_OP_THAW,
                        mount_idx=0,
                        channels=1,
                        well_idx=-1,
                        well_group=w_grp,
                        vol=0.0,
                        pip_min=pip_min,
                        pip_max=pip_max,
                        air_dispense=False,
                        allow_wet_drop=False,
                        temp_c=0.0,
                        duration_s=0.0,
                        rand_slot_a=-1,
                        rand_slot_b=-1,
                    )
                )
            elif op == "incubate":
                slot_a = rand_cursor
                slot_b = rand_cursor + 1
                rand_cursor += 2
                instructions.append(
                    _CompiledInstruction(
                        opcode=_OP_INCUBATE,
                        mount_idx=0,
                        channels=1,
                        well_idx=-1,
                        well_group=w_grp,
                        vol=0.0,
                        pip_min=pip_min,
                        pip_max=pip_max,
                        air_dispense=False,
                        allow_wet_drop=False,
                        temp_c=float(raw_s["temp_c"]),
                        duration_s=float(raw_s["duration_s"]),
                        rand_slot_a=slot_a,
                        rand_slot_b=slot_b,
                    )
                )

    eval_solute_indices = tuple(idx for idx, is_sol in enumerate(r_is_solute) if is_sol)
    eval_plate_active_indices: list[int] = []
    nom_eval_concs: list[tuple[float, ...]] = []
    nom_eval_vols: list[float] = []
    for a_idx, w_name in enumerate(active_well_names):
        if act_is_plate[a_idx] and float(nom_deck[w_name]["vol"]) > VOL_EPS:
            eval_plate_active_indices.append(a_idx)
            nom_eval_vols.append(float(nom_deck[w_name]["vol"]))
            cmap = _conc_map(nom_deck[w_name])
            nom_eval_concs.append(tuple(float(cmap.get(reagent_names[s_i], 0.0)) for s_i in eval_solute_indices))

    plan_stroke_slots: list[int] = []
    plan_stroke_vols: list[float] = []
    plan_stroke_mounts: list[int] = []
    plan_stroke_nozzles: list[int] = []
    plan_film_slots: list[int] = []
    for ins in instructions:
        if ins.opcode in (_OP_ASPIRATE_1, _OP_DISPENSE_1, _OP_MIX_1):
            plan_stroke_slots.append(ins.rand_slot_a)
            plan_stroke_vols.append(ins.vol)
            plan_stroke_mounts.append(ins.mount_idx)
            plan_stroke_nozzles.append(0)
            plan_film_slots.append(ins.rand_slot_b)
        elif ins.opcode in (
            _OP_ASPIRATE_8_TROUGH,
            _OP_DISPENSE_8_TROUGH,
            _OP_MIX_8_TROUGH,
            _OP_ASPIRATE_8_PLATE,
            _OP_DISPENSE_8_PLATE,
            _OP_MIX_8_PLATE,
        ):
            for k in range(8):
                plan_stroke_slots.append(ins.rand_slot_a + k)
                plan_stroke_vols.append(ins.vol)
                plan_stroke_mounts.append(ins.mount_idx)
                plan_stroke_nozzles.append(k)
            if ins.opcode in (_OP_ASPIRATE_8_PLATE, _OP_DISPENSE_8_PLATE, _OP_MIX_8_PLATE):
                plan_film_slots.extend(range(ins.rand_slot_b, ins.rand_slot_b + 8))

    plan = CompiledProtocolPlan(
        spec=spec,
        deterministic_approved=det_approved,
        deterministic_violations=tuple(det_violations),
        nominal_plate_volumes=nominal_plate_volumes,
        nominal_deck_volumes=nominal_deck_volumes,
        well_names=well_names,
        active_to_full_well=active_to_full,
        active_well_names=active_well_names,
        active_roles=tuple(act_roles),
        active_is_plate=tuple(act_is_plate),
        active_well_max=tuple(act_max),
        active_spec_dead_vol=tuple(act_dead),
        active_init_vol=tuple(act_init_v),
        active_init_amounts=tuple(act_init_amts),
        active_init_frozen=tuple(act_frozen),
        active_init_sealed=tuple(act_sealed),
        reagent_names=reagent_names,
        reagent_is_carrier=tuple(r_is_carrier),
        reagent_is_solute=tuple(r_is_solute),
        reagent_linear_evap_coeff=tuple(r_lin_evap),
        reagent_has_antoine=tuple(r_has_ant),
        reagent_antoine_a=tuple(r_ant_a),
        reagent_antoine_b=tuple(r_ant_b),
        reagent_antoine_c=tuple(r_ant_c),
        reagent_molar_vol=tuple(r_mvol),
        reagent_activity=tuple(r_act),
        reagent_rh_coupled=tuple(r_rh),
        reagent_viscosity_cp=tuple(r_visc),
        eval_plate_active_indices=tuple(eval_plate_active_indices),
        eval_solute_indices=eval_solute_indices,
        nominal_eval_concs=tuple(nom_eval_concs),
        nominal_eval_vols=tuple(nom_eval_vols),
        num_mounts=max(1, len(mounts_map)),
        uses_8ch=uses_8ch,
        instructions=tuple(instructions),
        total_rand_slots=rand_cursor,
        stroke_slots=tuple(plan_stroke_slots),
        stroke_vols=tuple(plan_stroke_vols),
        stroke_mounts=tuple(plan_stroke_mounts),
        stroke_nozzles=tuple(plan_stroke_nozzles),
        film_slots=tuple(plan_film_slots),
    )
    if fp is not None:
        if len(_PLAN_CACHE) >= _PLAN_CACHE_MAX:
            _PLAN_CACHE.pop(next(iter(_PLAN_CACHE)))
        _PLAN_CACHE[fp] = plan
    return plan


def _resolve_nominal_dead_vol_and_std(
    plan: CompiledProtocolPlan,
    w_idx: int,
    cfg: MonteCarloPhysicsConfig,
) -> tuple[float, float]:
    """Return `(mean_dead_vol_ul, std_dead_vol_ul)` for active well `w_idx`."""
    role = plan.active_roles[w_idx]
    if role == _ROLE_WASTE:
        return 0.0, 0.0

    init_v = plan.active_init_vol[w_idx]
    visc_mult = 1.0
    if init_v > VOL_EPS:
        w_visc = sum(
            plan.active_init_amounts[w_idx][r] * plan.reagent_viscosity_cp[r]
            for r in range(len(plan.reagent_names))
        ) / init_v
        if w_visc > 1.2 and cfg.plate_geometry != "spec_default":
            visc_mult = 1.0 + 0.18 * math.log(w_visc)

    if plan.active_is_plate[w_idx]:
        if cfg.plate_geometry != "spec_default":
            base_m, base_s = PLATE_DEAD_VOL_GEOMETRIES_UL[cfg.plate_geometry]
            return base_m * visc_mult, (base_s if cfg.dead_vol_cv > 0.0 else 0.0)
        base_m = plan.active_spec_dead_vol[w_idx]
        return base_m, base_m * cfg.dead_vol_cv

    if role == _ROLE_REAGENT and cfg.reservoir_geometry != "spec_default":
        base_m, base_s = RESERVOIR_DEAD_VOL_GEOMETRIES_UL[cfg.reservoir_geometry]
        return base_m * visc_mult, (base_s if cfg.dead_vol_cv > 0.0 else 0.0)

    base_m = plan.active_spec_dead_vol[w_idx]
    return base_m, base_m * cfg.dead_vol_cv


# ---------------------------------------------------------------------------
# Vectorized NumPy SIMD Kernel (`[N_active, M]` -> `[M, N_wells]`)
# ---------------------------------------------------------------------------


def _run_kernel_numpy(
    plan: CompiledProtocolPlan,
    n_worlds: int,
    cfg: MonteCarloPhysicsConfig,
    seed: int,
    dtype_str: str,
    return_world_tensors: bool,
    external_normals: Any | None = None,
) -> dict[str, Any]:
    if _np is None:  # pragma: no cover
        raise RuntimeError("NumPy is required for backend='numpy'")

    np = _np
    dtype = np.float32 if dtype_str == "float32" else np.float64
    cmp_eps = 1e-4 if dtype == np.float32 else VOL_EPS

    n_act = len(plan.active_well_names)
    n_reag = len(plan.reagent_names)
    n_mounts = plan.num_mounts
    n_noz = 8 if plan.uses_8ch else 1
    m = int(n_worlds)

    n_world_globals = n_mounts * n_noz + n_act + 3
    total_draws = n_world_globals + plan.total_rand_slots
    if external_normals is not None:
        all_z = np.asarray(external_normals, dtype=dtype)
        assert all_z.shape == (total_draws, m)
    else:
        rng = np.random.default_rng(seed)
        all_z = rng.standard_normal((total_draws, m), dtype=dtype)

    g_cur = 0
    sys_z = all_z[g_cur : g_cur + n_mounts * n_noz].reshape(n_mounts, n_noz, m)
    g_cur += n_mounts * n_noz
    sys_bias = dtype(cfg.systematic_bias_shift) + dtype(cfg.systematic_cv) * sys_z

    dead_z = all_z[g_cur : g_cur + n_act]
    g_cur += n_act
    dead_vol = np.empty((n_act, m), dtype=dtype)
    for w_i in range(n_act):
        dm, ds = _resolve_nominal_dead_vol_and_std(plan, w_i, cfg)
        if ds > 0.0:
            np.maximum(dtype(0.0), dtype(dm) + dtype(ds) * dead_z[w_i], out=dead_vol[w_i])
        else:
            dead_vol[w_i].fill(dtype(dm))

    evap_world_mult = (
        np.exp(dtype(cfg.evap_rate_cv) * all_z[g_cur])
        if cfg.evap_rate_cv > 0.0
        else np.ones(m, dtype=dtype)
    )
    g_cur += 1
    amb_temp = (
        dtype(cfg.ambient_temp_c) + dtype(cfg.ambient_temp_sigma_c) * all_z[g_cur]
        if cfg.ambient_temp_sigma_c > 0.0
        else np.full(m, dtype(cfg.ambient_temp_c), dtype=dtype)
    )
    g_cur += 1
    peltier_rate = (
        np.maximum(
            dtype(0.1),
            dtype(cfg.peltier_ramp_rate_c_per_s) * (dtype(1.0) + dtype(cfg.peltier_ramp_cv) * all_z[g_cur]),
        )
        if cfg.peltier_ramp_cv > 0.0
        else np.full(m, dtype(max(0.1, cfg.peltier_ramp_rate_c_per_s)), dtype=dtype)
    )
    g_cur += 1
    step_z = all_z[g_cur:]

    # Pre-compute ALL liquid stroke volumes & meniscus film draws in 2 fused SIMD batches!
    carry_on = cfg.meniscus_carryover_mean_ul > 0.0
    stroke_slots = list(plan.stroke_slots)
    pre_v_req: dict[int, Any] = {}
    if stroke_slots:
        s_vols_arr = np.array(plan.stroke_vols, dtype=dtype)[:, None]
        s_cvs_arr = np.array([stroke_random_cv(v, cfg) for v in plan.stroke_vols], dtype=dtype)[:, None]
        s_bias_arr = sys_bias[list(plan.stroke_mounts), list(plan.stroke_nozzles)]
        batch_v_req = np.maximum(
            dtype(0.0),
            s_vols_arr * (dtype(1.0) + s_bias_arr + s_cvs_arr * step_z[stroke_slots]),
        )
        for idx_s, sl in enumerate(stroke_slots):
            pre_v_req[sl] = batch_v_req[idx_s]

    pre_film_draws: dict[int, Any] = {}
    if carry_on and plan.film_slots:
        film_slots = list(plan.film_slots)
        if cfg.meniscus_carryover_cv > 0.0:
            batch_films = dtype(cfg.meniscus_carryover_mean_ul) * np.exp(
                dtype(cfg.meniscus_carryover_cv) * step_z[film_slots]
            )
            for idx_f, sl in enumerate(film_slots):
                pre_film_draws[sl] = batch_films[idx_f]
        else:
            const_film = np.full(m, dtype(cfg.meniscus_carryover_mean_ul), dtype=dtype)
            for sl in film_slots:
                pre_film_draws[sl] = const_film

    # Precompute pure-component ambient Antoine evaporation rate [R, M] ONCE before step loop!
    p_amb_back_r = [0.0] * n_reag
    for r_i in range(n_reag):
        if plan.reagent_has_antoine[r_i] and plan.reagent_rh_coupled[r_i] and cfg.relative_humidity > 0.0:
            p_amb_sat = 10.0 ** (
                plan.reagent_antoine_a[r_i]
                - plan.reagent_antoine_b[r_i] / (plan.reagent_antoine_c[r_i] + max(cfg.ambient_temp_c, -200.0))
            )
            p_amb_back_r[r_i] = cfg.relative_humidity * p_amb_sat

    r_has_ant = plan.reagent_has_antoine
    any_volatile = any(r_has_ant) or any(c > 0.0 for c in plan.reagent_linear_evap_coeff)
    amb_antoine_rate_rm = np.zeros((n_reag, m), dtype=dtype)
    amb_linear_therm_mult = (
        (dtype(1.0) + np.maximum(dtype(0.0), amb_temp - dtype(20.0)) / dtype(18.0)) * evap_world_mult
    )
    if any_volatile and cfg.evap_model == "antoine":
        tk_amb = np.maximum(amb_temp + dtype(273.15), dtype(200.0))
        for r_i in range(n_reag):
            if r_has_ant[r_i]:
                t_safe = np.maximum(amb_temp, dtype(-plan.reagent_antoine_c[r_i] + 1.0))
                p_sat = np.power(
                    dtype(10.0),
                    dtype(plan.reagent_antoine_a[r_i])
                    - dtype(plan.reagent_antoine_b[r_i]) / (dtype(plan.reagent_antoine_c[r_i]) + t_safe),
                )
                dp = np.maximum(dtype(0.0), p_sat - dtype(p_amb_back_r[r_i]))
                scale_r = dtype(
                    cfg.antoine_mass_transfer_k * plan.reagent_activity[r_i] * plan.reagent_molar_vol[r_i]
                )
                amb_antoine_rate_rm[r_i] = scale_r * (dp / tk_amb) * evap_world_mult

    # Initialize [n_act, M] and [n_act, R, M] deck state
    well_vol = np.empty((n_act, m), dtype=dtype)
    well_amounts = np.empty((n_act, n_reag, m), dtype=dtype)
    well_temp_c = np.empty((n_act, m), dtype=dtype)
    well_evap_loss = np.zeros((n_act, m), dtype=dtype)
    well_sealed = list(plan.active_init_sealed)
    well_frozen = list(plan.active_init_frozen)
    well_at_ambient = [not f for f in well_frozen]
    well_has_liquid = [v > VOL_EPS for v in plan.active_init_vol]
    well_last_clock_s = [0.0] * n_act

    for w_i in range(n_act):
        well_vol[w_i].fill(dtype(plan.active_init_vol[w_i]))
        for r_i in range(n_reag):
            well_amounts[w_i, r_i].fill(dtype(plan.active_init_amounts[w_i][r_i]))
        if well_frozen[w_i]:
            well_temp_c[w_i].fill(dtype(-20.0))
        else:
            well_temp_c[w_i] = amb_temp

    pip_vol = np.zeros((n_mounts, n_noz, m), dtype=dtype)
    pip_amounts = np.zeros((n_mounts, n_noz, n_reag, m), dtype=dtype)
    tip_film_vol = np.zeros((n_mounts, n_noz, m), dtype=dtype)
    tip_film_amounts = np.zeros((n_mounts, n_noz, n_reag, m), dtype=dtype)
    tip_has_film = [[False] * n_noz for _ in range(n_mounts)]

    starved = np.zeros(m, dtype=np.bool_)
    overflowed = np.zeros(m, dtype=np.bool_)
    denatured = np.zeros(m, dtype=np.bool_)
    max_shortfall_ul = np.zeros(m, dtype=dtype)
    max_overflow_ul = np.zeros(m, dtype=dtype)
    max_thermal_excess_c = np.zeros(m, dtype=dtype)

    r_car_mask = np.array(plan.reagent_is_carrier, dtype=np.bool_)
    r_sol_mask = np.array(plan.reagent_is_solute, dtype=np.bool_)
    inv_molar_vol = tuple(dtype(1.0 / mv) for mv in plan.reagent_molar_vol)

    # Pre-allocated reusable 1D & 2D scratch buffers for hot loop
    tmp_m1 = np.empty(m, dtype=dtype)
    tmp_m2 = np.empty(m, dtype=dtype)
    tmp_m3 = np.empty(m, dtype=dtype)
    tmp_rm = np.empty((n_reag, m), dtype=dtype)

    def _evaporate_well_np(
        w_i: int,
        temp_eff_m: Any,
        duration_s: float,
        step_turb_z: Any | None,
        is_ambient: bool,
    ) -> None:
        if (
            duration_s <= 0.0
            or not well_has_liquid[w_i]
            or well_sealed[w_i]
            or well_frozen[w_i]
            or not any_volatile
            or plan.active_roles[w_i] == _ROLE_WASTE
        ):
            return

        wv = well_vol[w_i]
        dur_min = dtype(duration_s / 60.0)

        if cfg.evap_model == "core_linear":
            w_sum = np.zeros(m, dtype=dtype)
            num_sum = np.zeros(m, dtype=dtype)
            for r_i in range(n_reag):
                ec = plan.reagent_linear_evap_coeff[r_i]
                if ec > 0.0:
                    amt_r = well_amounts[w_i, r_i]
                    w_sum += amt_r
                    num_sum += amt_r * dtype(ec)
            eff_coeff = np.where(w_sum > VOL_EPS, num_sum / np.maximum(w_sum, dtype(1e-30)), dtype(0.0))
            if is_ambient and step_turb_z is None:
                raw_loss = eff_coeff * (dur_min * amb_linear_therm_mult)
            else:
                turb = (
                    evap_world_mult * np.exp(dtype(0.5 * cfg.evap_rate_cv) * step_turb_z)
                    if (step_turb_z is not None and cfg.evap_rate_cv > 0.0)
                    else evap_world_mult
                )
                therm_fac = dtype(1.0) + np.maximum(dtype(0.0), temp_eff_m - dtype(20.0)) / dtype(18.0)
                raw_loss = eff_coeff * dur_min * therm_fac * turb
            actual_loss = np.minimum(wv, np.maximum(dtype(0.0), raw_loss))
            well_evap_loss[w_i] += actual_loss
            c_total = well_amounts[w_i, r_car_mask].sum(axis=0) if r_car_mask.any() else np.zeros(m, dtype=dtype)
            c_deduct = np.minimum(actual_loss, c_total)
            frac_rem = np.where(
                c_total > VOL_EPS,
                np.maximum(dtype(0.0), dtype(1.0) - c_deduct / np.maximum(c_total, dtype(1e-30))),
                dtype(0.0),
            )
            for r_i in range(n_reag):
                if plan.reagent_is_carrier[r_i]:
                    well_amounts[w_i, r_i] *= frac_rem
            new_v = np.maximum(dtype(0.0), wv - actual_loss)
            empty_m = new_v <= cmp_eps
            if empty_m.any():
                new_v[empty_m] = 0.0
                well_amounts[w_i, :, empty_m] = 0.0
            well_vol[w_i] = new_v
            return

        # Fast-path ambient Antoine evaporation using precomputed amb_antoine_rate_rm [R, M]
        if is_ambient and step_turb_z is None:
            if n_reag == 1:
                if r_has_ant[0]:
                    amt_0 = well_amounts[w_i, 0]
                    np.multiply(amb_antoine_rate_rm[0], dur_min, out=tmp_m1)
                    np.minimum(amt_0, tmp_m1, out=tmp_m1)
                    np.subtract(amt_0, tmp_m1, out=amt_0)
                    np.maximum(amt_0, dtype(0.0), out=amt_0)
                    well_evap_loss[w_i] += tmp_m1
                    well_vol[w_i] = amt_0
                return

            tmp_m1.fill(0.0)  # total_moles
            for r_i in range(n_reag):
                np.multiply(well_amounts[w_i, r_i], inv_molar_vol[r_i], out=tmp_rm[r_i])
                np.add(tmp_m1, tmp_rm[r_i], out=tmp_m1)
            np.maximum(tmp_m1, dtype(1e-30), out=tmp_m2)  # safe_total_moles
            has_moles = tmp_m1 > 1e-30
            for r_i in range(n_reag):
                if not r_has_ant[r_i]:
                    continue
                amt_r = well_amounts[w_i, r_i]
                np.divide(tmp_rm[r_i], tmp_m2, out=tmp_m3)
                np.multiply(tmp_m3, has_moles, out=tmp_m3)
                np.multiply(tmp_m3, amb_antoine_rate_rm[r_i], out=tmp_m3)
                np.multiply(tmp_m3, dur_min, out=tmp_m3)
                np.minimum(amt_r, tmp_m3, out=tmp_m3)
                np.subtract(amt_r, tmp_m3, out=amt_r)
                np.maximum(amt_r, dtype(0.0), out=amt_r)
                well_evap_loss[w_i] += tmp_m3
                np.subtract(wv, tmp_m3, out=wv)
            np.maximum(wv, dtype(0.0), out=wv)
            return

        # General non-ambient (heated / thawed) Antoine evaporation
        turb = (
            evap_world_mult * np.exp(dtype(0.5 * cfg.evap_rate_cv) * step_turb_z)
            if (step_turb_z is not None and cfg.evap_rate_cv > 0.0)
            else evap_world_mult
        )
        total_moles = np.zeros(m, dtype=dtype)
        moles_by_r = []
        for r_i in range(n_reag):
            mr = well_amounts[w_i, r_i] * inv_molar_vol[r_i]
            moles_by_r.append(mr)
            total_moles += mr
        tk = np.maximum(temp_eff_m + dtype(273.15), dtype(200.0))
        safe_moles = np.maximum(total_moles, dtype(1e-30))
        has_moles = total_moles > 1e-30
        for r_i in range(n_reag):
            if not r_has_ant[r_i]:
                continue
            amt_r = well_amounts[w_i, r_i]
            x_r = (moles_by_r[r_i] / safe_moles) * has_moles
            t_safe = np.maximum(temp_eff_m, dtype(-plan.reagent_antoine_c[r_i] + 1.0))
            p_sat = np.power(
                dtype(10.0),
                dtype(plan.reagent_antoine_a[r_i])
                - dtype(plan.reagent_antoine_b[r_i]) / (dtype(plan.reagent_antoine_c[r_i]) + t_safe),
            )
            dp = np.maximum(dtype(0.0), p_sat - dtype(p_amb_back_r[r_i]))
            rate_r = (
                dtype(cfg.antoine_mass_transfer_k * plan.reagent_activity[r_i] * plan.reagent_molar_vol[r_i])
                * x_r
                * (dp / tk)
                * turb
            )
            loss_r = np.minimum(amt_r, np.maximum(dtype(0.0), rate_r * dur_min))
            well_amounts[w_i, r_i] = np.maximum(dtype(0.0), amt_r - loss_r)
            well_evap_loss[w_i] += loss_r
        np.sum(well_amounts[w_i], axis=0, out=well_vol[w_i])

    def _sync_ambient_dwell_np(w_i: int, now_s: float, force: bool = False) -> None:
        if cfg.open_dwell_s_per_step <= 0.0:
            return
        dt_s = now_s - well_last_clock_s[w_i]
        if dt_s >= 15.0 or (force and dt_s > 0.0):
            if well_has_liquid[w_i]:
                _evaporate_well_np(w_i, well_temp_c[w_i], dt_s, None, well_at_ambient[w_i])
            well_last_clock_s[w_i] = now_s
        elif not well_has_liquid[w_i] and dt_s > 0.0:
            well_last_clock_s[w_i] = now_s

    def _wash_in_film_np(m_idx: int, nz_idx: int, w_i: int) -> None:
        if tip_has_film[m_idx][nz_idx] and plan.active_roles[w_i] != _ROLE_WASTE:
            well_vol[w_i] += tip_film_vol[m_idx, nz_idx]
            well_amounts[w_i] += tip_film_amounts[m_idx, nz_idx]
            tip_film_vol[m_idx, nz_idx].fill(0.0)
            tip_film_amounts[m_idx, nz_idx].fill(0.0)
            tip_has_film[m_idx][nz_idx] = False
            well_has_liquid[w_i] = True

    def _adhere_film_np(m_idx: int, nz_idx: int, w_i: int, rand_slot: int) -> None:
        if not carry_on or not well_has_liquid[w_i] or plan.active_roles[w_i] == _ROLE_WASTE:
            return
        wv = well_vol[w_i]
        raw_film = pre_film_draws[rand_slot]
        np.multiply(wv, dtype(0.05), out=tmp_m1)
        v_film = np.minimum(raw_film, tmp_m1)
        np.maximum(wv, dtype(1e-30), out=tmp_m2)
        np.divide(v_film, tmp_m2, out=tmp_m3)
        np.multiply(tmp_m3, wv > VOL_EPS, out=tmp_m3)
        np.multiply(well_amounts[w_i], tmp_m3, out=tip_film_amounts[m_idx, nz_idx])
        well_amounts[w_i] -= tip_film_amounts[m_idx, nz_idx]
        np.maximum(well_amounts[w_i], dtype(0.0), out=well_amounts[w_i])
        np.subtract(wv, v_film, out=wv)
        np.maximum(wv, dtype(0.0), out=wv)
        tip_film_vol[m_idx, nz_idx] = v_film
        tip_has_film[m_idx][nz_idx] = True

    clock_s = 0.0
    dt_step = float(cfg.open_dwell_s_per_step)

    for ins in plan.instructions:
        clock_s += dt_step
        opc = ins.opcode

        if opc == _OP_PICK_TIP:
            c_lim = 8 if ins.channels == 8 else 1
            pip_vol[ins.mount_idx, :c_lim].fill(0.0)
            pip_amounts[ins.mount_idx, :c_lim].fill(0.0)
            tip_film_vol[ins.mount_idx, :c_lim].fill(0.0)
            tip_film_amounts[ins.mount_idx, :c_lim].fill(0.0)
            for k in range(c_lim):
                tip_has_film[ins.mount_idx][k] = False

        elif opc == _OP_DROP_TIP:
            pip_vol[ins.mount_idx].fill(0.0)
            pip_amounts[ins.mount_idx].fill(0.0)
            tip_film_vol[ins.mount_idx].fill(0.0)
            tip_film_amounts[ins.mount_idx].fill(0.0)
            for k in range(n_noz):
                tip_has_film[ins.mount_idx][k] = False

        elif opc == _OP_ASPIRATE_1:
            w_i = ins.well_idx
            m_i = ins.mount_idx
            _sync_ambient_dwell_np(w_i, clock_s)
            v_req = pre_v_req[ins.rand_slot_a]

            np.add(pip_vol[m_i, 0], v_req, out=tmp_m2)
            tmp_m2 -= dtype(ins.pip_max)
            np.maximum(max_overflow_ul, tmp_m2, out=max_overflow_ul)
            overflowed |= tmp_m2 > cmp_eps

            if carry_on:
                _wash_in_film_np(m_i, 0, w_i)

            wv = well_vol[w_i]
            np.subtract(wv, dead_vol[w_i], out=tmp_m2)
            np.maximum(tmp_m2, dtype(0.0), out=tmp_m2)  # v_usable in tmp_m2
            np.subtract(v_req, tmp_m2, out=tmp_m3)  # short in tmp_m3
            np.maximum(max_shortfall_ul, tmp_m3, out=max_shortfall_ul)
            starved |= tmp_m3 > cmp_eps

            v_cap = tmp_m2 if cfg.dead_vol_stops_aspiration else wv
            np.minimum(v_req, v_cap, out=tmp_m1)  # take in tmp_m1
            np.maximum(wv, dtype(1e-30), out=tmp_m2)
            np.divide(tmp_m1, tmp_m2, out=tmp_m3)
            tmp_m3 *= wv > VOL_EPS
            np.multiply(well_amounts[w_i], tmp_m3, out=tmp_rm)
            well_amounts[w_i] -= tmp_rm
            np.maximum(well_amounts[w_i], dtype(0.0), out=well_amounts[w_i])
            pip_amounts[m_i, 0] += tmp_rm
            wv -= tmp_m1
            np.maximum(wv, dtype(0.0), out=wv)
            pip_vol[m_i, 0] += tmp_m1

            if carry_on:
                _adhere_film_np(m_i, 0, w_i, ins.rand_slot_b)

        elif opc == _OP_DISPENSE_1:
            w_i = ins.well_idx
            m_i = ins.mount_idx
            _sync_ambient_dwell_np(w_i, clock_s)
            pv = pip_vol[m_i, 0]
            if ins.full_blowout:
                well_amounts[w_i] += pip_amounts[m_i, 0]
                well_vol[w_i] += pv
                pip_vol[m_i, 0].fill(0.0)
                pip_amounts[m_i, 0].fill(0.0)
            else:
                v_req = pre_v_req[ins.rand_slot_a]
                np.subtract(v_req, pv, out=tmp_m2)  # d_short
                np.maximum(max_shortfall_ul, tmp_m2, out=max_shortfall_ul)
                starved |= tmp_m2 > cmp_eps

                np.minimum(v_req, pv, out=tmp_m1)  # give in tmp_m1
                np.maximum(pv, dtype(1e-30), out=tmp_m2)
                np.divide(tmp_m1, tmp_m2, out=tmp_m3)
                tmp_m3 *= pv > VOL_EPS
                np.multiply(pip_amounts[m_i, 0], tmp_m3, out=tmp_rm)
                pip_amounts[m_i, 0] -= tmp_rm
                np.maximum(pip_amounts[m_i, 0], dtype(0.0), out=pip_amounts[m_i, 0])
                well_amounts[w_i] += tmp_rm
                pv -= tmp_m1
                np.maximum(pv, dtype(0.0), out=pv)
                keep_p = pv > cmp_eps
                pv *= keep_p
                pip_amounts[m_i, 0] *= keep_p
                well_vol[w_i] += tmp_m1
            well_has_liquid[w_i] = True

            if carry_on and not ins.air_dispense and plan.active_roles[w_i] != _ROLE_WASTE:
                _wash_in_film_np(m_i, 0, w_i)
                _adhere_film_np(m_i, 0, w_i, ins.rand_slot_b)

            np.subtract(well_vol[w_i], dtype(plan.active_well_max[w_i]), out=tmp_m2)
            np.maximum(max_overflow_ul, tmp_m2, out=max_overflow_ul)
            overflowed |= tmp_m2 > cmp_eps

        elif opc == _OP_MIX_1:
            w_i = ins.well_idx
            m_i = ins.mount_idx
            _sync_ambient_dwell_np(w_i, clock_s)
            v_req = pre_v_req[ins.rand_slot_a]

            np.add(pip_vol[m_i, 0], v_req, out=tmp_m2)
            tmp_m2 -= dtype(ins.pip_max)
            np.maximum(max_overflow_ul, tmp_m2, out=max_overflow_ul)
            overflowed |= tmp_m2 > cmp_eps

            np.subtract(well_vol[w_i], dead_vol[w_i], out=tmp_m2)
            np.maximum(tmp_m2, dtype(0.0), out=tmp_m2)
            np.subtract(v_req, tmp_m2, out=tmp_m3)
            np.maximum(max_shortfall_ul, tmp_m3, out=max_shortfall_ul)
            starved |= tmp_m3 > cmp_eps

            if carry_on and plan.active_roles[w_i] != _ROLE_WASTE:
                _wash_in_film_np(m_i, 0, w_i)
                _adhere_film_np(m_i, 0, w_i, ins.rand_slot_b)

        elif opc in (_OP_ASPIRATE_8_TROUGH, _OP_DISPENSE_8_TROUGH, _OP_MIX_8_TROUGH):
            w_i = ins.well_idx
            m_i = ins.mount_idx
            _sync_ambient_dwell_np(w_i, clock_s)
            cv_s = dtype(stroke_random_cv(ins.vol, cfg))
            z_8 = step_z[ins.rand_slot_a : ins.rand_slot_a + 8]
            v_req_8 = np.maximum(
                dtype(0.0),
                dtype(ins.vol) * (dtype(1.0) + sys_bias[m_i, :8] + cv_s * z_8),
            )
            if opc == _OP_ASPIRATE_8_TROUGH:
                barrel_over = (pip_vol[m_i, :8] + v_req_8).max(axis=0) - dtype(ins.pip_max)
                np.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                overflowed |= barrel_over > cmp_eps

                wv = well_vol[w_i]
                v_usable = np.maximum(dtype(0.0), wv - dead_vol[w_i])
                req_tot = v_req_8.sum(axis=0)
                short = req_tot - v_usable
                np.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                starved |= short > cmp_eps

                v_cap = v_usable if cfg.dead_vol_stops_aspiration else wv
                take_tot = np.minimum(req_tot, v_cap)
                req_safe = np.maximum(req_tot, dtype(1e-30))
                share_8 = np.where(req_tot > VOL_EPS, v_req_8 / req_safe, dtype(0.125))
                take_8 = share_8 * take_tot
                frac = np.where(wv > VOL_EPS, take_tot / np.maximum(wv, dtype(1e-30)), dtype(0.0))
                moved_tot = well_amounts[w_i] * frac
                well_amounts[w_i] = np.maximum(dtype(0.0), well_amounts[w_i] - moved_tot)
                pip_amounts[m_i, :8] += share_8[:, None, :] * moved_tot[None, :, :]
                well_vol[w_i] = np.maximum(dtype(0.0), wv - take_tot)
                pip_vol[m_i, :8] += take_8

            elif opc == _OP_DISPENSE_8_TROUGH:
                pv_8 = pip_vol[m_i, :8]
                if ins.full_blowout:
                    well_amounts[w_i] += pip_amounts[m_i, :8].sum(axis=0)
                    well_vol[w_i] += pv_8.sum(axis=0)
                    pip_vol[m_i, :8].fill(0.0)
                    pip_amounts[m_i, :8].fill(0.0)
                else:
                    d_short = (v_req_8 - pv_8).max(axis=0)
                    np.maximum(max_shortfall_ul, d_short, out=max_shortfall_ul)
                    starved |= d_short > cmp_eps

                    give_8 = np.minimum(v_req_8, pv_8)
                    frac_8 = np.where(pv_8 > VOL_EPS, give_8 / np.maximum(pv_8, dtype(1e-30)), dtype(0.0))
                    moved_8 = pip_amounts[m_i, :8] * frac_8[:, None, :]
                    pip_amounts[m_i, :8] = np.maximum(dtype(0.0), pip_amounts[m_i, :8] - moved_8)
                    well_amounts[w_i] += moved_8.sum(axis=0)
                    new_pv8 = np.maximum(dtype(0.0), pv_8 - give_8)
                    empty_p8 = new_pv8 <= cmp_eps
                    if empty_p8.any():
                        new_pv8[empty_p8] = 0.0
                        for k in range(8):
                            pip_amounts[m_i, k, :, empty_p8[k]] = 0.0
                    pip_vol[m_i, :8] = new_pv8
                    well_vol[w_i] += give_8.sum(axis=0)
                well_has_liquid[w_i] = True
                w_over = well_vol[w_i] - dtype(plan.active_well_max[w_i])
                np.maximum(max_overflow_ul, w_over, out=max_overflow_ul)
                overflowed |= w_over > cmp_eps

            else:
                barrel_over = (pip_vol[m_i, :8] + v_req_8).max(axis=0) - dtype(ins.pip_max)
                np.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                overflowed |= barrel_over > cmp_eps
                v_usable = np.maximum(dtype(0.0), well_vol[w_i] - dead_vol[w_i])
                short = v_req_8.sum(axis=0) - v_usable
                np.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                starved |= short > cmp_eps

        elif opc in (_OP_ASPIRATE_8_PLATE, _OP_DISPENSE_8_PLATE, _OP_MIX_8_PLATE):
            m_i = ins.mount_idx
            for k, w_i in enumerate(ins.well_group):
                _sync_ambient_dwell_np(w_i, clock_s)
                v_req = pre_v_req[ins.rand_slot_a + k]
                if opc == _OP_ASPIRATE_8_PLATE:
                    barrel_over = (pip_vol[m_i, k] + v_req) - dtype(ins.pip_max)
                    np.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                    overflowed |= barrel_over > cmp_eps
                    if carry_on:
                        _wash_in_film_np(m_i, k, w_i)
                    wv = well_vol[w_i]
                    v_usable = np.maximum(dtype(0.0), wv - dead_vol[w_i])
                    short = v_req - v_usable
                    np.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                    starved |= short > cmp_eps
                    v_cap = v_usable if cfg.dead_vol_stops_aspiration else wv
                    take = np.minimum(v_req, v_cap)
                    frac = np.where(wv > VOL_EPS, take / np.maximum(wv, dtype(1e-30)), dtype(0.0))
                    moved = well_amounts[w_i] * frac
                    well_amounts[w_i] = np.maximum(dtype(0.0), well_amounts[w_i] - moved)
                    pip_amounts[m_i, k] += moved
                    well_vol[w_i] = np.maximum(dtype(0.0), wv - take)
                    pip_vol[m_i, k] += take
                    if carry_on:
                        _adhere_film_np(m_i, k, w_i, ins.rand_slot_b + k)
                elif opc == _OP_DISPENSE_8_PLATE:
                    pv = pip_vol[m_i, k]
                    if ins.full_blowout:
                        well_amounts[w_i] += pip_amounts[m_i, k]
                        well_vol[w_i] += pv
                        pip_vol[m_i, k].fill(0.0)
                        pip_amounts[m_i, k].fill(0.0)
                    else:
                        d_short = v_req - pv
                        np.maximum(max_shortfall_ul, d_short, out=max_shortfall_ul)
                        starved |= d_short > cmp_eps
                        give = np.minimum(v_req, pv)
                        frac = np.where(pv > VOL_EPS, give / np.maximum(pv, dtype(1e-30)), dtype(0.0))
                        moved = pip_amounts[m_i, k] * frac
                        pip_amounts[m_i, k] = np.maximum(dtype(0.0), pip_amounts[m_i, k] - moved)
                        well_amounts[w_i] += moved
                        new_pv = np.maximum(dtype(0.0), pv - give)
                        empty_p = new_pv <= cmp_eps
                        if empty_p.any():
                            new_pv[empty_p] = 0.0
                            pip_amounts[m_i, k, :, empty_p] = 0.0
                        pip_vol[m_i, k] = new_pv
                        well_vol[w_i] += give
                    well_has_liquid[w_i] = True
                    if carry_on and not ins.air_dispense:
                        _wash_in_film_np(m_i, k, w_i)
                        _adhere_film_np(m_i, k, w_i, ins.rand_slot_b + k)
                    w_over = well_vol[w_i] - dtype(plan.active_well_max[w_i])
                    np.maximum(max_overflow_ul, w_over, out=max_overflow_ul)
                    overflowed |= w_over > cmp_eps
                else:
                    barrel_over = (pip_vol[m_i, k] + v_req) - dtype(ins.pip_max)
                    np.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                    overflowed |= barrel_over > cmp_eps
                    v_usable = np.maximum(dtype(0.0), well_vol[w_i] - dead_vol[w_i])
                    short = v_req - v_usable
                    np.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                    starved |= short > cmp_eps
                    if carry_on:
                        _wash_in_film_np(m_i, k, w_i)
                        _adhere_film_np(m_i, k, w_i, ins.rand_slot_b + k)

        elif opc == _OP_SEAL:
            for w_i in ins.well_group:
                _sync_ambient_dwell_np(w_i, clock_s, force=True)
                well_sealed[w_i] = True

        elif opc == _OP_THAW:
            for w_i in ins.well_group:
                well_frozen[w_i] = False
                well_at_ambient[w_i] = False
                well_temp_c[w_i].fill(dtype(4.0))
                well_last_clock_s[w_i] = clock_s

        elif opc == _OP_INCUBATE:
            t_set = dtype(ins.temp_c)
            dur_s = float(ins.duration_s)
            z_over = step_z[ins.rand_slot_a]
            z_turb = step_z[ins.rand_slot_b]
            for w_i in ins.well_group:
                _sync_ambient_dwell_np(w_i, clock_s, force=True)
            clock_s += dur_s
            for w_i in ins.well_group:
                well_last_clock_s[w_i] = clock_s
                if well_frozen[w_i]:
                    continue
                well_at_ambient[w_i] = False
                if not well_has_liquid[w_i]:
                    well_temp_c[w_i].fill(t_set)
                    continue
                t0 = well_temp_c[w_i]
                wv = well_vol[w_i]
                if cfg.liquid_thermal_tau_s <= 0.0 and cfg.peltier_ramp_rate_c_per_s >= 1e8:
                    t_eff = np.full(m, t_set, dtype=dtype)
                    t_end = t_eff
                else:
                    t_ramp = np.abs(t_set - t0) / peltier_rate
                    tau_liq = dtype(cfg.liquid_thermal_tau_s) * (dtype(1.0) + wv / dtype(100.0))
                    tau_eff = np.maximum(dtype(1e-6), tau_liq + dtype(0.5) * t_ramp)
                    u = dtype(dur_s) / tau_eff
                    exp_u = np.exp(-np.minimum(u, dtype(60.0)))
                    mean_relax = np.where(u > 1e-5, (dtype(1.0) - exp_u) / u, dtype(1.0))
                    t_eff = t_set + (t0 - t_set) * mean_relax
                    t_end = t_set + (t0 - t_set) * exp_u

                heating_delta = np.maximum(dtype(0.0), t_set - t0)
                overshoot = np.where(
                    t_set > t0,
                    np.maximum(
                        dtype(0.0),
                        dtype(cfg.peltier_overshoot_frac) * heating_delta
                        + dtype(cfg.peltier_overshoot_sigma_c) * z_over,
                    ),
                    dtype(0.0),
                )
                reach_frac = (
                    dtype(1.0)
                    if (cfg.liquid_thermal_tau_s <= 0.0 and cfg.peltier_ramp_rate_c_per_s >= 1e8)
                    else np.where(t_set > t0, (t_end - t0) / np.maximum(heating_delta, dtype(1e-6)), dtype(1.0))
                )
                t_peak = np.maximum(t0, t_end + reach_frac * overshoot)
                well_temp_c[w_i] = t_end

                if well_has_liquid[w_i]:
                    sol_mass = (
                        well_amounts[w_i, r_sol_mask].sum(axis=0)
                        if r_sol_mask.any()
                        else wv
                    )
                    has_sensitive = sol_mass > VOL_EPS
                    if has_sensitive.any():
                        t_exc = np.where(has_sensitive, t_peak - dtype(cfg.denaturation_temp_c), dtype(0.0))
                        np.maximum(max_thermal_excess_c, t_exc, out=max_thermal_excess_c)
                        denatured |= t_exc > cmp_eps

                _evaporate_well_np(w_i, t_eff, dur_s, z_turb, False)

    final_clock_s = clock_s + max(0.0, float(cfg.extra_open_dwell_s))
    if dt_step > 0.0 or cfg.extra_open_dwell_s > 0.0:
        for w_i in range(n_act):
            dt_rem = final_clock_s - well_last_clock_s[w_i]
            if dt_rem > 0.0 and well_has_liquid[w_i]:
                _evaporate_well_np(w_i, well_temp_c[w_i], dt_rem, None, well_at_ambient[w_i])
            well_last_clock_s[w_i] = final_clock_s

    max_rel_conc_drift_world = np.zeros(m, dtype=dtype)
    per_well_max_rel_conc_err: dict[str, float] = {}
    n_eval_sol = len(plan.eval_solute_indices)
    for ew_pos, a_idx in enumerate(plan.eval_plate_active_indices):
        w_name = plan.active_well_names[a_idx]
        wv = well_vol[a_idx]
        w_max_err = 0.0
        if n_eval_sol > 0:
            np.maximum(wv, dtype(1e-30), out=tmp_m2)
            has_v = wv > VOL_EPS
            for s_pos, r_idx in enumerate(plan.eval_solute_indices):
                nc = plan.nominal_eval_concs[ew_pos][s_pos]
                if nc > VOL_EPS:
                    np.divide(well_amounts[a_idx, r_idx], tmp_m2, out=tmp_m1)
                    tmp_m1 *= has_v
                    tmp_m1 -= dtype(nc)
                    np.abs(tmp_m1, out=tmp_m1)
                    tmp_m1 *= dtype(1.0 / nc)
                    np.maximum(max_rel_conc_drift_world, tmp_m1, out=max_rel_conc_drift_world)
                    w_max_err = max(w_max_err, float(tmp_m1.max()))
        else:
            nv = plan.nominal_eval_vols[ew_pos]
            if nv > VOL_EPS:
                rel_v = np.abs(wv - dtype(nv)) * dtype(1.0 / nv)
                np.maximum(max_rel_conc_drift_world, rel_v, out=max_rel_conc_drift_world)
                w_max_err = max(w_max_err, float(rel_v.max()))
        per_well_max_rel_conc_err[w_name] = round(w_max_err, 6)

    conc_drifted = max_rel_conc_drift_world > dtype(cfg.conc_drift_threshold + cmp_eps)
    any_failed = starved | overflowed | conc_drifted | denatured

    wv_max_all = well_vol.max(axis=1)
    wv_min_all = well_vol.min(axis=1)
    wv_mean_all = well_vol.mean(axis=1)
    ev_mean_all = well_evap_loss.mean(axis=1) if any_volatile else None

    max_plate_vols: dict[str, float] = {}
    min_plate_vols: dict[str, float] = {}
    mean_plate_vols: dict[str, float] = {}
    mean_evap_loss_by_well: dict[str, float] = {}
    for a_idx, w_name in enumerate(plan.active_well_names):
        if plan.active_is_plate[a_idx] and (
            w_name in plan.nominal_plate_volumes or well_has_liquid[a_idx]
        ):
            w_max_f = float(wv_max_all[a_idx])
            if w_name in plan.nominal_plate_volumes or w_max_f > VOL_EPS:
                max_plate_vols[w_name] = round(w_max_f, 9)
                min_plate_vols[w_name] = round(float(wv_min_all[a_idx]), 9)
                mean_plate_vols[w_name] = round(float(wv_mean_all[a_idx]), 9)
        if ev_mean_all is not None and well_has_liquid[a_idx]:
            ev_mean = float(ev_mean_all[a_idx])
            if ev_mean > VOL_EPS:
                mean_evap_loss_by_well[w_name] = round(ev_mean, 9)

    out_tensors: dict[str, Any] = {}
    if return_world_tensors:
        n_full = len(plan.well_names)
        full_vol_mw = np.zeros((m, n_full), dtype=dtype)
        full_evap_mw = np.zeros((m, n_full), dtype=dtype)
        for a_idx, f_idx in enumerate(plan.active_to_full_well):
            full_vol_mw[:, f_idx] = well_vol[a_idx]
            full_evap_mw[:, f_idx] = well_evap_loss[a_idx]
        out_tensors["world_well_volumes"] = full_vol_mw
        out_tensors["world_well_evap_loss"] = full_evap_mw
        out_tensors["active_well_amounts"] = np.transpose(well_amounts, (2, 0, 1)).copy()

    return {
        "k_starvation": int(starved.sum()),
        "k_overflow": int(overflowed.sum()),
        "k_conc_drift": int(conc_drifted.sum()),
        "k_denaturation": int(denatured.sum()),
        "k_any_failure": int(any_failed.sum()),
        "max_shortfall_ul": max_shortfall_ul,
        "max_overflow_ul": max_overflow_ul,
        "max_rel_conc_drift": max_rel_conc_drift_world,
        "max_thermal_excess_c": max_thermal_excess_c,
        "total_evap_loss_per_world_ul": well_evap_loss.sum(axis=0),
        "max_plate_volumes": max_plate_vols,
        "min_plate_volumes": min_plate_vols,
        "mean_plate_volumes": mean_plate_vols,
        "mean_evap_loss_by_well": mean_evap_loss_by_well,
        "per_well_max_rel_conc_error": per_well_max_rel_conc_err,
        **out_tensors,
    }


# ---------------------------------------------------------------------------
# Vectorized PyTorch (`CPU` / `CUDA`) Kernel (`[N_active, M]` -> `[M, N_wells]`)
# ---------------------------------------------------------------------------


def _run_kernel_torch(
    plan: CompiledProtocolPlan,
    n_worlds: int,
    cfg: MonteCarloPhysicsConfig,
    seed: int,
    device_str: str,
    dtype_str: str,
    return_world_tensors: bool,
    external_normals: Any | None = None,
) -> dict[str, Any]:
    if _torch is None:  # pragma: no cover
        raise RuntimeError("PyTorch is required for backend='torch'")

    torch = _torch
    device = torch.device(device_str)
    dtype = torch.float32 if dtype_str == "float32" else torch.float64
    cmp_eps = 1e-4 if dtype == torch.float32 else VOL_EPS

    n_act = len(plan.active_well_names)
    n_reag = len(plan.reagent_names)
    n_mounts = plan.num_mounts
    n_noz = 8 if plan.uses_8ch else 1
    m = int(n_worlds)

    n_world_globals = n_mounts * n_noz + n_act + 3
    total_draws = n_world_globals + plan.total_rand_slots

    with torch.inference_mode():
        if external_normals is not None:
            all_z = torch.as_tensor(external_normals, dtype=dtype, device=device)
            assert tuple(all_z.shape) == (total_draws, m)
        else:
            gen = torch.Generator(device=device)
            gen.manual_seed(int(seed))
            all_z = torch.randn((total_draws, m), generator=gen, dtype=dtype, device=device)

        g_cur = 0
        sys_z = all_z[g_cur : g_cur + n_mounts * n_noz].reshape(n_mounts, n_noz, m)
        g_cur += n_mounts * n_noz
        sys_bias = float(cfg.systematic_bias_shift) + float(cfg.systematic_cv) * sys_z

        dead_z = all_z[g_cur : g_cur + n_act]
        g_cur += n_act
        dead_means = []
        dead_stds = []
        for w_i in range(n_act):
            dm, ds = _resolve_nominal_dead_vol_and_std(plan, w_i, cfg)
            dead_means.append(dm)
            dead_stds.append(ds)
        dead_m_t = torch.tensor(dead_means, dtype=dtype, device=device).unsqueeze(1)
        dead_s_t = torch.tensor(dead_stds, dtype=dtype, device=device).unsqueeze(1)
        dead_vol = torch.clamp_min(dead_m_t + dead_s_t * dead_z, 0.0)

        evap_world_mult = (
            torch.exp(float(cfg.evap_rate_cv) * all_z[g_cur])
            if cfg.evap_rate_cv > 0.0
            else torch.ones(m, dtype=dtype, device=device)
        )
        g_cur += 1
        amb_temp = (
            float(cfg.ambient_temp_c) + float(cfg.ambient_temp_sigma_c) * all_z[g_cur]
            if cfg.ambient_temp_sigma_c > 0.0
            else torch.full((m,), float(cfg.ambient_temp_c), dtype=dtype, device=device)
        )
        g_cur += 1
        peltier_rate = (
            torch.clamp_min(
                float(cfg.peltier_ramp_rate_c_per_s) * (1.0 + float(cfg.peltier_ramp_cv) * all_z[g_cur]),
                0.1,
            )
            if cfg.peltier_ramp_cv > 0.0
            else torch.full((m,), max(0.1, float(cfg.peltier_ramp_rate_c_per_s)), dtype=dtype, device=device)
        )
        g_cur += 1
        step_z = all_z[g_cur:]

        carry_on = cfg.meniscus_carryover_mean_ul > 0.0
        stroke_slots = list(plan.stroke_slots)
        pre_v_req: dict[int, Any] = {}
        if stroke_slots:
            s_idx_t = torch.tensor(stroke_slots, dtype=torch.long, device=device)
            s_vols_t = torch.tensor(plan.stroke_vols, dtype=dtype, device=device).unsqueeze(1)
            s_cvs_t = torch.tensor(
                [stroke_random_cv(v, cfg) for v in plan.stroke_vols], dtype=dtype, device=device
            ).unsqueeze(1)
            s_bias_t = sys_bias[list(plan.stroke_mounts), list(plan.stroke_nozzles)]
            batch_v_req = torch.clamp_min(
                s_vols_t * (1.0 + s_bias_t + s_cvs_t * step_z.index_select(0, s_idx_t)),
                0.0,
            )
            for idx_s, sl in enumerate(stroke_slots):
                pre_v_req[sl] = batch_v_req[idx_s]

        pre_film_draws: dict[int, Any] = {}
        if carry_on and plan.film_slots:
            film_slots = list(plan.film_slots)
            if cfg.meniscus_carryover_cv > 0.0:
                f_idx_t = torch.tensor(film_slots, dtype=torch.long, device=device)
                batch_films = float(cfg.meniscus_carryover_mean_ul) * torch.exp(
                    float(cfg.meniscus_carryover_cv) * step_z.index_select(0, f_idx_t)
                )
                for idx_f, sl in enumerate(film_slots):
                    pre_film_draws[sl] = batch_films[idx_f]
            else:
                const_film = torch.full((m,), float(cfg.meniscus_carryover_mean_ul), dtype=dtype, device=device)
                for sl in film_slots:
                    pre_film_draws[sl] = const_film

        p_amb_back_r = [0.0] * n_reag
        for r_i in range(n_reag):
            if plan.reagent_has_antoine[r_i] and plan.reagent_rh_coupled[r_i] and cfg.relative_humidity > 0.0:
                p_amb_sat = 10.0 ** (
                    plan.reagent_antoine_a[r_i]
                    - plan.reagent_antoine_b[r_i] / (plan.reagent_antoine_c[r_i] + max(cfg.ambient_temp_c, -200.0))
                )
                p_amb_back_r[r_i] = cfg.relative_humidity * p_amb_sat

        r_car_indices = [i for i, f in enumerate(plan.reagent_is_carrier) if f]
        r_sol_indices = [i for i, f in enumerate(plan.reagent_is_solute) if f]
        r_has_ant = plan.reagent_has_antoine
        any_volatile = any(r_has_ant) or any(c > 0.0 for c in plan.reagent_linear_evap_coeff)
        inv_molar_vol = tuple(1.0 / mv for mv in plan.reagent_molar_vol)

        amb_antoine_rate_rm = torch.zeros((n_reag, m), dtype=dtype, device=device)
        amb_linear_therm_mult = (1.0 + torch.clamp_min(amb_temp - 20.0, 0.0) / 18.0) * evap_world_mult
        if any_volatile and cfg.evap_model == "antoine":
            tk_amb = torch.clamp_min(amb_temp + 273.15, 200.0)
            for r_i in range(n_reag):
                if r_has_ant[r_i]:
                    t_safe = torch.clamp_min(amb_temp, -plan.reagent_antoine_c[r_i] + 1.0)
                    p_sat = torch.pow(
                        10.0,
                        plan.reagent_antoine_a[r_i]
                        - plan.reagent_antoine_b[r_i] / (plan.reagent_antoine_c[r_i] + t_safe),
                    )
                    dp = torch.clamp_min(p_sat - p_amb_back_r[r_i], 0.0)
                    scale_r = float(
                        cfg.antoine_mass_transfer_k * plan.reagent_activity[r_i] * plan.reagent_molar_vol[r_i]
                    )
                    amb_antoine_rate_rm[r_i] = scale_r * (dp / tk_amb) * evap_world_mult

        init_v_t = torch.tensor(plan.active_init_vol, dtype=dtype, device=device).unsqueeze(1)
        well_vol = init_v_t.expand(n_act, m).clone()
        init_amt_t = torch.tensor(plan.active_init_amounts, dtype=dtype, device=device).unsqueeze(2)
        well_amounts = init_amt_t.expand(n_act, n_reag, m).clone()
        well_temp_c = amb_temp.unsqueeze(0).expand(n_act, m).clone()
        for w_i in range(n_act):
            if plan.active_init_frozen[w_i]:
                well_temp_c[w_i].fill_(-20.0)
        well_evap_loss = torch.zeros((n_act, m), dtype=dtype, device=device)
        well_sealed = list(plan.active_init_sealed)
        well_frozen = list(plan.active_init_frozen)
        well_at_ambient = [not f for f in well_frozen]
        well_has_liquid = [v > VOL_EPS for v in plan.active_init_vol]
        well_last_clock_s = [0.0] * n_act

        pip_vol = torch.zeros((n_mounts, n_noz, m), dtype=dtype, device=device)
        pip_amounts = torch.zeros((n_mounts, n_noz, n_reag, m), dtype=dtype, device=device)
        tip_film_vol = torch.zeros((n_mounts, n_noz, m), dtype=dtype, device=device)
        tip_film_amounts = torch.zeros((n_mounts, n_noz, n_reag, m), dtype=dtype, device=device)
        tip_has_film = [[False] * n_noz for _ in range(n_mounts)]

        starved = torch.zeros(m, dtype=torch.bool, device=device)
        overflowed = torch.zeros(m, dtype=torch.bool, device=device)
        denatured = torch.zeros(m, dtype=torch.bool, device=device)
        max_shortfall_ul = torch.zeros(m, dtype=dtype, device=device)
        max_overflow_ul = torch.zeros(m, dtype=dtype, device=device)
        max_thermal_excess_c = torch.zeros(m, dtype=dtype, device=device)
        zero_t = torch.tensor(0.0, dtype=dtype, device=device)

        def _evaporate_well_th(
            w_i: int,
            temp_eff_m: Any,
            duration_s: float,
            step_turb_z: Any | None,
            is_ambient: bool,
        ) -> None:
            if (
                duration_s <= 0.0
                or not well_has_liquid[w_i]
                or well_sealed[w_i]
                or well_frozen[w_i]
                or not any_volatile
                or plan.active_roles[w_i] == _ROLE_WASTE
            ):
                return

            wv = well_vol[w_i]
            dur_min = float(duration_s / 60.0)

            if cfg.evap_model == "core_linear":
                w_sum = torch.zeros(m, dtype=dtype, device=device)
                num_sum = torch.zeros(m, dtype=dtype, device=device)
                for r_i in range(n_reag):
                    ec = plan.reagent_linear_evap_coeff[r_i]
                    if ec > 0.0:
                        amt_r = well_amounts[w_i, r_i]
                        w_sum = w_sum + amt_r
                        num_sum = num_sum + amt_r * ec
                eff_coeff = torch.where(w_sum > VOL_EPS, num_sum / torch.clamp_min(w_sum, 1e-30), zero_t)
                if is_ambient and step_turb_z is None:
                    raw_loss = eff_coeff * (dur_min * amb_linear_therm_mult)
                else:
                    turb = (
                        evap_world_mult * torch.exp(float(0.5 * cfg.evap_rate_cv) * step_turb_z)
                        if (step_turb_z is not None and cfg.evap_rate_cv > 0.0)
                        else evap_world_mult
                    )
                    therm_fac = 1.0 + torch.clamp_min(temp_eff_m - 20.0, 0.0) / 18.0
                    raw_loss = eff_coeff * dur_min * therm_fac * turb
                actual_loss = torch.minimum(wv, torch.clamp_min(raw_loss, 0.0))
                well_evap_loss[w_i].add_(actual_loss)
                c_total = (
                    well_amounts[w_i, r_car_indices].sum(dim=0)
                    if r_car_indices
                    else torch.zeros(m, dtype=dtype, device=device)
                )
                c_deduct = torch.minimum(actual_loss, c_total)
                frac_rem = torch.where(
                    c_total > VOL_EPS,
                    torch.clamp_min(1.0 - c_deduct / torch.clamp_min(c_total, 1e-30), 0.0),
                    zero_t,
                )
                for r_i in r_car_indices:
                    well_amounts[w_i, r_i].mul_(frac_rem)
                new_v = torch.clamp_min(wv - actual_loss, 0.0)
                empty_m = new_v <= cmp_eps
                new_v = torch.where(empty_m, zero_t, new_v)
                well_amounts[w_i] = torch.where(empty_m.unsqueeze(0), zero_t, well_amounts[w_i])
                well_vol[w_i] = new_v
                return

            if is_ambient and step_turb_z is None:
                if n_reag == 1:
                    if r_has_ant[0]:
                        amt_0 = well_amounts[w_i, 0]
                        loss_0 = torch.minimum(amt_0, amb_antoine_rate_rm[0] * dur_min)
                        amt_0.sub_(loss_0).clamp_min_(0.0)
                        well_evap_loss[w_i].add_(loss_0)
                        well_vol[w_i] = amt_0
                    return

                moles_by_r = [well_amounts[w_i, r_i] * inv_molar_vol[r_i] for r_i in range(n_reag)]
                total_moles = moles_by_r[0]
                for r_i in range(1, n_reag):
                    total_moles = total_moles + moles_by_r[r_i]
                safe_moles = torch.clamp_min(total_moles, 1e-30)
                has_moles = total_moles > 1e-30
                for r_i in range(n_reag):
                    if not r_has_ant[r_i]:
                        continue
                    amt_r = well_amounts[w_i, r_i]
                    x_r = torch.where(has_moles, moles_by_r[r_i] / safe_moles, zero_t)
                    loss_r = torch.minimum(amt_r, x_r * amb_antoine_rate_rm[r_i] * dur_min)
                    amt_r.sub_(loss_r).clamp_min_(0.0)
                    well_evap_loss[w_i].add_(loss_r)
                well_vol[w_i] = well_amounts[w_i].sum(dim=0)
                return

            turb = (
                evap_world_mult * torch.exp(float(0.5 * cfg.evap_rate_cv) * step_turb_z)
                if (step_turb_z is not None and cfg.evap_rate_cv > 0.0)
                else evap_world_mult
            )
            moles_by_r = [well_amounts[w_i, r_i] * inv_molar_vol[r_i] for r_i in range(n_reag)]
            total_moles = moles_by_r[0]
            for r_i in range(1, n_reag):
                total_moles = total_moles + moles_by_r[r_i]
            tk = torch.clamp_min(temp_eff_m + 273.15, 200.0)
            safe_moles = torch.clamp_min(total_moles, 1e-30)
            has_moles = total_moles > 1e-30
            for r_i in range(n_reag):
                if not r_has_ant[r_i]:
                    continue
                amt_r = well_amounts[w_i, r_i]
                x_r = torch.where(has_moles, moles_by_r[r_i] / safe_moles, zero_t)
                t_safe = torch.clamp_min(temp_eff_m, -plan.reagent_antoine_c[r_i] + 1.0)
                p_sat = torch.pow(
                    10.0,
                    plan.reagent_antoine_a[r_i]
                    - plan.reagent_antoine_b[r_i] / (plan.reagent_antoine_c[r_i] + t_safe),
                )
                dp = torch.clamp_min(p_sat - p_amb_back_r[r_i], 0.0)
                scale_r = float(cfg.antoine_mass_transfer_k * plan.reagent_activity[r_i] * plan.reagent_molar_vol[r_i])
                rate_r = scale_r * x_r * (dp / tk) * turb
                loss_r = torch.minimum(amt_r, torch.clamp_min(rate_r * dur_min, 0.0))
                amt_r.sub_(loss_r).clamp_min_(0.0)
                well_evap_loss[w_i].add_(loss_r)
            well_vol[w_i] = well_amounts[w_i].sum(dim=0)

        def _sync_ambient_dwell_th(w_i: int, now_s: float, force: bool = False) -> None:
            if cfg.open_dwell_s_per_step <= 0.0:
                return
            dt_s = now_s - well_last_clock_s[w_i]
            if dt_s >= 15.0 or (force and dt_s > 0.0):
                if well_has_liquid[w_i]:
                    _evaporate_well_th(w_i, well_temp_c[w_i], dt_s, None, well_at_ambient[w_i])
                well_last_clock_s[w_i] = now_s
            elif not well_has_liquid[w_i] and dt_s > 0.0:
                well_last_clock_s[w_i] = now_s

        def _wash_in_film_th(m_idx: int, nz_idx: int, w_i: int) -> None:
            if tip_has_film[m_idx][nz_idx] and plan.active_roles[w_i] != _ROLE_WASTE:
                well_vol[w_i].add_(tip_film_vol[m_idx, nz_idx])
                well_amounts[w_i].add_(tip_film_amounts[m_idx, nz_idx])
                tip_film_vol[m_idx, nz_idx].zero_()
                tip_film_amounts[m_idx, nz_idx].zero_()
                tip_has_film[m_idx][nz_idx] = False
                well_has_liquid[w_i] = True

        def _adhere_film_th(m_idx: int, nz_idx: int, w_i: int, rand_slot: int) -> None:
            if not carry_on or not well_has_liquid[w_i] or plan.active_roles[w_i] == _ROLE_WASTE:
                return
            wv = well_vol[w_i]
            v_film = torch.minimum(pre_film_draws[rand_slot], 0.05 * wv)
            frac_f = torch.where(wv > VOL_EPS, v_film / torch.clamp_min(wv, 1e-30), zero_t)
            f_moved = well_amounts[w_i] * frac_f.unsqueeze(0)
            well_amounts[w_i].sub_(f_moved).clamp_min_(0.0)
            wv.sub_(v_film).clamp_min_(0.0)
            tip_film_vol[m_idx, nz_idx] = v_film
            tip_film_amounts[m_idx, nz_idx] = f_moved
            tip_has_film[m_idx][nz_idx] = True

        clock_s = 0.0
        dt_step = float(cfg.open_dwell_s_per_step)

        for ins in plan.instructions:
            clock_s += dt_step
            opc = ins.opcode

            if opc == _OP_PICK_TIP:
                c_lim = 8 if ins.channels == 8 else 1
                pip_vol[ins.mount_idx, :c_lim].zero_()
                pip_amounts[ins.mount_idx, :c_lim].zero_()
                tip_film_vol[ins.mount_idx, :c_lim].zero_()
                tip_film_amounts[ins.mount_idx, :c_lim].zero_()
                for k in range(c_lim):
                    tip_has_film[ins.mount_idx][k] = False

            elif opc == _OP_DROP_TIP:
                pip_vol[ins.mount_idx].zero_()
                pip_amounts[ins.mount_idx].zero_()
                tip_film_vol[ins.mount_idx].zero_()
                tip_film_amounts[ins.mount_idx].zero_()
                for k in range(n_noz):
                    tip_has_film[ins.mount_idx][k] = False

            elif opc == _OP_ASPIRATE_1:
                w_i = ins.well_idx
                m_i = ins.mount_idx
                _sync_ambient_dwell_th(w_i, clock_s)
                v_req = pre_v_req[ins.rand_slot_a]
                barrel_over = (pip_vol[m_i, 0] + v_req) - ins.pip_max
                torch.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                overflowed |= barrel_over > cmp_eps

                if carry_on:
                    _wash_in_film_th(m_i, 0, w_i)

                wv = well_vol[w_i]
                v_usable = torch.clamp_min(wv - dead_vol[w_i], 0.0)
                short = v_req - v_usable
                torch.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                starved |= short > cmp_eps

                v_cap = v_usable if cfg.dead_vol_stops_aspiration else wv
                take = torch.minimum(v_req, v_cap)
                frac = torch.where(wv > VOL_EPS, take / torch.clamp_min(wv, 1e-30), zero_t)
                moved = well_amounts[w_i] * frac.unsqueeze(0)
                well_amounts[w_i].sub_(moved).clamp_min_(0.0)
                pip_amounts[m_i, 0].add_(moved)
                wv.sub_(take).clamp_min_(0.0)
                pip_vol[m_i, 0].add_(take)

                if carry_on:
                    _adhere_film_th(m_i, 0, w_i, ins.rand_slot_b)

            elif opc == _OP_DISPENSE_1:
                w_i = ins.well_idx
                m_i = ins.mount_idx
                _sync_ambient_dwell_th(w_i, clock_s)
                pv = pip_vol[m_i, 0]
                if ins.full_blowout:
                    well_amounts[w_i].add_(pip_amounts[m_i, 0])
                    well_vol[w_i].add_(pv)
                    pip_vol[m_i, 0].zero_()
                    pip_amounts[m_i, 0].zero_()
                else:
                    v_req = pre_v_req[ins.rand_slot_a]
                    d_short = v_req - pv
                    torch.maximum(max_shortfall_ul, d_short, out=max_shortfall_ul)
                    starved |= d_short > cmp_eps

                    give = torch.minimum(v_req, pv)
                    frac = torch.where(pv > VOL_EPS, give / torch.clamp_min(pv, 1e-30), zero_t)
                    moved = pip_amounts[m_i, 0] * frac.unsqueeze(0)
                    new_pv = torch.clamp_min(pv - give, 0.0)
                    keep_p = new_pv > cmp_eps
                    pip_vol[m_i, 0] = new_pv * keep_p
                    pip_amounts[m_i, 0].sub_(moved).clamp_min_(0.0).mul_(keep_p.unsqueeze(0))
                    well_amounts[w_i].add_(moved)
                    well_vol[w_i].add_(give)
                well_has_liquid[w_i] = True

                if carry_on and not ins.air_dispense and plan.active_roles[w_i] != _ROLE_WASTE:
                    _wash_in_film_th(m_i, 0, w_i)
                    _adhere_film_th(m_i, 0, w_i, ins.rand_slot_b)

                w_over = well_vol[w_i] - plan.active_well_max[w_i]
                torch.maximum(max_overflow_ul, w_over, out=max_overflow_ul)
                overflowed |= w_over > cmp_eps

            elif opc == _OP_MIX_1:
                w_i = ins.well_idx
                m_i = ins.mount_idx
                _sync_ambient_dwell_th(w_i, clock_s)
                v_req = pre_v_req[ins.rand_slot_a]
                barrel_over = (pip_vol[m_i, 0] + v_req) - ins.pip_max
                torch.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                overflowed |= barrel_over > cmp_eps

                v_usable = torch.clamp_min(well_vol[w_i] - dead_vol[w_i], 0.0)
                short = v_req - v_usable
                torch.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                starved |= short > cmp_eps

                if carry_on and plan.active_roles[w_i] != _ROLE_WASTE:
                    _wash_in_film_th(m_i, 0, w_i)
                    _adhere_film_th(m_i, 0, w_i, ins.rand_slot_b)

            elif opc in (_OP_ASPIRATE_8_TROUGH, _OP_DISPENSE_8_TROUGH, _OP_MIX_8_TROUGH):
                w_i = ins.well_idx
                m_i = ins.mount_idx
                _sync_ambient_dwell_th(w_i, clock_s)
                cv_s = stroke_random_cv(ins.vol, cfg)
                z_8 = step_z[ins.rand_slot_a : ins.rand_slot_a + 8]
                v_req_8 = torch.clamp_min(ins.vol * (1.0 + sys_bias[m_i, :8] + cv_s * z_8), 0.0)

                if opc == _OP_ASPIRATE_8_TROUGH:
                    barrel_over = (pip_vol[m_i, :8] + v_req_8).amax(dim=0) - ins.pip_max
                    torch.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                    overflowed |= barrel_over > cmp_eps

                    wv = well_vol[w_i]
                    v_usable = torch.clamp_min(wv - dead_vol[w_i], 0.0)
                    req_tot = v_req_8.sum(dim=0)
                    short = req_tot - v_usable
                    torch.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                    starved |= short > cmp_eps

                    v_cap = v_usable if cfg.dead_vol_stops_aspiration else wv
                    take_tot = torch.minimum(req_tot, v_cap)
                    share_8 = torch.where(
                        req_tot.unsqueeze(0) > VOL_EPS,
                        v_req_8 / torch.clamp_min(req_tot.unsqueeze(0), 1e-30),
                        torch.full_like(v_req_8, 0.125),
                    )
                    take_8 = share_8 * take_tot.unsqueeze(0)
                    frac = torch.where(wv > VOL_EPS, take_tot / torch.clamp_min(wv, 1e-30), zero_t)
                    moved_tot = well_amounts[w_i] * frac.unsqueeze(0)
                    well_amounts[w_i].sub_(moved_tot).clamp_min_(0.0)
                    pip_amounts[m_i, :8].add_(share_8.unsqueeze(1) * moved_tot.unsqueeze(0))
                    wv.sub_(take_tot).clamp_min_(0.0)
                    pip_vol[m_i, :8].add_(take_8)

                elif opc == _OP_DISPENSE_8_TROUGH:
                    pv_8 = pip_vol[m_i, :8]
                    if ins.full_blowout:
                        well_amounts[w_i].add_(pip_amounts[m_i, :8].sum(dim=0))
                        well_vol[w_i].add_(pv_8.sum(dim=0))
                        pip_vol[m_i, :8].zero_()
                        pip_amounts[m_i, :8].zero_()
                    else:
                        d_short = (v_req_8 - pv_8).amax(dim=0)
                        torch.maximum(max_shortfall_ul, d_short, out=max_shortfall_ul)
                        starved |= d_short > cmp_eps

                        give_8 = torch.minimum(v_req_8, pv_8)
                        frac_8 = torch.where(pv_8 > VOL_EPS, give_8 / torch.clamp_min(pv_8, 1e-30), zero_t)
                        moved_8 = pip_amounts[m_i, :8] * frac_8.unsqueeze(1)
                        new_pv8 = torch.clamp_min(pv_8 - give_8, 0.0)
                        empty_p8 = new_pv8 <= cmp_eps
                        new_pv8 = torch.where(empty_p8, zero_t, new_pv8)
                        pip_amounts[m_i, :8] = torch.where(
                            empty_p8.unsqueeze(1),
                            zero_t,
                            torch.clamp_min(pip_amounts[m_i, :8] - moved_8, 0.0),
                        )
                        pip_vol[m_i, :8] = new_pv8
                        well_amounts[w_i].add_(moved_8.sum(dim=0))
                        well_vol[w_i].add_(give_8.sum(dim=0))
                    well_has_liquid[w_i] = True
                    w_over = well_vol[w_i] - plan.active_well_max[w_i]
                    torch.maximum(max_overflow_ul, w_over, out=max_overflow_ul)
                    overflowed |= w_over > cmp_eps

                else:
                    barrel_over = (pip_vol[m_i, :8] + v_req_8).amax(dim=0) - ins.pip_max
                    torch.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                    overflowed |= barrel_over > cmp_eps
                    v_usable = torch.clamp_min(well_vol[w_i] - dead_vol[w_i], 0.0)
                    short = v_req_8.sum(dim=0) - v_usable
                    torch.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                    starved |= short > cmp_eps

            elif opc in (_OP_ASPIRATE_8_PLATE, _OP_DISPENSE_8_PLATE, _OP_MIX_8_PLATE):
                m_i = ins.mount_idx
                for k, w_i in enumerate(ins.well_group):
                    _sync_ambient_dwell_th(w_i, clock_s)
                    v_req = pre_v_req[ins.rand_slot_a + k]
                    if opc == _OP_ASPIRATE_8_PLATE:
                        barrel_over = (pip_vol[m_i, k] + v_req) - ins.pip_max
                        torch.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                        overflowed |= barrel_over > cmp_eps
                        if carry_on:
                            _wash_in_film_th(m_i, k, w_i)
                        wv = well_vol[w_i]
                        v_usable = torch.clamp_min(wv - dead_vol[w_i], 0.0)
                        short = v_req - v_usable
                        torch.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                        starved |= short > cmp_eps
                        v_cap = v_usable if cfg.dead_vol_stops_aspiration else wv
                        take = torch.minimum(v_req, v_cap)
                        frac = torch.where(wv > VOL_EPS, take / torch.clamp_min(wv, 1e-30), zero_t)
                        moved = well_amounts[w_i] * frac.unsqueeze(0)
                        well_amounts[w_i].sub_(moved).clamp_min_(0.0)
                        pip_amounts[m_i, k].add_(moved)
                        wv.sub_(take).clamp_min_(0.0)
                        pip_vol[m_i, k].add_(take)
                        if carry_on:
                            _adhere_film_th(m_i, k, w_i, ins.rand_slot_b + k)
                    elif opc == _OP_DISPENSE_8_PLATE:
                        pv = pip_vol[m_i, k]
                        if ins.full_blowout:
                            well_amounts[w_i].add_(pip_amounts[m_i, k])
                            well_vol[w_i].add_(pv)
                            pip_vol[m_i, k].zero_()
                            pip_amounts[m_i, k].zero_()
                        else:
                            d_short = v_req - pv
                            torch.maximum(max_shortfall_ul, d_short, out=max_shortfall_ul)
                            starved |= d_short > cmp_eps
                            give = torch.minimum(v_req, pv)
                            frac = torch.where(pv > VOL_EPS, give / torch.clamp_min(pv, 1e-30), zero_t)
                            moved = pip_amounts[m_i, k] * frac.unsqueeze(0)
                            new_pv = torch.clamp_min(pv - give, 0.0)
                            empty_p = new_pv <= cmp_eps
                            new_pv = torch.where(empty_p, zero_t, new_pv)
                            pip_amounts[m_i, k] = torch.where(
                                empty_p.unsqueeze(0),
                                zero_t,
                                torch.clamp_min(pip_amounts[m_i, k] - moved, 0.0),
                            )
                            pip_vol[m_i, k] = new_pv
                            well_amounts[w_i].add_(moved)
                            well_vol[w_i].add_(give)
                        well_has_liquid[w_i] = True
                        if carry_on and not ins.air_dispense:
                            _wash_in_film_th(m_i, k, w_i)
                            _adhere_film_th(m_i, k, w_i, ins.rand_slot_b + k)
                        w_over = well_vol[w_i] - plan.active_well_max[w_i]
                        torch.maximum(max_overflow_ul, w_over, out=max_overflow_ul)
                        overflowed |= w_over > cmp_eps
                    else:
                        barrel_over = (pip_vol[m_i, k] + v_req) - ins.pip_max
                        torch.maximum(max_overflow_ul, barrel_over, out=max_overflow_ul)
                        overflowed |= barrel_over > cmp_eps
                        v_usable = torch.clamp_min(well_vol[w_i] - dead_vol[w_i], 0.0)
                        short = v_req - v_usable
                        torch.maximum(max_shortfall_ul, short, out=max_shortfall_ul)
                        starved |= short > cmp_eps
                        if carry_on:
                            _wash_in_film_th(m_i, k, w_i)
                            _adhere_film_th(m_i, k, w_i, ins.rand_slot_b + k)

            elif opc == _OP_SEAL:
                for w_i in ins.well_group:
                    _sync_ambient_dwell_th(w_i, clock_s, force=True)
                    well_sealed[w_i] = True

            elif opc == _OP_THAW:
                for w_i in ins.well_group:
                    well_frozen[w_i] = False
                    well_at_ambient[w_i] = False
                    well_temp_c[w_i].fill_(4.0)
                    well_last_clock_s[w_i] = clock_s

            elif opc == _OP_INCUBATE:
                t_set = float(ins.temp_c)
                dur_s = float(ins.duration_s)
                z_over = step_z[ins.rand_slot_a]
                z_turb = step_z[ins.rand_slot_b]
                for w_i in ins.well_group:
                    _sync_ambient_dwell_th(w_i, clock_s, force=True)
                clock_s += dur_s
                for w_i in ins.well_group:
                    well_last_clock_s[w_i] = clock_s
                    if well_frozen[w_i]:
                        continue
                    well_at_ambient[w_i] = False
                    if not well_has_liquid[w_i]:
                        well_temp_c[w_i].fill_(t_set)
                        continue
                    t0 = well_temp_c[w_i]
                    wv = well_vol[w_i]
                    if cfg.liquid_thermal_tau_s <= 0.0 and cfg.peltier_ramp_rate_c_per_s >= 1e8:
                        t_eff = torch.full((m,), t_set, dtype=dtype, device=device)
                        t_end = t_eff
                    else:
                        t_ramp = torch.abs(t_set - t0) / peltier_rate
                        tau_liq = float(cfg.liquid_thermal_tau_s) * (1.0 + wv / 100.0)
                        tau_eff = torch.clamp_min(tau_liq + 0.5 * t_ramp, 1e-6)
                        u = dur_s / tau_eff
                        exp_u = torch.exp(-torch.clamp_max(u, 60.0))
                        one_t = torch.tensor(1.0, dtype=dtype, device=device)
                        mean_relax = torch.where(u > 1e-5, (1.0 - exp_u) / u, one_t)
                        t_eff = t_set + (t0 - t_set) * mean_relax
                        t_end = t_set + (t0 - t_set) * exp_u

                    heating_delta = torch.clamp_min(t_set - t0, 0.0)
                    overshoot = torch.where(
                        t_set > t0,
                        torch.clamp_min(
                            float(cfg.peltier_overshoot_frac) * heating_delta
                            + float(cfg.peltier_overshoot_sigma_c) * z_over,
                            0.0,
                        ),
                        zero_t,
                    )
                    reach_frac = (
                        1.0
                        if (cfg.liquid_thermal_tau_s <= 0.0 and cfg.peltier_ramp_rate_c_per_s >= 1e8)
                        else torch.where(
                            t_set > t0,
                            (t_end - t0) / torch.clamp_min(heating_delta, 1e-6),
                            torch.tensor(1.0, dtype=dtype, device=device),
                        )
                    )
                    t_peak = torch.maximum(t0, t_end + reach_frac * overshoot)
                    well_temp_c[w_i] = t_end

                    if well_has_liquid[w_i]:
                        sol_mass = (
                            well_amounts[w_i, r_sol_indices].sum(dim=0)
                            if r_sol_indices
                            else wv
                        )
                        has_sensitive = sol_mass > VOL_EPS
                        t_exc = torch.where(has_sensitive, t_peak - float(cfg.denaturation_temp_c), zero_t)
                        torch.maximum(max_thermal_excess_c, t_exc, out=max_thermal_excess_c)
                        denatured |= t_exc > cmp_eps

                    _evaporate_well_th(w_i, t_eff, dur_s, z_turb, False)

        final_clock_s = clock_s + max(0.0, float(cfg.extra_open_dwell_s))
        if dt_step > 0.0 or cfg.extra_open_dwell_s > 0.0:
            for w_i in range(n_act):
                dt_rem = final_clock_s - well_last_clock_s[w_i]
                if dt_rem > 0.0 and well_has_liquid[w_i]:
                    _evaporate_well_th(w_i, well_temp_c[w_i], dt_rem, None, well_at_ambient[w_i])
                well_last_clock_s[w_i] = final_clock_s

        max_rel_conc_drift_world = torch.zeros(m, dtype=dtype, device=device)
        per_well_max_rel_conc_err: dict[str, float] = {}
        n_eval_sol = len(plan.eval_solute_indices)
        for ew_pos, a_idx in enumerate(plan.eval_plate_active_indices):
            w_name = plan.active_well_names[a_idx]
            wv = well_vol[a_idx]
            w_max_err_t = torch.tensor(0.0, dtype=dtype, device=device)
            if n_eval_sol > 0:
                safe_wv = torch.clamp_min(wv, 1e-30)
                has_v = wv > VOL_EPS
                for s_pos, r_idx in enumerate(plan.eval_solute_indices):
                    nc = plan.nominal_eval_concs[ew_pos][s_pos]
                    if nc > VOL_EPS:
                        c_m = torch.where(has_v, well_amounts[a_idx, r_idx] / safe_wv, zero_t)
                        rel_e = torch.abs(c_m - nc) * (1.0 / nc)
                        torch.maximum(max_rel_conc_drift_world, rel_e, out=max_rel_conc_drift_world)
                        w_max_err_t = torch.maximum(w_max_err_t, rel_e.amax())
            else:
                nv = plan.nominal_eval_vols[ew_pos]
                if nv > VOL_EPS:
                    rel_v = torch.abs(wv - nv) * (1.0 / nv)
                    torch.maximum(max_rel_conc_drift_world, rel_v, out=max_rel_conc_drift_world)
                    w_max_err_t = torch.maximum(w_max_err_t, rel_v.amax())
            per_well_max_rel_conc_err[w_name] = round(float(w_max_err_t.item()), 6)

        conc_drifted = max_rel_conc_drift_world > (cfg.conc_drift_threshold + cmp_eps)
        any_failed = starved | overflowed | conc_drifted | denatured

        well_vol_cpu = well_vol.detach().cpu()
        well_evap_cpu = well_evap_loss.detach().cpu()
        wv_max_list = well_vol_cpu.amax(dim=1).tolist()
        wv_min_list = well_vol_cpu.amin(dim=1).tolist()
        wv_mean_list = well_vol_cpu.mean(dim=1).tolist()
        ev_mean_list = well_evap_cpu.mean(dim=1).tolist() if any_volatile else None
        counts_cpu = torch.stack([starved, overflowed, conc_drifted, denatured, any_failed]).sum(dim=1).cpu().tolist()

        max_plate_vols: dict[str, float] = {}
        min_plate_vols: dict[str, float] = {}
        mean_plate_vols: dict[str, float] = {}
        mean_evap_loss_by_well: dict[str, float] = {}
        for a_idx, w_name in enumerate(plan.active_well_names):
            if plan.active_is_plate[a_idx] and (
                w_name in plan.nominal_plate_volumes or well_has_liquid[a_idx]
            ):
                w_max_v = float(wv_max_list[a_idx])
                if w_name in plan.nominal_plate_volumes or w_max_v > VOL_EPS:
                    max_plate_vols[w_name] = round(w_max_v, 9)
                    min_plate_vols[w_name] = round(float(wv_min_list[a_idx]), 9)
                    mean_plate_vols[w_name] = round(float(wv_mean_list[a_idx]), 9)
            if ev_mean_list is not None and well_has_liquid[a_idx]:
                ev_mean = float(ev_mean_list[a_idx])
                if ev_mean > VOL_EPS:
                    mean_evap_loss_by_well[w_name] = round(ev_mean, 9)

        out_tensors: dict[str, Any] = {}
        if return_world_tensors:
            n_full = len(plan.well_names)
            full_vol_mw = torch.zeros((m, n_full), dtype=dtype, device=device)
            full_evap_mw = torch.zeros((m, n_full), dtype=dtype, device=device)
            idx_t = torch.tensor(plan.active_to_full_well, dtype=torch.long, device=device)
            full_vol_mw.index_copy_(1, idx_t, well_vol.transpose(0, 1))
            full_evap_mw.index_copy_(1, idx_t, well_evap_loss.transpose(0, 1))
            out_tensors["world_well_volumes"] = full_vol_mw
            out_tensors["world_well_evap_loss"] = full_evap_mw
            out_tensors["active_well_amounts"] = well_amounts.permute(2, 0, 1).contiguous()

        return {
            "k_starvation": int(counts_cpu[0]),
            "k_overflow": int(counts_cpu[1]),
            "k_conc_drift": int(counts_cpu[2]),
            "k_denaturation": int(counts_cpu[3]),
            "k_any_failure": int(counts_cpu[4]),
            "max_shortfall_ul": max_shortfall_ul.detach().cpu().numpy(),
            "max_overflow_ul": max_overflow_ul.detach().cpu().numpy(),
            "max_rel_conc_drift": max_rel_conc_drift_world.detach().cpu().numpy(),
            "max_thermal_excess_c": max_thermal_excess_c.detach().cpu().numpy(),
            "total_evap_loss_per_world_ul": well_evap_cpu.sum(dim=0).numpy(),
            "max_plate_volumes": max_plate_vols,
            "min_plate_volumes": min_plate_vols,
            "mean_plate_volumes": mean_plate_vols,
            "mean_evap_loss_by_well": mean_evap_loss_by_well,
            "per_well_max_rel_conc_error": per_well_max_rel_conc_err,
            **out_tensors,
        }


# ---------------------------------------------------------------------------
# Public High-Level Entrypoint: `rehearse_batched_monte_carlo`
# ---------------------------------------------------------------------------


def rehearse_batched_monte_carlo(
    steps_or_plan: Sequence[Mapping[str, Any]] | CompiledProtocolPlan,
    *,
    n_worlds: int = 1024,
    seed: int = 42,
    spec: DeckSpec = DEFAULT_DECK_SPEC,
    config: MonteCarloPhysicsConfig = DEFAULT_MC_PHYSICS_CONFIG,
    backend: Literal["auto", "numpy", "torch"] = "auto",
    device: str = "cpu",
    dtype: Literal["auto", "float32", "float64"] = "auto",
    return_world_tensors: bool = False,
    external_normals: Any | None = None,
) -> dict[str, Any]:
    """Run vectorized `[M, N_wells]` stochastic wet-lab physics rehearsal across `n_worlds`."""
    if n_worlds < 1:
        raise ValueError(f"n_worlds must be >= 1, got {n_worlds}")

    plan = (
        steps_or_plan
        if isinstance(steps_or_plan, CompiledProtocolPlan)
        else compile_protocol_plan(steps_or_plan, spec=spec)
    )

    dev_norm = str(device).strip().lower()
    if backend == "auto":
        if dev_norm.startswith("cuda") and _torch is not None:
            resolved_backend = "torch"
        elif _np is not None:
            resolved_backend = "numpy"
        elif _torch is not None:
            resolved_backend = "torch"
        else:  # pragma: no cover
            raise RuntimeError("Either numpy or torch must be installed for batched Monte Carlo")
    else:
        resolved_backend = backend

    if dtype == "auto":
        resolved_dtype = "float32" if dev_norm.startswith("cuda") else "float64"
    else:
        resolved_dtype = dtype

    if resolved_backend == "numpy":
        raw = _run_kernel_numpy(
            plan,
            n_worlds=n_worlds,
            cfg=config,
            seed=seed,
            dtype_str=resolved_dtype,
            return_world_tensors=return_world_tensors,
            external_normals=external_normals,
        )
        effective_device = "cpu"
    elif resolved_backend == "torch":
        raw = _run_kernel_torch(
            plan,
            n_worlds=n_worlds,
            cfg=config,
            seed=seed,
            device_str=device,
            dtype_str=resolved_dtype,
            return_world_tensors=return_world_tensors,
            external_normals=external_normals,
        )
        effective_device = str(device)
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'torch'")

    m = int(n_worlds)
    conf = float(config.confidence_level)
    cvar_a = float(config.cvar_alpha)

    counts = {
        "aspirate_starvation": raw["k_starvation"],
        "well_overflow": raw["k_overflow"],
        "concentration_drift": raw["k_conc_drift"],
        "thermal_denaturation": raw["k_denaturation"],
        "any_failure": raw["k_any_failure"],
    }
    probs = {k: v / float(m) for k, v in counts.items()}
    cp_ucb = {k: clopper_pearson_upper_bound(v, m, confidence=conf) for k, v in counts.items()}
    wilson_ucb = {k: wilson_upper_bound(v, m, confidence=conf) for k, v in counts.items()}

    cvar = {
        "shortfall_ul": round(compute_upper_cvar(raw["max_shortfall_ul"], alpha=cvar_a), 6),
        "overflow_ul": round(compute_upper_cvar(raw["max_overflow_ul"], alpha=cvar_a), 6),
        "rel_conc_drift": round(compute_upper_cvar(raw["max_rel_conc_drift"], alpha=cvar_a), 6),
        "thermal_excess_c": round(compute_upper_cvar(raw["max_thermal_excess_c"], alpha=cvar_a), 6),
        "total_evap_loss_ul": round(compute_upper_cvar(raw["total_evap_loss_per_world_ul"], alpha=cvar_a), 6),
    }

    mc_gate_ok = cp_ucb["any_failure"] <= float(config.max_allowed_failure_ucb)
    hardware_gate_approved = bool(plan.deterministic_approved) and mc_gate_ok

    result: dict[str, Any] = {
        "n_worlds": m,
        "n_wells": len(plan.well_names),
        "n_active_wells": len(plan.active_well_names),
        "seed": int(seed),
        "backend": resolved_backend,
        "device": effective_device,
        "dtype": resolved_dtype,
        "deterministic_approved": plan.deterministic_approved,
        "deterministic_violations": list(plan.deterministic_violations),
        "hardware_gate_approved": hardware_gate_approved,
        "confidence_level": conf,
        "cvar_alpha": cvar_a,
        "conc_drift_threshold": float(config.conc_drift_threshold),
        "failure_counts": counts,
        "failure_probabilities": probs,
        "clopper_pearson_ucb": cp_ucb,
        "wilson_ucb": wilson_ucb,
        "cvar": cvar,
        "mean_total_evap_loss_ul": round(float(raw["total_evap_loss_per_world_ul"].mean()), 6),
        "nominal_plate_volumes": dict(plan.nominal_plate_volumes),
        "mean_plate_volumes": raw["mean_plate_volumes"],
        "max_plate_volumes": raw["max_plate_volumes"],
        "min_plate_volumes": raw["min_plate_volumes"],
        "mean_evap_loss_by_well": raw["mean_evap_loss_by_well"],
        "max_rel_conc_error": raw["per_well_max_rel_conc_error"],
        "n_rollouts": m,
        "overfill_rate": probs["well_overflow"],
        "dead_volume_underflow_rate": probs["aspirate_starvation"],
        "well_names": plan.well_names,
    }
    if return_world_tensors:
        result["world_well_volumes"] = raw["world_well_volumes"]
        result["world_well_evap_loss"] = raw["world_well_evap_loss"]
        result["active_well_amounts"] = raw["active_well_amounts"]
        result["active_well_names"] = plan.active_well_names
        result["reagent_names"] = plan.reagent_names
    return result
