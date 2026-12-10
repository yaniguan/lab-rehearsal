"""Versioned pipetting noise profiles fitted from gravimetric dispense logs (issue #43).

The batched Monte Carlo engine (`batched_mc.py`) draws stroke volumes from a fixed prior:
+-1.5% channel systematic CV and a volume-dependent random CV (>= 2.0% below 5 uL). This module
lets that prior be replaced by a profile fitted from a weighed dispense log with rows
`(channel_id, commanded_uL, weighed_mg, seq)`:

* `generate_synthetic_gravimetric_log` writes a public synthetic fixture with *known* bias,
  channel spread, volume-dependent CV and lag-1 autocorrelation (no vendor logs involved),
* `fit_noise_profile` recovers those parameters from a set of calibration channels,
* `score_holdout_channels` scores held-out channels with 1-Wasserstein gates per commanded
  volume, against a mean-only baseline (point mass at the fitted mean) that should fail,
* `NoiseProfile.to_mc_config` maps a profile onto `MonteCarloPhysicsConfig` so the same
  1024-world suite can be replayed under the ISO 8655 fallback or a fitted profile.

Profiles carry `profile_id`, `version` and `source` so downstream deny records can cite which
noise profile produced a risk number. Swapping profiles is an explicit ablation; the engine
default (`DEFAULT_MC_PHYSICS_CONFIG`) is not changed.

The kernel consumes bias, channel spread and the two CV anchors. `lag1_rho` is fitted and
recorded in the profile but not yet consumed by the kernel (strokes are drawn independently).
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence

from .batched_mc import DEFAULT_MC_PHYSICS_CONFIG, MonteCarloPhysicsConfig

NOISE_PROFILE_SCHEMA_VERSION = "1.0.0"
WATER_DENSITY_MG_PER_UL = 0.9982  # water at 20 C
DEFAULT_GATE_REL_TOL = 0.35  # gate passes if W1 <= tol * empirical std of the held-out sample
LOG_FIELDS: tuple[str, ...] = ("channel_id", "commanded_uL", "weighed_mg", "seq")


@dataclass(frozen=True)
class NoiseProfile:
    """Pipetting noise profile in the parameterization used by `stroke_random_cv`."""

    profile_id: str
    version: str
    source: str
    bias: float  # mean relative delivery error (delivered / commanded - 1)
    channel_sd: float  # standard deviation of per-channel relative bias
    random_cv_high_vol: float
    random_cv_low_vol: float
    low_vol_threshold_ul: float = 5.0
    lag1_rho: float = 0.0
    n_channels: int = 0
    n_rows: int = 0

    def cv_at(self, vol_ul: float) -> float:
        v = max(float(vol_ul), 0.5)
        thr = max(float(self.low_vol_threshold_ul), 0.5)
        if v <= thr:
            return self.random_cv_low_vol * math.sqrt(thr / v)
        return self.random_cv_high_vol + (self.random_cv_low_vol - self.random_cv_high_vol) * (thr / v) ** 0.75

    def predictive_sd_ul(self, vol_ul: float) -> float:
        """SD of delivered volume for a channel drawn from the population at `vol_ul`."""
        return float(vol_ul) * math.sqrt(self.channel_sd**2 + self.cv_at(vol_ul) ** 2)

    def to_mc_config(self, base: MonteCarloPhysicsConfig = DEFAULT_MC_PHYSICS_CONFIG) -> MonteCarloPhysicsConfig:
        return replace(
            base,
            systematic_bias_shift=float(self.bias),
            systematic_cv=float(self.channel_sd),
            random_cv_high_vol=float(self.random_cv_high_vol),
            random_cv_low_vol=float(self.random_cv_low_vol),
            low_vol_threshold_ul=float(self.low_vol_threshold_ul),
        )

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["schema_version"] = NOISE_PROFILE_SCHEMA_VERSION
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NoiseProfile:
        keys = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in keys})


def iso8655_fallback_profile(cfg: MonteCarloPhysicsConfig = DEFAULT_MC_PHYSICS_CONFIG) -> NoiseProfile:
    """The engine's assumed prior expressed as a profile (the fallback when no log is available)."""
    return NoiseProfile(
        profile_id="iso8655_fallback",
        version="1",
        source="assumed prior: MonteCarloPhysicsConfig defaults (ISO 8655 +-1.5% systematic, >=2.0% CV below 5 uL)",
        bias=float(cfg.systematic_bias_shift),
        channel_sd=float(cfg.systematic_cv),
        random_cv_high_vol=float(cfg.random_cv_high_vol),
        random_cv_low_vol=float(cfg.random_cv_low_vol),
        low_vol_threshold_ul=float(cfg.low_vol_threshold_ul),
    )


# ---------------------------------------------------------------------------
# Synthetic public fixture
# ---------------------------------------------------------------------------

SYNTHETIC_TRUTH: dict[str, Any] = {
    "bias": 0.012,
    # Fixed per-channel offsets around `bias`; channels 1-4 and 5-8 have the same population mean.
    "channel_offsets": {1: -0.003, 2: -0.001, 3: 0.001, 4: 0.003, 5: -0.003, 6: -0.001, 7: 0.001, 8: 0.003},
    "random_cv_high_vol": 0.004,
    "random_cv_low_vol": 0.025,
    "low_vol_threshold_ul": 5.0,
    "lag1_rho": 0.3,
    "commanded_ul": (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0),
    "reps": 48,
    "density_mg_per_ul": WATER_DENSITY_MG_PER_UL,
}
CALIBRATE_CHANNELS: tuple[int, ...] = (1, 2, 3, 4)
HOLDOUT_CHANNELS: tuple[int, ...] = (5, 6, 7, 8)


def synthetic_truth_profile() -> NoiseProfile:
    offs = list(SYNTHETIC_TRUTH["channel_offsets"].values())
    mean = sum(offs) / len(offs)
    sd = math.sqrt(sum((o - mean) ** 2 for o in offs) / (len(offs) - 1))
    return NoiseProfile(
        profile_id="synthetic_truth",
        version="1",
        source="generating parameters of the synthetic gravimetric fixture",
        bias=SYNTHETIC_TRUTH["bias"],
        channel_sd=sd,
        random_cv_high_vol=SYNTHETIC_TRUTH["random_cv_high_vol"],
        random_cv_low_vol=SYNTHETIC_TRUTH["random_cv_low_vol"],
        low_vol_threshold_ul=SYNTHETIC_TRUTH["low_vol_threshold_ul"],
        lag1_rho=SYNTHETIC_TRUTH["lag1_rho"],
        n_channels=len(offs),
    )


def generate_synthetic_gravimetric_log(seed: int = 8655, truth: Mapping[str, Any] = SYNTHETIC_TRUTH) -> list[dict[str, Any]]:
    """Rows of a synthetic balance run: AR(1) stroke noise per (channel, commanded volume) block."""
    rng = random.Random(seed)
    rho = float(truth["lag1_rho"])
    innov_sd = math.sqrt(1.0 - rho * rho)
    rows: list[dict[str, Any]] = []
    for ch, off in sorted(truth["channel_offsets"].items()):
        seq = 0
        for vol in truth["commanded_ul"]:
            cv = _cv_from_truth(truth, vol)
            z = rng.gauss(0.0, 1.0)
            for _ in range(int(truth["reps"])):
                delivered = vol * (1.0 + truth["bias"] + off + cv * z)
                rows.append(
                    {
                        "channel_id": int(ch),
                        "commanded_uL": float(vol),
                        "weighed_mg": round(delivered * float(truth["density_mg_per_ul"]), 6),
                        "seq": seq,
                    }
                )
                seq += 1
                z = rho * z + innov_sd * rng.gauss(0.0, 1.0)
    return rows


def _cv_from_truth(truth: Mapping[str, Any], vol: float) -> float:
    return NoiseProfile(
        "t", "1", "", 0.0, 0.0, truth["random_cv_high_vol"], truth["random_cv_low_vol"], truth["low_vol_threshold_ul"]
    ).cv_at(vol)


def write_log_csv(rows: Iterable[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(LOG_FIELDS))
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in LOG_FIELDS})


def read_log_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return [
            {
                "channel_id": int(r["channel_id"]),
                "commanded_uL": float(r["commanded_uL"]),
                "weighed_mg": float(r["weighed_mg"]),
                "seq": int(r["seq"]),
            }
            for r in csv.DictReader(fh)
        ]


# ---------------------------------------------------------------------------
# Calibrator
# ---------------------------------------------------------------------------


def _blocks(rows: Iterable[Mapping[str, Any]], density: float) -> dict[tuple[int, float], list[float]]:
    """(channel, commanded) -> delivered uL in `seq` order."""
    tmp: dict[tuple[int, float], list[tuple[int, float]]] = {}
    for r in rows:
        key = (int(r["channel_id"]), float(r["commanded_uL"]))
        tmp.setdefault(key, []).append((int(r.get("seq", 0)), float(r["weighed_mg"]) / density))
    return {k: [v for _, v in sorted(vals)] for k, vals in tmp.items()}


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def _var(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def fit_noise_profile(
    rows: Iterable[Mapping[str, Any]],
    *,
    channels: Sequence[int] | None = None,
    density_mg_per_ul: float = WATER_DENSITY_MG_PER_UL,
    low_vol_threshold_ul: float = 5.0,
    profile_id: str = "fitted",
    source: str = "gravimetric log",
) -> NoiseProfile:
    """Fit bias, channel spread, volume-dependent CV and lag-1 autocorrelation."""
    rows = [r for r in rows if channels is None or int(r["channel_id"]) in set(channels)]
    if not rows:
        raise ValueError("no rows to fit")
    blocks = _blocks(rows, density_mg_per_ul)
    chans = sorted({c for c, _ in blocks})
    vols = sorted({v for _, v in blocks})

    # Relative error per stroke; bias is the grand mean, channel spread from channel means.
    rel = {k: [x / k[1] - 1.0 for x in xs] for k, xs in blocks.items()}
    chan_means = [_mean([e for (c, _), es in rel.items() if c == ch for e in es]) for ch in chans]
    bias = _mean(chan_means)

    # Within-block CV per commanded volume (pooled across channels). Pooled within-block variance
    # inflates under positive AR(1) autocorrelation only through the block mean; with >= 20 reps the
    # bias is small and is corrected by the (1 - 2 rho / n) factor below.
    lag_num = lag_den = 0.0
    for xs in rel.values():
        m = _mean(xs)
        d = [x - m for x in xs]
        lag_num += math.fsum(d[i] * d[i + 1] for i in range(len(d) - 1))
        lag_den += math.fsum(x * x for x in d)
    n_block = min(len(xs) for xs in rel.values())
    rho_raw = lag_num / lag_den if lag_den > 0 else 0.0
    rho = max(-0.99, min(0.99, rho_raw + (1.0 + 3.0 * rho_raw) / n_block))  # small-sample bias correction

    cv_by_vol: dict[float, float] = {}
    for v in vols:
        vs = [_var(xs) for (c, vv), xs in rel.items() if vv == v and len(xs) > 1]
        n = n_block
        # E[sample var] of an AR(1) block ~= sigma^2 (1 - 2 rho / (n (1 - rho))) for moderate rho.
        corr = 1.0 - 2.0 * rho / (n * (1.0 - rho)) if rho < 0.99 else 1.0
        cv_by_vol[v] = math.sqrt(max(_mean(vs) / max(corr, 1e-6), 0.0))

    # Least squares for (cv_high, cv_low): cv(v) is linear in both anchors.
    thr = max(float(low_vol_threshold_ul), 0.5)
    a11 = a12 = a22 = b1 = b2 = 0.0
    for v, cv in cv_by_vol.items():
        vv = max(v, 0.5)
        if vv <= thr:
            h, lo = 0.0, math.sqrt(thr / vv)
        else:
            w = (thr / vv) ** 0.75
            h, lo = 1.0 - w, w
        wt = 1.0 / max(cv, 1e-6) ** 2  # relative-error weighting
        a11 += wt * h * h
        a12 += wt * h * lo
        a22 += wt * lo * lo
        b1 += wt * h * cv
        b2 += wt * lo * cv
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-18:
        cv_high = cv_low = _mean(list(cv_by_vol.values()))
    else:
        cv_high = (b1 * a22 - b2 * a12) / det
        cv_low = (a11 * b2 - a12 * b1) / det

    channel_sd = math.sqrt(_var(chan_means)) if len(chan_means) > 1 else 0.0
    payload = json.dumps(sorted((k, round(sum(v), 9)) for k, v in blocks.items()), default=str)
    return NoiseProfile(
        profile_id=profile_id,
        version=hashlib.sha256(payload.encode()).hexdigest()[:12],
        source=source,
        bias=round(bias, 9),
        channel_sd=round(channel_sd, 9),
        random_cv_high_vol=round(max(cv_high, 0.0), 9),
        random_cv_low_vol=round(max(cv_low, 0.0), 9),
        low_vol_threshold_ul=float(low_vol_threshold_ul),
        lag1_rho=round(rho, 6),
        n_channels=len(chans),
        n_rows=len(rows),
    )


# ---------------------------------------------------------------------------
# Held-out 1-Wasserstein gates
# ---------------------------------------------------------------------------


def _norm_ppf(p: float) -> float:
    # Acklam's rational approximation (|rel err| < 1.2e-9).
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    if p < 0.02425:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > 1.0 - 0.02425:
        return -_norm_ppf(1.0 - p)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def wasserstein1_to_normal(sample: Sequence[float], mean: float, sd: float) -> float:
    """W1 between the empirical distribution of `sample` and N(mean, sd^2) (midpoint quantile rule)."""
    xs = sorted(sample)
    n = len(xs)
    if sd <= 0.0:
        return math.fsum(abs(x - mean) for x in xs) / n
    return math.fsum(abs(x - (mean + sd * _norm_ppf((i + 0.5) / n))) for i, x in enumerate(xs)) / n


def score_holdout_channels(
    rows: Iterable[Mapping[str, Any]],
    profile: NoiseProfile,
    *,
    channels: Sequence[int] = HOLDOUT_CHANNELS,
    density_mg_per_ul: float = WATER_DENSITY_MG_PER_UL,
    gate_rel_tol: float = DEFAULT_GATE_REL_TOL,
) -> dict[str, Any]:
    """One gate per commanded volume: pooled held-out deliveries vs the profile's predictive law.

    A gate passes when W1(empirical, predicted) <= `gate_rel_tol` * empirical SD. The mean-only
    baseline predicts a point mass at the profile mean, so its W1 is the mean absolute deviation
    (about 0.8 SD for normal data) and it fails every gate at the default tolerance.
    """
    chs = set(channels)
    blocks = _blocks([r for r in rows if int(r["channel_id"]) in chs], density_mg_per_ul)
    gates = []
    for vol in sorted({v for _, v in blocks}):
        sample = [x for (c, v), xs in blocks.items() if v == vol for x in xs]
        emp_sd = math.sqrt(_var(sample))
        mu = vol * (1.0 + profile.bias)
        w_prof = wasserstein1_to_normal(sample, mu, profile.predictive_sd_ul(vol))
        w_mean = wasserstein1_to_normal(sample, mu, 0.0)
        thr = gate_rel_tol * emp_sd
        gates.append(
            {
                "commanded_uL": vol,
                "n": len(sample),
                "empirical_sd_uL": round(emp_sd, 9),
                "w1_profile_uL": round(w_prof, 9),
                "w1_mean_only_uL": round(w_mean, 9),
                "threshold_uL": round(thr, 9),
                "profile_pass": w_prof <= thr,
                "mean_only_pass": w_mean <= thr,
            }
        )
    n = len(gates)
    return {
        "channels": sorted(chs),
        "gate_rel_tol": gate_rel_tol,
        "n_gates": n,
        "profile_pass": sum(g["profile_pass"] for g in gates),
        "mean_only_pass": sum(g["mean_only_pass"] for g in gates),
        "gates": gates,
    }


def relative_errors(fitted: NoiseProfile, truth: NoiseProfile) -> dict[str, float]:
    keys = ("bias", "random_cv_high_vol", "random_cv_low_vol", "lag1_rho")
    return {k: round(abs(getattr(fitted, k) - getattr(truth, k)) / abs(getattr(truth, k)), 6) for k in keys}
