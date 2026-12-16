# Pre-Execution JEPA Rehearsal World Model & Safe-Outcome Repair Planner

`src/lab_rehearsal/world_model_jepa.py` implements **`RehearsalJEPA`**, an action-conditioned latent world model and physical safety-gated Cross-Entropy Method (CEM) repair planner for pre-execution digital-twin rehearsal over calibrated gravimetric dispense logs and liquid-handling protocols.

---

## 1. Architectural Overview

Before executing a protocol on physical liquid-handling hardware, `RehearsalJEPA` learns a compact, non-collapsed physical state representation over $L = 16$ continuous container, thermal, evaporation, and gravimetric noise channels:

1. **Multi-Scale `Rank + Value` Token Encoder + `Channel Batch Metatoken`**:
   - Combines continuous slot values with within-sample ordinal rank embeddings (`use_rank=True`) and a learnable **Pipette Channel Metatoken** (`use_batch_metatoken=True`) that absorbs systematic channel bias during training (`channels 1..3`) and is **zeroed at inference** (`inference_zero_metatoken=True`) when evaluating unseen held-out channels (`channels 5..8`).
2. **`SIGReg` Isotropic Gaussian Anti-Collapse + EMA Target Encoder**:
   - Regularizes pre-normalized latent embeddings $z_{\text{raw}}$ via differentiable **Sliced-Wasserstein Isotropic Gaussian Quantile Matching (`SIGReg`)** alongside a stop-gradient Exponential Moving Average (`ema_tau = 0.96`) target encoder.
3. **Closed-Loop Multi-Step Latent Unroll + Split-Conformal Trust Radius**:
   - Trains the action-conditioned transition head $f_{\text{dyn}}(z_t, a_t) \mapsto (\hat{z}_{t+1}, \log \hat{\sigma}^2_t)$ under a **2-step closed-loop unroll** ($\hat{z}_{t+2} = f_{\text{dyn}}(\hat{z}_{t+1}, a_{t+1})$) and calibrates $\hat{\sigma}_t$ on held-out `channel 4` (`conformal_q90`).

```mermaid
flowchart LR
    G["synthetic_gravimetric_log.csv (Ch 1..3 Train)"] --> FIT["Fit-Only-On-Train NoiseProfile & Normalizer"]
    P["good_serial_dilution.json"] --> SIM["Physical / Thermal / Evaporation Twin Trajectories"]
    FIT --> SIM
    SIM --> JEPA["RehearsalJEPA (Rank+Value + Metatoken + SIGReg)"]
    JEPA --> CF["Counterfactual Failure-Shift Sliced-W2 Detector"]
    JEPA --> CEM["Safe-Outcome Intent-to-Repair Latent CEM"]
    CEM --> GATE["Volume / Evaporation / Thermal-Seal Gate + core.verify"]
    GATE --> REP["Verified Repaired Protocol (insert_seal / narrow_duration / adjust_flow_rate)"]
```

---

## 2. Counterfactual Failure-Shift `Sliced-W2` Detection

`detect_counterfactual_failure_shift` simulates counterfactual execution hazards in `RehearsalJEPA` latent space on held-out channels `5..8`:
- **`thermal_unsealed_boiloff`**: unsealed $90^\circ\text{C}$ incubation causing rapid boil-off.
- **`evaporation_duration_blowup`**: multi-hour unsealed volatile-carrier evaporation drift.
- **`overfill_and_flow_cavitation`**: $>300\,\mu\text{L}$ well overfill paired with $>450\,\mu\text{L/s}$ high-shear aspiration cavitation.

Each failure mode is benchmarked against **Dual Null Controls**:
1. **`inert_gravimetric_jitter_null`**: sub-calibration pipetting stroke micro-jitter.
2. **`random_permutation_null`**: benign within-manifold step interpolation.

---

## 3. Safe-Outcome Intent-to-Repair-Action Planner

When pre-execution rehearsal or `detect_counterfactual_failure_shift` flags an unsafe trajectory, `plan_safe_repair_action` and `repair_protocol_with_jepa` optimize over three structured repair operators in `RehearsalJEPA` latent space:
- **`insert_seal`**: inserts `{"op": "seal", "loc": ...}` after the final liquid operation on the target container and prior to high-temperature ($\ge 80^\circ\text{C}$) incubation, satisfying both `unsealed_before_pipetting` and `high_temp_requires_seal` in `lab_rehearsal.core.verify`.
- **`narrow_duration`**: bounds open-well incubation `duration_s` (and temperature when pending transfers prevent sealing) so cumulative volatile evaporation remains below `max_evap_loss_frac` ($5\%$) and above `PLATE_DEAD_VOL` ($5\,\mu\text{L}$).
- **`adjust_flow_rate`**: throttles aspiration/dispense flow rates below `max_flow_rate_ul_s` ($250\,\mu\text{L/s}$) and clamps stroke volumes into `[PIP_MIN, PIP_MAX]`.

---

## 4. Sci-ML Honesty & Zero-Leakage Protocol

- **Immutable `@dataclass(frozen=True)` `RehearsalJEPASpec`**.
- **Strict Leave-Channel/Group-Out (`LOAO`) Splits**: `train` = channels `(1, 2, 3)`, `calib` = channel `(4,)`, `test` = held-out channels `(5, 6, 7, 8)` with zero `group_id` or channel overlap.
- **Fit-Only-on-Train Calibration & Normalization**: both `NoiseProfile` (`fit_noise_profile(..., channels=(1, 2, 3))`) and `RehearsalTrainNormalizer` (`[Q25 - 3*IQR, Q75 + 3*IQR]` + z-score) are fitted exclusively on `train`.
- **Baselines & Ablations**: evaluates `dumb_persistence`, `classical_ridge_rehearsal`, `static_jepa_no_action`, `rehearsal_jepa_sigreg_cem`, `ablation_no_rank`, `ablation_no_batch_metatoken`, and `ablation_unshielded_cem`.

---

## 5. Held-Out Channel LOAO Benchmark Results (`Train Ch 1..3 / Calib Ch 4 / Test Ch 5..8`)

| Model Arm | Probe MAE ($\downarrow$) | Probe $R^2$ ($\uparrow$) | `erank` ($\uparrow$) | 1-Step / 2-Step Rollout Cos ($\uparrow$) | Failure-Shift `Sliced-W2` SNR ($\uparrow$) | Stress Violation Rate ($\downarrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dumb_persistence` | `0.0432` | `0.0000` | `1.00` | `0.8134 / 0.7158` | `1.00` | `45.00%` |
| `classical_ridge_rehearsal` | `0.0189` | `0.7437` | `9.77` | `0.9735 / 0.8761` | `1.45` | `35.00%` |
| `static_jepa_no_action` | `0.0179` | `0.7713` | `11.19` | `0.7559 / 0.6411` | `1.00` | `0.00%` |
| `ablation_unshielded_cem` | `0.0180` | `0.7678` | `10.65` | `0.8790 / 0.8272` | `71.46` | `2.98%` |
| **`rehearsal_jepa_sigreg_cem`** | **`0.0180`** | **`0.7678`** | **`10.65`** | **`0.8790 / 0.8272`** | **`71.46`** | **`0.00%`** |

