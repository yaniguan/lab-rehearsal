# `FuzzyRehearsalIR`: Verifiable Fuzzy-Modal Rehearsal IR, `Π / N` Tail Detection & `.lean` Protocol Transpiler

## 1. Motivation: Why Crisp Single-Point Rehearsal Misses Fuzzy Tail Failures

Standard single-point rehearsal evaluates wet-lab protocols at one nominal trajectory. When natural-language SOPs or LLM planners specify epistemically fuzzy quantities—such as `"incubate overnight at ~37°C"`, `"mix gently"`, `"vigorously vortex"`, or `"immediately add stop reagent"`—or when crisp protocols (`demo/protocols/good_serial_dilution.json`) execute under hardware pipette tolerances (`±pipTolNl`), single-point rehearsal obscures critical boundary hazards:

- **Unsealed `37°C` `~overnight` 96-Well Evaporation Tail (`Π(Safe) = 1, N(Safe) < 1`)**:
  Consider an unsealed 96-well enzyme assay holding `45,000 nL` (`45.0 µL`) with `deadVolNl = 20,000 nL` (`20.0 µL`) incubated at `~37°C` (`1,500 nL/h` unsealed evaporation):
  - At the **`1`-cut Core** of `~overnight` (`[43200, 50400] s = 12–14 h`), evaporation removes `18,000–21,000 nL`, leaving `≥ 24,000 nL ≥ 20,000 nL` (`Π(Safe) = 1`). A crisp LLM picking `12 h` silently approves the protocol!
  - At the **`0`-cut Support** tail (`[28800, 64800] s = 8–18 h`), `18 h` evaporation removes `27,000 nL`, leaving `18,000 nL < 20,000 nL` (`N(Safe) < 1`) and causing dry-well aspiration failure.
- **Exothermic Quench Lag Tails**: `~immediately` (`⟨0, 0, 5, 15⟩ s`) against a `10 s` exothermic quench deadline passes in the `1`-cut core (`5 s ≤ 10 s`) but breaches in the `0`-cut support tail (`15 s > 10 s`).
- **Linguistic Shear vs. Biological Fragility**: Qualitative modifiers (`~gently = ⟨40, 80, 160, 240⟩ s⁻¹` vs. `~vigorously = ⟨800, 1200, 1800, 2500⟩ s⁻¹`) must be verified against cargo shear limits (`robustBuffer = 3000 s⁻¹`, `proteinComplex = 600 s⁻¹`, `fragileGenomicOrCell = 350 s⁻¹`).

---

## 2. Lean 4.36.0 Formalization (`Section 5` of `lean/LabRehearsalLean.lean`)

### 2.1 Fixed-Point Trapezoids, Outward-Rounded `α`-Cuts & Evaporation Enclosure

All quantities use exact integer arithmetic (`1 nL`, `1 s`, `0.1 °C`, `1 s⁻¹`) with zero floating point:

- **`FuzzyVal.alphaCut q α`** (`α ∈ 0..1000‰`):
  $$\text{lo}(\alpha) = \text{suppLo} + \left\lfloor \frac{(\text{coreLo} - \text{suppLo})\min(\alpha, 1000)}{1000} \right\rfloor, \qquad \text{hi}(\alpha) = \text{suppHi} - \left\lfloor \frac{(\text{suppHi} - \text{coreHi})\min(\alpha, 1000)}{1000} \right\rfloor$$
- **`evapInterval sealed evapNlPerHour durIv`**:
  Returns `[0, 0]` when `sealed = true` or `evapNlPerHour ≤ 0`, and otherwise:
  $$\left[\, \left\lfloor \frac{r \cdot \max(0, d_{\text{lo}})}{3600} \right\rfloor,\; \left\lfloor \frac{r \cdot \max(0, d_{\text{hi}}) + 3599}{3600} \right\rfloor \,\right]$$
  `LabRehearsalLean.evapInterval_sound` proves that for every concrete duration `t ∈ durIv` (`t ≥ 0`), actual evaporation loss `(r * t) / 3600` lies inside `evapInterval`.

### 2.2 4-Valued `Π / N` Rehearsal Lattice & Certified Auto-Repair (`autoSealOrNarrow`)

`rehearseFuzzyProtocol` classifies every `FuzzyRehearsalProg` into four formal regimes:

1. **`necessarilySafe slackS`** (`N(Safe) = 1`): `runFuzzyRehearsalAtAlpha 0 prog = .ok _`, preserving `slackS` seconds of incubation scheduling slack.
2. **`coreSafeNeedsNarrowing tailRule narrowedProg`** (`Π(Safe) = 1, N(Safe) < 1`): `0`-cut support fails `tailRule`, while clamping fuzzy spreads to `[coreLo, coreHi]` (keeping hardware `±pipTolNl`) passes `0`-cut verification.
3. **`sealRepairable hazardRule sealedProg`**: Both `0`-cut and `1`-cut fail due to unsealed thermal incubation (e.g. `≥ 80.0 °C` denaturation or deep evaporation), and automatically inserting `.sealWell wid` before terminal unsealed `incubate` steps restores full `0`-cut safety!
4. **`necessarilyUnsafe violation`** (`Π(Safe) = 0` even after repair): Core physics or shear/volume bounds are violated.

`autoSealOrNarrow` synthesizes a certified repaired program by preferring `.sealWell` insertion whenever sealing eliminates the `0`-cut thermal/evaporation hazard (preserving the full `0`-cut duration scheduling window!) and falling back to `1`-cut core narrowing when sealing is inapplicable (e.g. quench lag tails or aerobic unsealable wells `sealable = false`).

### 2.3 Machine-Checked Soundness Meta-Theorems (`0 sorry`, `0` Custom Axioms)

- `LabRehearsalLean.fuzzyVal_alphaCut_antitone`: Antitone nesting `[q]_{a2} ⊆ [q]_{a1}` for `a1 ≤ a2`.
- `LabRehearsalLean.evapInterval_sound`: Concrete evaporation enclosure inside `evapInterval`.
- `LabRehearsalLean.rehearse_necessarilySafe_sound`: `.necessarilySafe` implies `0`-cut twin validity.
- `LabRehearsalLean.rehearse_coreSafeNarrowing_sound`: `.coreSafeNeedsNarrowing` implies `0`-cut validity on `narrowFuzzyRehearsalToCore prog`.
- `LabRehearsalLean.rehearse_sealRepairable_sound`: `.sealRepairable` implies `0`-cut validity on `insertPreIncubateSeals prog`.
- `LabRehearsalLean.autoSealOrNarrow_certified_safe`: Every `repaired` program returned by `autoSealOrNarrow` provably passes `runFuzzyRehearsalAtAlpha 0 repaired = .ok _`.

---

## 3. Native `rehearsal_protocol` Lean 4 DSL & JSON Protocol Transpiler

`src/lab_rehearsal/fuzzy_lean_rehearsal.py` transpiles `demo/protocols/*.json` (including `good_serial_dilution.json`) and fuzzy rehearsal specs directly into standalone `.lean` files using the hygienic `rehearsal_protocol` macro DSL:

```lean
import LabRehearsalLean
open LabRehearsalLean

def overnightAssay : FuzzyRehearsalProg :=
  rehearsal_protocol "Unsealed_37C_Overnight_96Well_Assay"
    pip_bounds (1000, 300000)
    with_wells [
      { wellId := 0, name := "plate:A1", initVolNl := 45000, deadVolNl := 20000, capVolNl := 300000,
        sealed := false, frozen := false, sealable := true, isWaste := false, fragility := .proteinComplex }
    ]
    do_steps [
      pick_tip,
      mix_in_well 0 with_vol crisp(20000) with_shear ~gently with_strokes trap(3, 4, 5, 6; "3-5_strokes"),
      drop_tip,
      incubate_plate_well 0 at_temp ~body37C for_dur ~overnight evap_rate 1500
    ]
```

Build and verify locally with:

```bash
cd lean && lake build
REQUIRE_REAL_LEAN=1 pytest -v tests/test_fuzzy_lean_rehearsal.py
```
