"""Tests for `FuzzyRehearsalIR`, `.lean` protocol transpilation, auto-repair, and Lean 4.36.0 parity."""

from __future__ import annotations

import os
from pathlib import Path
import random
import shutil
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_rehearsal.core import DeckSpec  # noqa: E402
from lab_rehearsal.fuzzy_lean_rehearsal import (  # noqa: E402
    FRAGILITY_FRAGILE_GENOMIC_OR_CELL,
    FRAGILITY_PROTEIN_COMPLEX,
    FRAGILITY_ROBUST_BUFFER,
    FUZZY_BODY_37C,
    FUZZY_GENTLY_MIX,
    FUZZY_IMMEDIATELY_LAG,
    FUZZY_OVERNIGHT,
    FUZZY_ROOM_TEMP,
    FUZZY_VIGOROUSLY_VORTEX,
    VERDICT_CORE_SAFE_NEEDS_NARROWING,
    VERDICT_NECESSARILY_SAFE,
    VERDICT_NECESSARILY_UNSAFE,
    VERDICT_SEAL_REPAIRABLE,
    FuzzyInterval,
    FuzzyRehearsalProg,
    FuzzyRehearsalStep,
    FuzzyVal,
    FuzzyWellSpec,
    auto_seal_or_narrow,
    crosscheck_fuzzy_rehearsal_lean_batch,
    emit_rehearsal_lean_module,
    evap_interval,
    fuzzy_rehearsal_slack_s,
    load_and_transpile_protocol_json,
    rehearse_fuzzy_protocol,
    run_fuzzy_rehearsal_at_alpha,
    transpile_rehearsal_steps_to_fuzzy_ir,
    verify_emitted_rehearsal_lean,
)


def _ensure_elan_on_path() -> tuple[str | None, str | None]:
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        cur = os.environ.get("PATH", "")
        if str(elan_bin) not in cur.split(os.pathsep):
            os.environ["PATH"] = f"{elan_bin}{os.pathsep}{cur}"
    return shutil.which("lean"), shutil.which("lake")


# ---------------------------------------------------------------------------
# 1. `demo/protocols/*.json` Transpilation & `.lean` DSL Emission
# ---------------------------------------------------------------------------


def test_transpile_good_serial_dilution_with_pipette_tolerances_and_broken_protocols() -> None:
    good_json = REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json"
    # Transpile with +-1,500 nL (+-1.5 uL on 100 uL strokes) hardware pipette tolerance!
    prog_good = load_and_transpile_protocol_json(good_json, default_pip_tol_nl=1500)
    verdict_good = rehearse_fuzzy_protocol(prog_good)
    assert verdict_good.status == VERDICT_NECESSARILY_SAFE
    assert verdict_good.approved is True

    ok0, viol0, end_vols = run_fuzzy_rehearsal_at_alpha(0, prog_good)
    assert ok0 is True and viol0 is None
    # Verify metrological uncertainty genuinely propagated across plate wells (`lo < hi`)
    well_by_name = {w.name: w.well_id for w in prog_good.wells}
    b1_iv = end_vols[well_by_name["plate:B1"]]
    assert b1_iv.lo < 100_000 < b1_iv.hi

    dsl_src = emit_rehearsal_lean_module(prog_good, def_name="goodSerialDilution")
    assert 'rehearsal_protocol "good_serial_dilution"' in dsl_src
    assert "aspirate_well" in dsl_src and "dispense_well" in dsl_src and "mix_in_well" in dsl_src

    # Broken demo protocols fail FuzzyRehearsalIR as `NECESSARILY_UNSAFE`
    for broken_name, expected_rule in (
        ("broken_aspirate_empty.json", "fuzzy_source_dead_volume_underflow"),
        ("broken_overfill.json", "fuzzy_well_capacity_overflow"),
        ("broken_out_of_range.json", "fuzzy_pipette_volume_range"),
    ):
        prog_bad = load_and_transpile_protocol_json(REPO_ROOT / "demo" / "protocols" / broken_name)
        v_bad = rehearse_fuzzy_protocol(prog_bad)
        assert v_bad.status == VERDICT_NECESSARILY_UNSAFE
        assert v_bad.hazard_rule == expected_rule
        assert auto_seal_or_narrow(prog_bad) is None


# ---------------------------------------------------------------------------
# 2. `Π / N` Tail Detection & `auto_seal_or_narrow` Across All 4 Regimes
# ---------------------------------------------------------------------------


def test_unsealed_37c_overnight_96well_assay_tail_detection_and_auto_repair() -> None:
    # 45 uL initial, 20 uL deadVol, unsealed ~37C ~overnight (core 12-14h, support 8-18h) at 1.5 uL/h:
    # - At 1-cut core (alpha=1000): max evap = 21 uL -> 24 uL >= 20 uL (PASS)
    # - At 0-cut support (alpha=0): max evap = 27 uL -> 18 uL < 20 uL (FAIL)
    spec_45ul = DeckSpec(
        plate_dead_vol=20.0,
        start={"plate:A1": (45.0, "buffer")},
    )
    steps = [
        {"op": "pick_up_tip"},
        {"op": "mix", "loc": "plate:A1", "vol": 20.0, "shear": "~gently", "reps": FuzzyVal(3, 4, 5, 6, "3-5")},
        {"op": "drop_tip"},
        {"op": "incubate", "loc": "plate:A1", "temp_c": "~37C", "duration_s": "overnight", "evap_nl_per_hour": 1500},
    ]

    # Case A: Sealable 96-well plate
    prog_sealable = transpile_rehearsal_steps_to_fuzzy_ir(
        steps,
        name="Unsealed_37C_Overnight_Sealable",
        spec=spec_45ul,
        well_fragility={"plate:A1": FRAGILITY_PROTEIN_COMPLEX},
    )
    ok_core, _, _ = run_fuzzy_rehearsal_at_alpha(1000, prog_sealable)
    ok_supp, viol_supp, _ = run_fuzzy_rehearsal_at_alpha(0, prog_sealable)
    assert ok_core is True
    assert ok_supp is False and viol_supp is not None
    assert viol_supp[0] == "fuzzy_evaporation_dead_volume_underflow"

    verdict = rehearse_fuzzy_protocol(prog_sealable)
    assert verdict.status == VERDICT_CORE_SAFE_NEEDS_NARROWING
    assert verdict.hazard_rule == "fuzzy_evaporation_dead_volume_underflow"
    assert verdict.repaired_prog is not None
    assert run_fuzzy_rehearsal_at_alpha(0, verdict.repaired_prog)[0] is True

    # `auto_seal_or_narrow` inserts `.sealWell` on the sealable plate, preserving full 36,000 s (10 h) slack!
    repaired_seal = auto_seal_or_narrow(prog_sealable)
    assert repaired_seal is not None
    assert any(s.kind == "sealWell" for s in repaired_seal.steps)
    assert run_fuzzy_rehearsal_at_alpha(0, repaired_seal)[0] is True
    assert fuzzy_rehearsal_slack_s(repaired_seal.steps) == 36_000

    # Case B: Aerobic gas-permeable assay (`unsealable_locs=["plate:A1"]`) -> `auto_seal_or_narrow`
    # cannot seal, so it automatically falls back to core-narrowing (`[12h, 14h]`)!
    prog_aerobic = transpile_rehearsal_steps_to_fuzzy_ir(
        steps,
        name="Unsealed_37C_Overnight_Aerobic",
        spec=spec_45ul,
        unsealable_locs=["plate:A1"],
    )
    repaired_narrow = auto_seal_or_narrow(prog_aerobic)
    assert repaired_narrow is not None
    assert not any(s.kind == "sealWell" for s in repaired_narrow.steps)
    assert run_fuzzy_rehearsal_at_alpha(0, repaired_narrow)[0] is True
    assert fuzzy_rehearsal_slack_s(repaired_narrow.steps) == 7_200  # 14h - 12h = 2h core slack


def test_seal_repairable_high_temp_quench_tail_and_fragile_shear_rejection() -> None:
    # 1. Unsealed 90C denaturation -> fails both 0-cut and 1-cut unsealed -> `SEAL_REPAIRABLE`
    prog_90c = transpile_rehearsal_steps_to_fuzzy_ir(
        [{"op": "incubate", "loc": "res:2", "temp_c": 90.0, "duration_s": 600}],
        name="Unsealed_90C",
    )
    v_90c = rehearse_fuzzy_protocol(prog_90c)
    assert v_90c.status == VERDICT_SEAL_REPAIRABLE
    assert v_90c.hazard_rule == "fuzzy_high_temp_requires_seal"
    assert v_90c.repaired_prog is not None
    assert run_fuzzy_rehearsal_at_alpha(0, v_90c.repaired_prog)[0] is True

    # 2. Exothermic quench lag `~immediately` (<0,0,5,15> s) vs 10 s deadline -> `CORE_SAFE_NEEDS_NARROWING`
    prog_quench = transpile_rehearsal_steps_to_fuzzy_ir(
        [
            {"op": "pick_up_tip"},
            {
                "op": "transfer",
                "src": "res:1",
                "dst": "plate:A1",
                "vol": 50.0,
                "pip_tol_nl": 1000,
                "lag_s": "~immediately",
                "max_quench_lag_s": 10,
            },
            {"op": "drop_tip"},
        ],
        name="Quench_Lag_Tail",
    )
    v_quench = rehearse_fuzzy_protocol(prog_quench)
    assert v_quench.status == VERDICT_CORE_SAFE_NEEDS_NARROWING
    assert v_quench.hazard_rule == "fuzzy_quench_lag_exceeded"
    rep_quench = auto_seal_or_narrow(prog_quench)
    assert rep_quench is not None and run_fuzzy_rehearsal_at_alpha(0, rep_quench)[0] is True

    # 3. Vigorous shear on fragile genomic DNA -> `NECESSARILY_UNSAFE`
    prog_shear = transpile_rehearsal_steps_to_fuzzy_ir(
        [
            {"op": "pick_up_tip"},
            {"op": "mix", "loc": "res:2", "vol": 50.0, "shear": "~vigorously", "reps": 5},
            {"op": "drop_tip"},
        ],
        name="Fragile_DNA_Vortex",
        well_fragility={"res:2": FRAGILITY_FRAGILE_GENOMIC_OR_CELL},
    )
    v_shear = rehearse_fuzzy_protocol(prog_shear)
    assert v_shear.status == VERDICT_NECESSARILY_UNSAFE
    assert v_shear.hazard_rule == "fuzzy_cargo_shear_exceeded"
    assert auto_seal_or_narrow(prog_shear) is None

    # 4. Direct `evap_interval` enclosure check across concrete durations
    dur_iv = FuzzyInterval(3600, 7200)
    ev_iv = evap_interval(False, 1500, dur_iv)
    for t_sec in (3600, 4123, 5400, 7199, 7200):
        assert ev_iv.mem((1500 * t_sec) // 3600)


# ---------------------------------------------------------------------------
# 3. Live Lean 4.36.0 `.lean` DSL Verification & 60-Case Differential Parity
# ---------------------------------------------------------------------------


def _build_fuzzy_parity_corpus(count: int = 60, seed: int = 20261216) -> list[FuzzyRehearsalProg]:
    rng = random.Random(seed)
    progs: list[FuzzyRehearsalProg] = [
        load_and_transpile_protocol_json(
            REPO_ROOT / "demo" / "protocols" / "good_serial_dilution.json",
            default_pip_tol_nl=1500,
        ),
        load_and_transpile_protocol_json(
            REPO_ROOT / "demo" / "protocols" / "broken_aspirate_empty.json"
        ),
        load_and_transpile_protocol_json(
            REPO_ROOT / "demo" / "protocols" / "broken_overfill.json"
        ),
    ]

    while len(progs) < count:
        idx = len(progs)
        init_v = rng.choice([32_000, 45_000, 90_000, 220_000])
        sealable = rng.choice([True, False])
        frag = rng.choice(
            [FRAGILITY_ROBUST_BUFFER, FRAGILITY_PROTEIN_COMPLEX, FRAGILITY_FRAGILE_GENOMIC_OR_CELL]
        )
        wells = (
            FuzzyWellSpec(
                well_id=0,
                name="res:1",
                init_vol_nl=2_000_000,
                dead_vol_nl=100_000,
                cap_vol_nl=15_000_000,
            ),
            FuzzyWellSpec(
                well_id=1,
                name="plate:A1",
                init_vol_nl=init_v,
                dead_vol_nl=20_000,
                cap_vol_nl=300_000,
                sealable=sealable,
                fragility=frag,
            ),
        )

        steps: list[FuzzyRehearsalStep] = [FuzzyRehearsalStep(kind="pickTip")]
        mode = idx % 5
        if mode == 0:
            v_core = rng.choice([30_000, 80_000, 260_000])
            v_tail = rng.choice([0, 10_000, 35_000])
            vol_fv = FuzzyVal(max(1000, v_core - v_tail), v_core, v_core, v_core + v_tail, "xfer_v")
            max_q = rng.choice([None, 8, 20])
            steps.append(
                FuzzyRehearsalStep(
                    kind="transfer",
                    src_id=0,
                    dst_id=1,
                    vol_nl=vol_fv,
                    pip_tol_nl=rng.choice([0, 1500]),
                    lag_s=FUZZY_IMMEDIATELY_LAG,
                    max_quench_lag_s=max_q,
                )
            )
            steps.append(FuzzyRehearsalStep(kind="dropTip"))
        elif mode == 1:
            shear = rng.choice([FUZZY_GENTLY_MIX, FUZZY_VIGOROUSLY_VORTEX])
            steps.append(
                FuzzyRehearsalStep(
                    kind="mix",
                    well_id=1,
                    vol_nl=FuzzyVal.crisp(20_000),
                    shear_rate=shear,
                    strokes=FuzzyVal(3, 4, 5, 6, "strokes"),
                )
            )
            steps.append(FuzzyRehearsalStep(kind="dropTip"))
            steps.append(
                FuzzyRehearsalStep(
                    kind="incubate",
                    well_id=1,
                    temp_deci_c=rng.choice([FUZZY_ROOM_TEMP, FUZZY_BODY_37C, FuzzyVal.crisp(900)]),
                    dur_s=rng.choice([FUZZY_OVERNIGHT, FuzzyVal.crisp(600)]),
                    evap_nl_per_hour=rng.choice([500, 1500]),
                )
            )
        elif mode == 2:
            v_asp = rng.choice([50_000, 120_000])
            tol = rng.choice([0, 1200])
            steps.append(FuzzyRehearsalStep(kind="aspirate", src_id=0, vol_nl=FuzzyVal.crisp(v_asp), pip_tol_nl=tol))
            steps.append(FuzzyRehearsalStep(kind="dispense", dst_id=1, vol_nl=FuzzyVal.crisp(v_asp), pip_tol_nl=tol))
            if rng.random() < 0.85:
                steps.append(FuzzyRehearsalStep(kind="dropTip"))
        elif mode == 3:
            steps.append(FuzzyRehearsalStep(kind="dropTip"))
            if rng.random() < 0.35:
                steps.append(FuzzyRehearsalStep(kind="sealWell", well_id=1))
            steps.append(
                FuzzyRehearsalStep(
                    kind="incubate",
                    well_id=1,
                    temp_deci_c=rng.choice([FUZZY_BODY_37C, FuzzyVal.crisp(850)]),
                    dur_s=FUZZY_OVERNIGHT,
                    evap_nl_per_hour=1500,
                )
            )
        else:
            # Multi-dispense with or without disposal reserve under pipette tolerance
            steps.append(FuzzyRehearsalStep(kind="aspirate", src_id=0, vol_nl=FuzzyVal.crisp(210_000), pip_tol_nl=1000))
            steps.append(FuzzyRehearsalStep(kind="dispense", dst_id=1, vol_nl=FuzzyVal.crisp(100_000), pip_tol_nl=1000))
            steps.append(FuzzyRehearsalStep(kind="dispense", dst_id=0, vol_nl=FuzzyVal.crisp(110_000), pip_tol_nl=1000))
            steps.append(FuzzyRehearsalStep(kind="dropTip"))

        progs.append(
            FuzzyRehearsalProg(
                name=f"fuzzy_case_{idx}",
                wells=wells,
                steps=tuple(steps),
            )
        )
    return progs


def test_live_lean_436_transpiled_dsl_and_60_case_differential_parity() -> None:
    lean_bin, lake_bin = _ensure_elan_on_path()
    require_lean = os.environ.get("REQUIRE_REAL_LEAN", "").strip() == "1"
    if lean_bin is None or lake_bin is None:
        if require_lean:
            pytest.fail("REQUIRE_REAL_LEAN=1 set, but lean/lake binaries were not found on PATH")
        pytest.skip("Lean 4 toolchain not installed locally; skipping live Lean DSL & batch parity test")

    corpus = _build_fuzzy_parity_corpus(count=60, seed=20261216)
    py_verdicts = [rehearse_fuzzy_protocol(p) for p in corpus]
    seen_statuses = {v.status for v in py_verdicts}
    assert seen_statuses == {
        VERDICT_NECESSARILY_SAFE,
        VERDICT_CORE_SAFE_NEEDS_NARROWING,
        VERDICT_SEAL_REPAIRABLE,
        VERDICT_NECESSARILY_UNSAFE,
    }

    # 1. Verify transpiled `good_serial_dilution.json` AND one representative `.lean` DSL module per regime
    ok_good, diag_good = verify_emitted_rehearsal_lean(corpus[0], def_name="goodSerialDilutionLean")
    assert ok_good, f"Transpiled good_serial_dilution.json failed Lean 4.36.0 check:\n{diag_good}"

    for status in sorted(seen_statuses):
        rep_prog = next(p for p, v in zip(corpus, py_verdicts) if v.status == status)
        ok_dsl, diag = verify_emitted_rehearsal_lean(rep_prog, def_name="repRehearsalProg")
        assert ok_dsl, f"Emitted rehearsal_protocol Lean DSL failed for {status}:\n{diag}"

    # 2. Verify 60/60 bit-exact batch differential parity against `lab-rehearsal-check --fuzzy`
    lean_results = crosscheck_fuzzy_rehearsal_lean_batch(corpus)
    assert len(lean_results) == len(corpus)
    for idx, (prog, vp, rl) in enumerate(zip(corpus, py_verdicts, lean_results)):
        assert rl["status"] == vp.status, f"Case {idx} ({prog.name}) status mismatch: Python={vp} vs Lean={rl}"
        py_repaired = auto_seal_or_narrow(prog) is not None
        assert bool(rl["autoRepaired"]) == py_repaired, (
            f"Case {idx} ({prog.name}) autoSealOrNarrow mismatch: Python={py_repaired} vs Lean={rl}"
        )
        if vp.status == VERDICT_NECESSARILY_SAFE:
            assert int(rl["slackS"]) == vp.preserved_slack_s
        else:
            assert rl["rule"] == vp.hazard_rule


def test_extended_fuzzy_lexicon_v1_alignment() -> None:
    from lab_rehearsal.fuzzy_lean_rehearsal import (
        FRAGILITY_VISCOUS_GLYCEROL,
        FRAGILITY_VISCOUS_GLYCEROL_MAX_SHEAR,
        FUZZY_BRIEFLY_SPIN,
        FUZZY_BRIEFLY_VORTEX,
        FUZZY_DRY_ICE,
        FUZZY_FREEZER_20,
        FUZZY_QUICKLY_LAG,
        FUZZY_ULTRA_LOW_80,
        FUZZY_WARM,
    )

    assert (FUZZY_QUICKLY_LAG.supp_lo, FUZZY_QUICKLY_LAG.core_lo, FUZZY_QUICKLY_LAG.core_hi, FUZZY_QUICKLY_LAG.supp_hi) == (0, 5, 15, 30)
    assert (FUZZY_BRIEFLY_SPIN.supp_lo, FUZZY_BRIEFLY_SPIN.core_lo, FUZZY_BRIEFLY_SPIN.core_hi, FUZZY_BRIEFLY_SPIN.supp_hi) == (2, 5, 10, 15)
    assert (FUZZY_BRIEFLY_VORTEX.supp_lo, FUZZY_BRIEFLY_VORTEX.core_lo, FUZZY_BRIEFLY_VORTEX.core_hi, FUZZY_BRIEFLY_VORTEX.supp_hi) == (2, 5, 10, 20)
    assert (FUZZY_DRY_ICE.supp_lo, FUZZY_DRY_ICE.core_lo, FUZZY_DRY_ICE.core_hi, FUZZY_DRY_ICE.supp_hi) == (-800, -790, -780, -760)
    assert (FUZZY_FREEZER_20.supp_lo, FUZZY_FREEZER_20.core_lo, FUZZY_FREEZER_20.core_hi, FUZZY_FREEZER_20.supp_hi) == (-250, -220, -180, -150)
    assert (FUZZY_ULTRA_LOW_80.supp_lo, FUZZY_ULTRA_LOW_80.core_lo, FUZZY_ULTRA_LOW_80.core_hi, FUZZY_ULTRA_LOW_80.supp_hi) == (-860, -820, -780, -700)
    assert (FUZZY_WARM.supp_lo, FUZZY_WARM.core_lo, FUZZY_WARM.core_hi, FUZZY_WARM.supp_hi) == (300, 350, 420, 500)
    assert FRAGILITY_VISCOUS_GLYCEROL == "viscousGlycerol"
    assert FRAGILITY_VISCOUS_GLYCEROL_MAX_SHEAR == 900
    for val in (
        FUZZY_QUICKLY_LAG,
        FUZZY_BRIEFLY_SPIN,
        FUZZY_BRIEFLY_VORTEX,
        FUZZY_DRY_ICE,
        FUZZY_FREEZER_20,
        FUZZY_ULTRA_LOW_80,
        FUZZY_WARM,
    ):
        assert val.wf() is True
