"""Tests for Formal Wegscheider-Hess Thermodynamic Cycle Closure & 100x Pathway Discovery."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.thermo_network_discovery_bench import run_benchmark  # noqa: E402
from lab_rehearsal.formal_thermo_discovery import (  # noqa: E402
    CatalyticCycleProposal,
    ElementaryStepInt,
    EyringBranchAndBoundDiscoverer,
    ReactionNetwork,
    StoichiometricHodgeProjector,
    TryAgainCatalyticDiscoverer,
    check_cycle_closure_int,
    check_gibbs_phase_rule,
    check_pathway_feasible_int,
    compute_apex_ceiling,
    compute_delta_g_max,
    compute_eyring_ceiling,
    cycle_curl_int,
    formal_upper_bound_conversion,
    gibbs_degrees_of_freedom,
    integrate_pathway_microkinetics,
    main as cli_main,
)


def test_lean_section4_theorems_present_and_integer_gates_match() -> None:
    lean_src = (REPO_ROOT / "lean" / "LabRehearsalLean.lean").read_text(encoding="utf-8")
    required_symbols = [
        "hess_cycle_zero_sum",
        "nonzero_cycle_curl_violates_thermodynamics",
        "wegscheider_detailed_balance_cycle_zero",
        "checkGibbsPhaseRule",
        "overconstrained_phase_coexistence_denied",
        "checkPathwayFeasible",
        "pathway_endergonic_exceeds_max_denied",
        "pathway_barrier_exceeds_ceiling_denied",
        "prefix_barrier_pruning_sound",
    ]
    for sym in required_symbols:
        assert sym in lean_src, f"Missing Lean symbol {sym} in LabRehearsalLean.lean"

    # Conservative potential table satisfies oint dG = 0 across every closed loop
    mu = {0: -12_000, 1: -45_000, 2: -28_000, 3: 5_000}
    conservative_dg = {(u, v): mu[v] - mu[u] for u in mu for v in mu}
    assert cycle_curl_int(conservative_dg, 0, [1, 2, 3]) == 0
    assert check_cycle_closure_int(conservative_dg, 0, [1, 2, 3]) is True

    # Perpetual-motion ML table has non-zero curl and is rejected
    corrupted_dg = dict(conservative_dg)
    corrupted_dg[(2, 0)] += 1_250
    assert cycle_curl_int(corrupted_dg, 0, [1, 2]) == 1_250
    assert check_cycle_closure_int(corrupted_dg, 0, [1, 2]) is False

    # Gibbs phase rule: water triple point (C=1, P=3, non-isobaric -> F=0) allowed; P=4 denied
    assert gibbs_degrees_of_freedom(1, 3, non_isobaric=True) == 0
    assert check_gibbs_phase_rule(1, 3, non_isobaric=True) is True
    assert check_gibbs_phase_rule(1, 4, non_isobaric=True) is False
    # Condensed isobaric binary eutectic (C=2, P=3 -> F=0) allowed; P=4 denied
    assert gibbs_degrees_of_freedom(2, 3, non_isobaric=False) == 0
    assert check_gibbs_phase_rule(2, 3, non_isobaric=False) is True
    assert check_gibbs_phase_rule(2, 4, non_isobaric=False) is False
    assert check_gibbs_phase_rule(0, 1, non_isobaric=True) is False

    # Pathway feasibility integer mirror
    viable_steps = [
        ElementaryStepInt(0, 1, -15_000, 68_000),
        ElementaryStepInt(1, 2, -22_000, 74_000),
    ]
    assert check_pathway_feasible_int(viable_steps, -5_000, 95_000) is True
    assert check_pathway_feasible_int(viable_steps, -50_000, 95_000) is False
    assert check_pathway_feasible_int(viable_steps, -5_000, 70_000) is False
    assert check_pathway_feasible_int([], 0, 95_000) is False


def test_stoichiometric_hodge_projector_nullspace_and_graph_equivalence() -> None:
    """Verify exact ``S^T (S S^T)^+ S`` projection on bimolecular & graph stoichiometric matrices."""
    # Bimolecular catalytic network:
    # Species: 0=A, 1=B, 2=Cat, 3=ACat, 4=BCat
    # R0: A + Cat -> ACat, R1: ACat -> BCat, R2: BCat -> B + Cat,
    # R3: A + Cat -> BCat (concerted shunt), R4: A -> B (uncatalyzed background)
    stoich = np.array(
        [
            [-1.0, 0.0, 0.0, -1.0, -1.0],  # A
            [0.0, 0.0, 1.0, 0.0, 1.0],     # B
            [-1.0, 0.0, 1.0, -1.0, 0.0],   # Cat
            [1.0, -1.0, 0.0, 0.0, 0.0],    # ACat
            [0.0, 1.0, -1.0, 1.0, 0.0],    # BCat
        ],
        dtype=np.float64,
    )
    proj_engine = StoichiometricHodgeProjector(stoich)
    c_basis = proj_engine.cycle_nullspace_basis()
    # Check C really spans ker(S): S @ C == 0 and rank(S) + nullity == 5
    assert np.allclose(stoich @ c_basis, 0.0, atol=1e-12)
    assert c_basis.shape == (5, 2)

    rng = np.random.default_rng(42)
    mu_true = np.array([15_000.0, -25_000.0, 5_000.0, 8_000.0, -10_000.0])
    dg_raw = stoich.T @ mu_true + np.array([9_000.0, -7_500.0, 6_200.0, -11_000.0, 4_300.0])
    bar_raw = np.array([62_000.0, 68_000.0, 59_000.0, 84_000.0, 130_000.0])

    res = proj_engine.project(dg_raw, bar_raw)
    assert res.raw_max_cycle_curl_j_mol > 5_000.0
    assert res.exact_max_cycle_curl_j_mol < 1e-10

    # Direct formula comparison against numpy.linalg.pinv: S^T (S S^T)^+ S dg_raw
    explicit_proj = stoich.T @ np.linalg.pinv(stoich @ stoich.T) @ stoich @ dg_raw
    assert np.allclose(res.dg_exact, explicit_proj, atol=1e-9)

    # Idempotence: projecting dg_exact a second time leaves it unchanged
    res2 = proj_engine.project(res.dg_exact)
    assert np.allclose(res2.dg_exact, res.dg_exact, atol=1e-11)

    # Microscopic reversibility on repaired barriers: k_fwd / k_rev = exp(-dG_exact / RT)
    assert res.repaired_barriers_fwd is not None and res.repaired_barriers_rev is not None
    assert np.all(res.repaired_barriers_fwd >= 5_000.0 - 1e-9)
    assert np.all(res.repaired_barriers_rev >= 5_000.0 - 1e-9)
    assert np.allclose(res.repaired_barriers_fwd - res.repaired_barriers_rev, res.dg_exact, atol=1e-10)

    # Equivalence between dense StoichiometricHodgeProjector and sparse project_graph_edges
    n_sp = 18
    src = rng.integers(0, n_sp, size=60)
    dst = (src + rng.integers(1, n_sp, size=60)) % n_sp
    s_graph = np.zeros((n_sp, len(src)), dtype=np.float64)
    for e_i, (u_i, v_i) in enumerate(zip(src, dst)):
        s_graph[u_i, e_i] = -1.0
        s_graph[v_i, e_i] = 1.0
    dg_g = rng.normal(0.0, 20_000.0, size=len(src))
    dense_res = StoichiometricHodgeProjector(s_graph).project(dg_g)
    sparse_res = StoichiometricHodgeProjector.project_graph_edges(n_sp, src, dst, dg_g)
    assert np.allclose(dense_res.dg_exact, sparse_res.dg_exact, atol=1e-9)
    assert sparse_res.exact_max_cycle_curl_j_mol < 1e-10


def test_formal_upper_bounds_never_underestimate_stiff_ode_conversion() -> None:
    """Across 200 random reversible chains (including stiff & trapped), eta_ODE <= eta_upper."""
    rng = np.random.default_rng(12345)
    temp_k = 350.0
    t_max_s = 3600.0

    for _ in range(200):
        m_steps = int(rng.integers(1, 6))
        dgs = rng.normal(loc=-5_000.0, scale=22_000.0, size=m_steps)
        intrinsic = rng.uniform(45_000.0, 125_000.0, size=m_steps)
        bars = np.maximum(intrinsic, np.maximum(0.0, dgs) + 5_000.0)

        eta_ub = formal_upper_bound_conversion(dgs, bars, temp_k=temp_k, t_max_s=t_max_s)
        eta_ode, c_end = integrate_pathway_microkinetics(dgs, bars, temp_k=temp_k, t_max_s=t_max_s)
        assert abs(float(np.sum(c_end)) - 1.0) < 1e-9
        assert np.all(c_end >= -1e-12)
        assert eta_ode <= eta_ub + 1e-7, f"Upper bound violated: ODE={eta_ode} > UB={eta_ub}"

    # Verify explicit ceiling helper monotonicity
    assert compute_delta_g_max(350.0, 0.80) < compute_delta_g_max(350.0, 0.50)
    assert compute_eyring_ceiling(350.0, 3600.0, 0.80) < compute_apex_ceiling(350.0, 3600.0, 0.80)


def test_try_again_at_5_catalytic_self_correction_loop() -> None:
    stoich = np.array(
        [
            [-1.0, 0.0, 0.0, -1.0],
            [1.0, -1.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    # True potentials have a destabilized intermediate (+36 kJ/mol) + curl noise + Gibbs violation
    mu_true = np.array([22_000.0, 36_000.0, 29_000.0, -25_000.0])
    dg_raw = stoich.T @ mu_true + np.array([14_000.0, -9_000.0, 5_000.0, -18_000.0])
    bar_raw = np.maximum(90_000.0, np.maximum(0.0, dg_raw) + 80_000.0)

    initial = CatalyticCycleProposal(
        components=2,
        phases=5,  # Overconstrained isobaric phases (F = 2 - 5 + 1 = -2 < 0)
        non_isobaric=False,
        temp_k=310.0,
        t_max_s=3600.0,
        eta_min=0.75,
        stoich_matrix=stoich,
        dg_raw_j_mol=dg_raw,
        barriers_fwd_raw_j_mol=bar_raw,
        pathway_edge_indices=(0, 1, 2),
        max_temp_k=420.0,
    )
    loop = TryAgainCatalyticDiscoverer(max_rounds=5)
    result = loop.run(initial)
    assert result.converged is True
    assert result.turns_used <= 5
    assert result.final_conversion_eta >= 0.75
    codes = [rec.violation_code for rec in result.history]
    assert codes[0] == "GIBBS_PHASE_OVERCONSTRAINED"
    assert "CYCLE_CURL_VIOLATION" in codes
    assert result.history[-1].ode_verified is True
    assert check_gibbs_phase_rule(
        result.final_proposal.components,
        result.final_proposal.phases,
        result.final_proposal.non_isobaric,
    )


def test_10500_step_network_benchmark_exceeds_140x_with_zero_missed_pathways(capsys) -> None:
    summary = run_benchmark(seed=20261205)
    assert summary["network"]["n_elementary_steps"] >= 10_000
    assert summary["hodge_cycle_closure"]["raw_max_cycle_curl_j_mol"] > 40_000.0
    assert summary["hodge_cycle_closure"]["exact_max_cycle_curl_j_mol"] < 1e-9
    assert summary["accuracy"]["viable_pathways_baseline"] >= 6
    assert summary["accuracy"]["missed_viable_pathways"] == 0
    assert summary["accuracy"]["false_positive_pathways"] == 0
    assert summary["discovery_speedup"]["ode_eval_speedup_x"] >= 140.0
    assert summary["discovery_speedup"]["wall_clock_speedup_x"] >= 140.0
    assert summary["try_again_at_5"]["recovery_rate_pct"] == 100.0

    # Also verify CLI entrypoint on a compact invocation
    rc = cli_main(["--species", "80", "--steps", "400", "--queries", "2", "--max-depth", "3"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_elementary_steps"] == 400
    assert out["exact_max_cycle_curl_j_mol"] < 1e-9
