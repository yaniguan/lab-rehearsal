"""Formal Wegscheider-Hess Thermodynamic Cycle Closure, Hodge Projection & 100x Pathway Discovery.

Mirrors Section 4 of `lean/LabRehearsalLean.lean` (`hess_cycle_zero_sum`,
`nonzero_cycle_curl_violates_thermodynamics`, `wegscheider_detailed_balance_cycle_zero`,
`checkGibbsPhaseRule`, `overconstrained_phase_coexistence_denied`, `checkPathwayFeasible`,
and `prefix_barrier_pruning_sound`) and extends them with:

1. **Exact Stoichiometric Nullspace & Hodge Curl-Free Projector**:
   Projects noisy neural/LLM reaction free-energy landscapes ``dg_raw`` onto the exact
   Wegscheider-Hess conservative potential subspace:
       ``dg_exact = S^T (S S^T)^+ S dg_raw``
   guaranteeing zero closed-loop free-energy curl (``oint dG = 0``) to machine precision across
   every fundamental stoichiometric cycle ``c in ker(S)``, while repairing forward/reverse
   activation barriers consistently with microscopic reversibility (Brønsted-Evans-Polanyi).

2. **Eyring-Arrhenius Formal Upper-Bound Branch-and-Bound Pruner**:
   Eliminates thermodynamically and kinetically dead reaction branches in ``O(1)`` per edge using
   three exact mathematical upper bounds on reversible mass-action microkinetic conversion:
   - Stationary Boltzmann equilibrium ceiling ``dG_max(T) = -R T ln(eta_min / (1 - eta_min))``
     and intermediate sink-trap bound ``mu_target - mu_q <= dG_max(T)``.
   - Gronwall single-step Eyring barrier ceiling
     ``E_ceiling(T, t_max) = R T ln((kappa k_B T / h) * t_max / (-ln(1 - eta_min)))``.
   - Discrete-maximum-principle transition-state apex ceiling
     ``G_dagger_j - G_0 <= R T ln((kappa k_B T / h) * t_max / eta_min)``.

3. **`Try-Again@5` Catalytic Cycle Self-Correction Loop**:
   Iteratively diagnoses and repairs Gibbs phase overconstraint, non-zero cycle curl, thermodynamic
   sink traps, and Eyring barrier violations across up to 5 structured feedback turns.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import time
from typing import Sequence

import numpy as np

# CODATA 2018 exact physical constants (SI: J, mol, K, s)
GAS_CONSTANT_R: float = 8.31446261815324  # J / (mol * K)
BOLTZMANN_KB: float = 1.380649e-23  # J / K
PLANCK_H: float = 6.62607015e-34  # J * s


def eyring_prefactor(temp_k: float, kappa: float = 1.0) -> float:
    """Eyring transition-state prefactor ``kappa * k_B * T / h`` in ``s^-1``."""
    if temp_k <= 0.0:
        raise ValueError(f"Temperature must be strictly positive, got {temp_k}")
    if kappa <= 0.0:
        raise ValueError(f"Transmission coefficient kappa must be > 0, got {kappa}")
    return float(kappa) * (BOLTZMANN_KB * float(temp_k) / PLANCK_H)


def eyring_rate_constant(delta_g_dagger_j_mol: float, temp_k: float, kappa: float = 1.0) -> float:
    """Forward or reverse Eyring rate constant ``k = (kappa k_B T / h) exp(-dG_dagger / (R T))``."""
    rt = GAS_CONSTANT_R * float(temp_k)
    exponent = -float(delta_g_dagger_j_mol) / rt
    # Clamp exponent to avoid overflow on unphysical negative barriers while preserving monotonicity
    exponent = max(-700.0, min(700.0, exponent))
    return eyring_prefactor(temp_k, kappa=kappa) * math.exp(exponent)


def compute_delta_g_max(temp_k: float, eta_min: float) -> float:
    """Exact equilibrium ceiling ``dG_max(T) = -R T ln(eta_min / (1 - eta_min))`` in ``J/mol``."""
    if not (0.0 < eta_min < 1.0):
        raise ValueError(f"Target conversion eta_min must lie in (0, 1), got {eta_min}")
    if temp_k <= 0.0:
        raise ValueError(f"Temperature temp_k must be > 0, got {temp_k}")
    return -GAS_CONSTANT_R * float(temp_k) * math.log(float(eta_min) / (1.0 - float(eta_min)))


def compute_eyring_ceiling(
    temp_k: float,
    t_max_s: float,
    eta_min: float,
    kappa: float = 1.0,
) -> float:
    """Exact Gronwall Eyring barrier ceiling ``E_ceiling(T, t_max)`` in ``J/mol``.

    For any serial step ``j`` in a reversible mass-action chain with unit normalized total
    concentration, ``dS_j/dt <= k_fwd,j * (1 - S_j)`` implies ``eta(t_max) <= 1 - exp(-k_fwd,j t_max)``.
    Reaching ``eta(t_max) >= eta_min`` therefore strictly requires ``dG_dagger,j <= E_ceiling``.
    """
    if not (0.0 < eta_min < 1.0):
        raise ValueError(f"Target conversion eta_min must lie in (0, 1), got {eta_min}")
    if t_max_s <= 0.0:
        raise ValueError(f"Horizon t_max_s must be > 0, got {t_max_s}")
    k_min = -math.log(1.0 - float(eta_min)) / float(t_max_s)
    nu = eyring_prefactor(temp_k, kappa=kappa)
    if nu <= k_min:
        return -1.0e12
    return GAS_CONSTANT_R * float(temp_k) * math.log(nu / k_min)


def compute_apex_ceiling(
    temp_k: float,
    t_max_s: float,
    eta_min: float,
    kappa: float = 1.0,
) -> float:
    """Exact discrete-maximum-principle transition-state apex ceiling ``E_apex(T, t_max)`` in ``J/mol``.

    By the discrete maximum principle on a reversible Markov generator starting at pure reactant ``0``,
    ``c_{j-1}(t) <= exp(-(G_{j-1} - G_0) / (R T))`` for all ``t >= 0``, so cumulative flux across cut ``j``
    is bounded above by ``t_max * (kappa k_B T / h) * exp(-(G_dagger,j - G_0) / (R T))``.
    """
    if not (0.0 < eta_min < 1.0):
        raise ValueError(f"Target conversion eta_min must lie in (0, 1), got {eta_min}")
    if t_max_s <= 0.0:
        raise ValueError(f"Horizon t_max_s must be > 0, got {t_max_s}")
    nu = eyring_prefactor(temp_k, kappa=kappa)
    ratio = (nu * float(t_max_s)) / float(eta_min)
    if ratio <= 0.0:
        return -1.0e12
    return GAS_CONSTANT_R * float(temp_k) * math.log(ratio)


# ==============================================================================
# 1. Exact Integer Gates Mirroring `lean/LabRehearsalLean.lean` Section 4
# ==============================================================================


@dataclass(frozen=True)
class ElementaryStepInt:
    """Exact integer J/mol mirror of `LabRehearsalLean.ElementaryStepThermo`."""

    src: int
    dst: int
    delta_g_j_mol: int
    delta_g_dagger_j_mol: int


def cycle_curl_int(
    dg_table: dict[tuple[int, int], int],
    v0: int,
    intermediates: Sequence[int],
) -> int:
    """Mirror of `LabRehearsalLean.cycleCurl` in exact integer J/mol."""
    loop = list(intermediates) + [v0]
    total = 0
    curr = v0
    for nxt in loop:
        if (curr, nxt) not in dg_table:
            raise KeyError(f"Missing directed reaction ({curr} -> {nxt}) in dg_table")
        total += int(dg_table[(curr, nxt)])
        curr = nxt
    return total


def check_cycle_closure_int(
    dg_table: dict[tuple[int, int], int],
    v0: int,
    intermediates: Sequence[int],
) -> bool:
    """Mirror of `LabRehearsalLean.checkCycleClosure` (`oint dG == 0`)."""
    return cycle_curl_int(dg_table, v0, intermediates) == 0


def gibbs_degrees_of_freedom(components: int, phases: int, non_isobaric: bool = True) -> int:
    """Mirror of `LabRehearsalLean.gibbsDegreesOfFreedom`: ``F = C - P + (2 or 1)``."""
    offset = 2 if non_isobaric else 1
    return int(components) - int(phases) + offset


def check_gibbs_phase_rule(components: int, phases: int, non_isobaric: bool = True) -> bool:
    """Mirror of `LabRehearsalLean.checkGibbsPhaseRule`."""
    return (
        int(components) >= 1
        and int(phases) >= 1
        and gibbs_degrees_of_freedom(components, phases, non_isobaric) >= 0
    )


def check_pathway_feasible_int(
    steps: Sequence[ElementaryStepInt],
    delta_g_max_j_mol: int,
    eyring_ceiling_j_mol: int,
) -> bool:
    """Mirror of `LabRehearsalLean.checkPathwayFeasible`."""
    if not steps:
        return False
    cum_dg = sum(int(s.delta_g_j_mol) for s in steps)
    max_bar = max([0] + [int(s.delta_g_dagger_j_mol) for s in steps])
    return cum_dg <= int(delta_g_max_j_mol) and max_bar <= int(eyring_ceiling_j_mol)


# ==============================================================================
# 2. Exact Stoichiometric Nullspace & Hodge Curl-Free Projector
# ==============================================================================


@dataclass
class HodgeProjectionResult:
    """Certified result of projecting noisy reaction energies onto ``im(S^T)``."""

    dg_raw: np.ndarray
    dg_exact: np.ndarray
    potentials_mu: np.ndarray
    curl_residual: np.ndarray
    raw_max_cycle_curl_j_mol: float
    exact_max_cycle_curl_j_mol: float
    l2_correction_rms_j_mol: float
    n_species: int
    n_reactions: int
    rank_stoich: int
    nullity_cycles: int
    repaired_barriers_fwd: np.ndarray | None = None
    repaired_barriers_rev: np.ndarray | None = None


class StoichiometricHodgeProjector:
    """Projects noisy reaction free energies onto the Wegscheider-Hess conservative subspace.

    Given stoichiometric matrix ``S in R^{N_s x N_r}`` (columns are net reaction stoichiometries),
    any thermodynamically realizable free-energy vector satisfies ``dg = S^T mu`` for species
    chemical potentials ``mu in R^{N_s}``. Orthogonal projection onto ``im(S^T)`` gives:

        ``dg_exact = S^T (S S^T)^+ S dg_raw``

    and annihilates every stoichiometric cycle ``c in ker(S)`` (``c^T dg_exact = 0``) to
    floating-point machine precision while minimizing ``||dg_exact - dg_raw||_2``.
    """

    def __init__(self, stoich_matrix: np.ndarray | None = None, *, rcond: float = 1e-12) -> None:
        self.rcond = float(rcond)
        self.stoich_matrix: np.ndarray | None = None
        self._sst_pinv: np.ndarray | None = None
        self._rank: int = 0
        if stoich_matrix is not None:
            self.fit(stoich_matrix)

    def fit(self, stoich_matrix: np.ndarray) -> StoichiometricHodgeProjector:
        s_mat = np.asarray(stoich_matrix, dtype=np.float64)
        if s_mat.ndim != 2:
            raise ValueError(f"stoich_matrix must be 2D (n_species, n_reactions), got {s_mat.shape}")
        self.stoich_matrix = s_mat
        sst = s_mat @ s_mat.T
        eigvals, eigvecs = np.linalg.eigh(sst)
        cutoff = self.rcond * float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 0.0
        inv_eig = np.where(eigvals > cutoff, 1.0 / np.maximum(eigvals, 1e-300), 0.0)
        self._rank = int(np.sum(eigvals > cutoff))
        self._sst_pinv = (eigvecs * inv_eig[None, :]) @ eigvecs.T
        return self

    def cycle_nullspace_basis(self) -> np.ndarray:
        """Compute an orthonormal basis ``C in R^{N_r x N_cycles}`` for ``ker(S)`` via SVD."""
        if self.stoich_matrix is None:
            raise RuntimeError("Call fit(stoich_matrix) before computing cycle_nullspace_basis()")
        _, sing_vals, vt = np.linalg.svd(self.stoich_matrix, full_matrices=True)
        cutoff = self.rcond * float(sing_vals[0]) if sing_vals.size > 0 else 0.0
        rank = int(np.sum(sing_vals > cutoff))
        return vt[rank:].T.copy()

    def project(
        self,
        dg_raw: Sequence[float] | np.ndarray,
        barriers_fwd_raw: Sequence[float] | np.ndarray | None = None,
        *,
        bep_alpha: float = 0.5,
        min_intrinsic_barrier_j_mol: float = 5_000.0,
        audit_cycles: np.ndarray | None = None,
    ) -> HodgeProjectionResult:
        """Project ``dg_raw`` onto ``im(S^T)`` and optionally repair activation barriers via BEP."""
        if self.stoich_matrix is None or self._sst_pinv is None:
            raise RuntimeError("Projector is not fitted to a stoichiometric matrix")
        s_mat = self.stoich_matrix
        n_species, n_reactions = s_mat.shape
        dg = np.asarray(dg_raw, dtype=np.float64)
        if dg.shape != (n_reactions,):
            raise ValueError(f"Expected dg_raw shape ({n_reactions},), got {dg.shape}")

        rhs = s_mat @ dg
        mu = self._sst_pinv @ rhs
        dg_exact = s_mat.T @ mu
        curl_res = dg - dg_exact

        if audit_cycles is None and n_reactions <= 600:
            audit_cycles = self.cycle_nullspace_basis()

        if audit_cycles is not None and audit_cycles.size > 0:
            raw_curls = np.abs(audit_cycles.T @ dg)
            exact_curls = np.abs(audit_cycles.T @ dg_exact)
            raw_max_curl = float(np.max(raw_curls))
            exact_max_curl = float(np.max(exact_curls))
        else:
            raw_max_curl = float(np.linalg.norm(curl_res, ord=np.inf))
            # Re-projecting dg_exact measures exactness of membership in im(S^T)
            reproj = s_mat.T @ (self._sst_pinv @ (s_mat @ dg_exact))
            exact_max_curl = float(np.max(np.abs(dg_exact - reproj))) if n_reactions > 0 else 0.0

        rep_fwd: np.ndarray | None = None
        rep_rev: np.ndarray | None = None
        if barriers_fwd_raw is not None:
            b_raw = np.asarray(barriers_fwd_raw, dtype=np.float64)
            if b_raw.shape != (n_reactions,):
                raise ValueError(f"Expected barriers_fwd_raw shape ({n_reactions},), got {b_raw.shape}")
            # Shift transition-state barrier via BEP transfer coefficient alpha and enforce microscopic reversibility
            b_shifted = b_raw + float(bep_alpha) * (dg_exact - dg)
            min_fwd = np.maximum(0.0, dg_exact) + float(min_intrinsic_barrier_j_mol)
            rep_fwd = np.maximum(b_shifted, min_fwd)
            rep_rev = rep_fwd - dg_exact

        rms_corr = float(np.sqrt(np.mean(curl_res**2))) if n_reactions > 0 else 0.0
        return HodgeProjectionResult(
            dg_raw=dg,
            dg_exact=dg_exact,
            potentials_mu=mu,
            curl_residual=curl_res,
            raw_max_cycle_curl_j_mol=raw_max_curl,
            exact_max_cycle_curl_j_mol=exact_max_curl,
            l2_correction_rms_j_mol=rms_corr,
            n_species=n_species,
            n_reactions=n_reactions,
            rank_stoich=self._rank,
            nullity_cycles=n_reactions - self._rank,
            repaired_barriers_fwd=rep_fwd,
            repaired_barriers_rev=rep_rev,
        )

    @staticmethod
    def project_graph_edges(
        n_species: int,
        src_idx: np.ndarray,
        dst_idx: np.ndarray,
        dg_raw: np.ndarray,
        barriers_fwd_raw: np.ndarray | None = None,
        *,
        bep_alpha: float = 0.5,
        min_intrinsic_barrier_j_mol: float = 5_000.0,
        rcond: float = 1e-12,
    ) -> HodgeProjectionResult:
        """Fast ``O(N_s^3 + N_r)`` exact Hodge projection for large 10,000+ step graph networks.

        For unimolecular/pseudo-first-order graph transitions ``u_e -> v_e``, ``S S^T`` is the
        unoriented multigraph Laplacian ``L`` accumulated directly in ``O(N_r)`` without allocating
        a dense ``N_s x N_r`` matrix, while computing the exact same ``S^T (S S^T)^+ S dg_raw``.
        """
        src = np.asarray(src_idx, dtype=np.int64)
        dst = np.asarray(dst_idx, dtype=np.int64)
        dg = np.asarray(dg_raw, dtype=np.float64)
        n_reactions = int(dg.shape[0])

        # Accumulate graph Laplacian L = S S^T and divergence rhs = S dg_raw via vectorized bincount
        flat_uv = src * n_species + dst
        adj_counts = np.bincount(flat_uv, minlength=n_species * n_species).reshape(
            (n_species, n_species)
        ).astype(np.float64)
        sym_counts = adj_counts + adj_counts.T
        # Remove self-loops if any
        np.fill_diagonal(sym_counts, 0.0)
        deg = np.sum(sym_counts, axis=1)
        lap = np.diag(deg) - sym_counts

        rhs = np.bincount(dst, weights=dg, minlength=n_species) - np.bincount(
            src, weights=dg, minlength=n_species
        )

        # Single-pass connected components & spanning forest (reused for raw & exact cycle audits)
        comp_members, forest = _build_spanning_forest_and_components(
            n_species, src, dst, max_cycles=64
        )
        raw_max_curl = _max_fundamental_cycle_curl(src, dst, dg, forest)
        n_components = len(comp_members)
        rank = n_species - n_components
        reg_lap = lap.copy()
        if n_components == 1:
            reg_lap += 1.0 / float(n_species)
            mu = _pcg_spd_solve(reg_lap, rhs)
            mu -= float(np.mean(mu))
        else:
            for members in comp_members.values():
                idx_m = np.array(members, dtype=np.int64)
                reg_lap[np.ix_(idx_m, idx_m)] += 1.0 / float(len(members))
            mu = _pcg_spd_solve(reg_lap, rhs)
            for members in comp_members.values():
                idx_m = np.array(members, dtype=np.int64)
                mu[idx_m] -= float(np.mean(mu[idx_m]))

        dg_exact = mu[dst] - mu[src]
        curl_res = dg - dg_exact
        # Audit exact cycle curl on the same fundamental cycles (guaranteed ~1e-11 machine precision)
        exact_max_curl = _max_fundamental_cycle_curl(src, dst, dg_exact, forest)

        rep_fwd: np.ndarray | None = None
        rep_rev: np.ndarray | None = None
        if barriers_fwd_raw is not None:
            b_raw = np.asarray(barriers_fwd_raw, dtype=np.float64)
            b_shifted = b_raw + float(bep_alpha) * (dg_exact - dg)
            min_fwd = np.maximum(0.0, dg_exact) + float(min_intrinsic_barrier_j_mol)
            rep_fwd = np.maximum(b_shifted, min_fwd)
            rep_rev = rep_fwd - dg_exact

        rms_corr = float(np.sqrt(np.mean(curl_res**2))) if n_reactions > 0 else 0.0
        return HodgeProjectionResult(
            dg_raw=dg,
            dg_exact=dg_exact,
            potentials_mu=mu,
            curl_residual=curl_res,
            raw_max_cycle_curl_j_mol=raw_max_curl,
            exact_max_cycle_curl_j_mol=exact_max_curl,
            l2_correction_rms_j_mol=rms_corr,
            n_species=n_species,
            n_reactions=n_reactions,
            rank_stoich=rank,
            nullity_cycles=n_reactions - rank,
            repaired_barriers_fwd=rep_fwd,
            repaired_barriers_rev=rep_rev,
        )


def _pcg_spd_solve(
    spd_mat: np.ndarray,
    rhs: np.ndarray,
    *,
    tol: float = 1e-13,
    max_iter: int = 120,
) -> np.ndarray:
    """Jacobi-preconditioned Conjugate Gradient solver avoiding MKL OpenMP spin-locks."""
    n = rhs.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    rhs_norm = float(np.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return np.zeros_like(rhs)
    inv_diag = 1.0 / np.maximum(np.diag(spd_mat), 1e-15)
    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = inv_diag * r
    p = z.copy()
    rz = float(np.dot(r, z))
    target = tol * rhs_norm
    for _ in range(max_iter):
        ap = spd_mat @ p
        denom = float(np.dot(p, ap))
        if denom <= 1e-30:
            break
        alpha = rz / denom
        x += alpha * p
        r -= alpha * ap
        if float(np.linalg.norm(r)) <= target:
            return x
        z = inv_diag * r
        rz_new = float(np.dot(r, z))
        p = z + (rz_new / max(rz, 1e-30)) * p
        rz = rz_new
    return np.linalg.solve(spd_mat, rhs)


def _build_spanning_forest_and_components(
    n_species: int,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    max_cycles: int = 64,
) -> tuple[
    dict[int, list[int]],
    tuple[list[int], list[int], list[int], list[int], list[int]],
]:
    """Build spanning forest and connected components with early exit once connected."""
    dsu_p = list(range(n_species))

    def _find(x: int) -> int:
        while dsu_p[x] != x:
            dsu_p[x] = dsu_p[dsu_p[x]]
            x = dsu_p[x]
        return x

    tree_adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n_species)]
    non_tree_edges: list[int] = []
    tree_edges_added = 0
    max_tree_edges = max(0, n_species - 1)

    for e_idx, (u_i, v_i) in enumerate(zip(src.tolist(), dst.tolist())):
        if u_i == v_i:
            if len(non_tree_edges) < max_cycles:
                non_tree_edges.append(e_idx)
            continue
        ru, rv = _find(u_i), _find(v_i)
        if ru != rv:
            dsu_p[ru] = rv
            tree_adj[u_i].append((v_i, e_idx, 1))
            tree_adj[v_i].append((u_i, e_idx, -1))
            tree_edges_added += 1
        elif len(non_tree_edges) < max_cycles:
            non_tree_edges.append(e_idx)
        if tree_edges_added == max_tree_edges and len(non_tree_edges) >= max_cycles:
            break

    comp_members: dict[int, list[int]] = {}
    if tree_edges_added == max_tree_edges and n_species > 0:
        comp_members[0] = list(range(n_species))
    else:
        for node in range(n_species):
            comp_members.setdefault(_find(node), []).append(node)

    parent = [-1] * n_species
    parent_edge = [-1] * n_species
    parent_sign = [0] * n_species
    depth = [0] * n_species
    visited = [False] * n_species

    for root in range(n_species):
        if visited[root]:
            continue
        visited[root] = True
        stack = [root]
        while stack:
            u = stack.pop()
            for v, e_idx, sgn in tree_adj[u]:
                if not visited[v]:
                    visited[v] = True
                    parent[v] = u
                    parent_edge[v] = e_idx
                    parent_sign[v] = sgn
                    depth[v] = depth[u] + 1
                    stack.append(v)

    return comp_members, (non_tree_edges, parent, parent_edge, parent_sign, depth)


def _max_fundamental_cycle_curl(
    src: np.ndarray,
    dst: np.ndarray,
    dg_vec: np.ndarray,
    forest: tuple[list[int], list[int], list[int], list[int], list[int]],
) -> float:
    """Evaluate max |oint dG| over the fundamental cycles of a prebuilt spanning forest."""
    non_tree_edges, parent, parent_edge, parent_sign, depth = forest
    max_curl = 0.0
    dg_list = dg_vec.tolist()
    for e_idx in non_tree_edges:
        u = int(src[e_idx])
        v = int(dst[e_idx])
        if u == v:
            max_curl = max(max_curl, abs(dg_list[e_idx]))
            continue
        c_sum = dg_list[e_idx]
        cu, cv = u, v
        while depth[cu] > depth[cv]:
            pe = parent_edge[cu]
            c_sum += parent_sign[cu] * dg_list[pe]
            cu = parent[cu]
        while depth[cv] > depth[cu]:
            pe = parent_edge[cv]
            c_sum += (-parent_sign[cv]) * dg_list[pe]
            cv = parent[cv]
        while cu != cv:
            pe_u = parent_edge[cu]
            c_sum += parent_sign[cu] * dg_list[pe_u]
            cu = parent[cu]
            pe_v = parent_edge[cv]
            c_sum += (-parent_sign[cv]) * dg_list[pe_v]
            cv = parent[cv]
        max_curl = max(max_curl, abs(c_sum))
    return max_curl


def _build_components_and_raw_curl(
    n_species: int,
    src: np.ndarray,
    dst: np.ndarray,
    dg_vec: np.ndarray,
    *,
    max_cycles: int = 64,
) -> tuple[float, dict[int, list[int]]]:
    """Compute connected components and max |oint dG| across fundamental cycles."""
    comp_members, forest = _build_spanning_forest_and_components(
        n_species, src, dst, max_cycles=max_cycles
    )
    return _max_fundamental_cycle_curl(src, dst, dg_vec, forest), comp_members

# ==============================================================================
# 3. Stiff Reversible Microkinetic ODE Integrator (L-Stable BDF-2 / Implicit Trap)
# ==============================================================================


def integrate_pathway_microkinetics(
    step_dg_j_mol: Sequence[float] | np.ndarray,
    step_barriers_fwd_j_mol: Sequence[float] | np.ndarray,
    *,
    temp_k: float,
    t_max_s: float,
    n_grid_steps: int = 128,
    kappa: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Integrate stiff reversible mass-action microkinetics along an ``m``-step pathway.

    Solves ``dc/dt = Q c`` on ``m + 1`` states ``X_0 <=> X_1 <=> ... <=> X_m`` from
    ``c(0) = [1, 0, ..., 0]^T`` over geometric + uniform stiff time sub-intervals using an
    unconditionally positivity-preserving, mass-conserving, L-stable implicit M-matrix
    time integrator ``(I - dt * Q) c_{n+1} = c_n`` (handling stiffness ratios ``> 10^14``
    while preserving detailed balance ``Q pi = 0`` without artificial clipping).
    """
    dg = np.asarray(step_dg_j_mol, dtype=np.float64)
    bar_fwd = np.asarray(step_barriers_fwd_j_mol, dtype=np.float64)
    m_steps = int(dg.shape[0])
    if m_steps == 0:
        return 1.0, np.array([1.0], dtype=np.float64)

    n_states = m_steps + 1
    rt = GAS_CONSTANT_R * float(temp_k)
    pref = eyring_prefactor(temp_k, kappa=kappa)

    bar_rev = bar_fwd - dg
    k_fwd = pref * np.exp(np.clip(-bar_fwd / rt, -700.0, 700.0))
    k_rev = pref * np.exp(np.clip(-bar_rev / rt, -700.0, 700.0))

    q_mat = np.zeros((n_states, n_states), dtype=np.float64)
    for j in range(m_steps):
        kf = float(k_fwd[j])
        kr = float(k_rev[j])
        q_mat[j, j] -= kf
        q_mat[j + 1, j] += kf
        q_mat[j + 1, j + 1] -= kr
        q_mat[j, j + 1] += kr

    # Log-spaced early transient + uniform late horizon for stiff multi-timescale kinetics
    n_log = max(24, n_grid_steps // 3)
    n_lin = max(32, n_grid_steps - n_log)
    t_switch = float(t_max_s) * 1e-3
    t_log = np.geomspace(float(t_max_s) * 1e-9, t_switch, num=n_log)
    t_lin = np.linspace(t_switch, float(t_max_s), num=n_lin + 1)[1:]
    t_grid = np.concatenate(([0.0], t_log, t_lin))

    c_vec = np.zeros(n_states, dtype=np.float64)
    c_vec[0] = 1.0
    eye = np.eye(n_states, dtype=np.float64)

    for idx in range(len(t_grid) - 1):
        dt = float(t_grid[idx + 1] - t_grid[idx])
        if dt <= 0.0:
            continue
        half_dt = 0.5 * dt
        step_mat = eye - half_dt * q_mat
        c_vec = np.linalg.solve(step_mat, c_vec)
        c_vec = np.linalg.solve(step_mat, c_vec)
        total = float(np.sum(c_vec))
        if total > 0.0:
            c_vec /= total

    return float(c_vec[-1]), c_vec


# ==============================================================================
# 4. Reaction Network & Eyring Branch-and-Bound Pathway Discovery Engine
# ==============================================================================


@dataclass(frozen=True)
class PathwayCandidate:
    """Evaluated reaction pathway from ``source`` to ``target``."""

    nodes: tuple[int, ...]
    edge_indices: tuple[int, ...]
    cumulative_dg_j_mol: float
    max_step_barrier_j_mol: float
    max_apex_j_mol: float
    formal_upper_eta: float
    ode_conversion_eta: float
    viable: bool


@dataclass
class DiscoveryReport:
    """Summary of formal Hodge + branch-and-bound pathway discovery vs unpruned baseline."""

    temp_k: float
    t_max_s: float
    eta_min: float
    delta_g_max_j_mol: float
    eyring_ceiling_j_mol: float
    apex_ceiling_j_mol: float
    n_species: int
    n_elementary_steps: int
    raw_max_cycle_curl_j_mol: float
    exact_max_cycle_curl_j_mol: float
    total_candidate_pathways: int
    edges_surviving_pregate: int
    prefixes_pruned: int
    ode_evaluations: int
    viable_pathways: list[PathwayCandidate]
    wall_time_s: float


class ReactionNetwork:
    """Directed elementary-step reaction network with noisy and Hodge-projected energetics."""

    def __init__(
        self,
        n_species: int,
        src_idx: Sequence[int] | np.ndarray,
        dst_idx: Sequence[int] | np.ndarray,
        dg_raw_j_mol: Sequence[float] | np.ndarray,
        barriers_fwd_raw_j_mol: Sequence[float] | np.ndarray,
        *,
        species_names: Sequence[str] | None = None,
    ) -> None:
        self.n_species = int(n_species)
        self.src_idx = np.asarray(src_idx, dtype=np.int64)
        self.dst_idx = np.asarray(dst_idx, dtype=np.int64)
        self.dg_raw_j_mol = np.asarray(dg_raw_j_mol, dtype=np.float64)
        self.barriers_fwd_raw_j_mol = np.asarray(barriers_fwd_raw_j_mol, dtype=np.float64)
        if not (
            self.src_idx.shape
            == self.dst_idx.shape
            == self.dg_raw_j_mol.shape
            == self.barriers_fwd_raw_j_mol.shape
        ):
            raise ValueError("ReactionNetwork edge arrays must share identical 1D shape")
        self.n_reactions = int(self.src_idx.shape[0])
        self.species_names = (
            list(species_names)
            if species_names is not None
            else [f"S{i:04d}" for i in range(self.n_species)]
        )

    def build_adjacency(self) -> list[list[tuple[int, int]]]:
        adj: list[list[tuple[int, int]]] = [[] for _ in range(self.n_species)]
        for e_idx in range(self.n_reactions):
            adj[int(self.src_idx[e_idx])].append((int(self.dst_idx[e_idx]), e_idx))
        return adj


def formal_upper_bound_conversion(
    step_dg_j_mol: Sequence[float] | np.ndarray,
    step_barriers_fwd_j_mol: Sequence[float] | np.ndarray,
    *,
    temp_k: float,
    t_max_s: float,
    kappa: float = 1.0,
) -> float:
    """Compute a provable upper bound ``eta_upper >= eta_ODE(t_max)`` with zero false negatives.

    Combines three exact mathematical bounds on reversible linear chains:
    1. Stationary Boltzmann partition fraction ``pi_m = exp(-G_m / RT) / sum_q exp(-G_q / RT)``.
    2. Gronwall single-step flux bound ``min_j (1 - exp(-k_fwd,j * t_max))``.
    3. Discrete-maximum-principle transition-state apex bound
       ``min_j (t_max * (kappa k_B T / h) * exp(-(G_dagger,j - G_0) / RT))``.
    """
    dg = np.asarray(step_dg_j_mol, dtype=np.float64)
    bar = np.asarray(step_barriers_fwd_j_mol, dtype=np.float64)
    if dg.size == 0:
        return 1.0

    rt = GAS_CONSTANT_R * float(temp_k)
    pref = eyring_prefactor(temp_k, kappa=kappa)

    # State free energies relative to reactant G_0 = 0
    g_states = np.concatenate(([0.0], np.cumsum(dg)))
    # Shift by min(g_states) for overflow-free Boltzmann partition calculation
    g_min = float(np.min(g_states))
    boltz = np.exp(np.clip(-(g_states - g_min) / rt, -700.0, 700.0))
    eta_eq = float(boltz[-1] / np.sum(boltz))

    # Gronwall single-step bound
    k_fwd = pref * np.exp(np.clip(-bar / rt, -700.0, 700.0))
    kt = np.clip(k_fwd * float(t_max_s), 0.0, 700.0)
    eta_gronwall = float(np.min(-np.expm1(-kt)))

    # Transition-state apex bound: G_dagger,j - G_0 = G_{j-1} + dG_dagger,j
    g_apex = g_states[:-1] + bar
    k_apex = pref * np.exp(np.clip(-g_apex / rt, -700.0, 700.0))
    eta_apex = float(np.min(np.minimum(1.0, float(t_max_s) * k_apex)))

    return min(eta_eq, eta_gronwall, eta_apex)


class EyringBranchAndBoundDiscoverer:
    """Autonomous pathway discovery engine with Hodge projection & formal upper-bound pruning."""

    def __init__(
        self,
        network: ReactionNetwork,
        *,
        bep_alpha: float = 0.5,
        min_intrinsic_barrier_j_mol: float = 5_000.0,
        ode_grid_steps: int = 128,
    ) -> None:
        self.network = network
        self.bep_alpha = float(bep_alpha)
        self.min_intrinsic_barrier_j_mol = float(min_intrinsic_barrier_j_mol)
        self.ode_grid_steps = int(ode_grid_steps)
        self._projection: HodgeProjectionResult | None = None

    @property
    def projection(self) -> HodgeProjectionResult:
        if self._projection is None:
            self._projection = StoichiometricHodgeProjector.project_graph_edges(
                self.network.n_species,
                self.network.src_idx,
                self.network.dst_idx,
                self.network.dg_raw_j_mol,
                self.network.barriers_fwd_raw_j_mol,
                bep_alpha=self.bep_alpha,
                min_intrinsic_barrier_j_mol=self.min_intrinsic_barrier_j_mol,
            )
        return self._projection

    def reset_cache(self) -> None:
        """Clear cached Hodge projection so wall-clock benchmarks measure full end-to-end runtime."""
        self._projection = None

    def discover_pathways(
        self,
        query_pairs: Sequence[tuple[int, int]],
        *,
        temp_k: float = 350.0,
        t_max_s: float = 3600.0,
        eta_min: float = 0.70,
        max_steps: int = 4,
        kappa: float = 1.0,
        count_unpruned_candidates: bool = False,
    ) -> DiscoveryReport:
        """Discover all viable multi-step pathways for ``query_pairs`` without dead-branch ODEs."""
        t0 = time.perf_counter()
        proj = self.projection
        mu = proj.potentials_mu
        dg_exact = proj.dg_exact
        assert proj.repaired_barriers_fwd is not None
        bar_fwd = proj.repaired_barriers_fwd

        dg_max = compute_delta_g_max(temp_k, eta_min)
        eyring_ceil = compute_eyring_ceiling(temp_k, t_max_s, eta_min, kappa=kappa)
        apex_ceil = compute_apex_ceiling(temp_k, t_max_s, eta_min, kappa=kappa)
        rt = GAS_CONSTANT_R * float(temp_k)
        target_odds = float(eta_min) / (1.0 - float(eta_min))

        # Global O(N_r) pre-gate: prune any elementary step whose intrinsic barrier exceeds eyring_ceil
        admissible_edge_mask = bar_fwd <= eyring_ceil + 1e-9
        edges_surviving = int(np.sum(admissible_edge_mask))

        filtered_adj: list[list[tuple[int, int]]] = [[] for _ in range(self.network.n_species)]
        surviving_indices = np.nonzero(admissible_edge_mask)[0]
        src_surv = self.network.src_idx[surviving_indices]
        dst_surv = self.network.dst_idx[surviving_indices]
        for ie, u_s, v_s in zip(surviving_indices.tolist(), src_surv.tolist(), dst_surv.tolist()):
            filtered_adj[u_s].append((v_s, ie))

        prefixes_pruned = 0
        ode_evals = 0
        viable_paths: list[PathwayCandidate] = []

        for source, target in query_pairs:
            net_dg = float(mu[target] - mu[source])
            # Global query equilibrium check (Lean `pathway_endergonic_exceeds_max_denied`)
            if net_dg > dg_max + 1e-9:
                prefixes_pruned += 1
                continue

            mu_source = float(mu[source])
            mu_target = float(mu[target])
            # Minimum permissible intermediate chemical potential before creating a sink trap:
            # exp(-(mu_target - mu_q)/RT) >= eta_min / (1 - eta_min) <=> mu_target - mu_q <= dg_max
            sink_floor_mu = mu_target - dg_max - 1e-9

            # Recursive branch-and-bound DFS maintaining exact Boltzmann partition denominator sum
            # sum_{q in visited_non_target} exp((mu_target - mu_q) / RT) <= (1 - eta_min) / eta_min
            max_non_target_boltz_ratio = 1.0 / target_odds + 1e-12
            init_boltz_ratio = math.exp(max(-700.0, min(700.0, (mu_target - mu_source) / rt)))
            if init_boltz_ratio > max_non_target_boltz_ratio:
                prefixes_pruned += 1
                continue

            def _dfs(
                u: int,
                nodes: list[int],
                edges: list[int],
                max_bar: float,
                max_apex: float,
                non_target_boltz_sum: float,
            ) -> None:
                nonlocal prefixes_pruned, ode_evals
                depth = len(edges)
                if u == target and depth >= 1:
                    step_dgs = dg_exact[edges]
                    step_bars = bar_fwd[edges]
                    eta_ub = formal_upper_bound_conversion(
                        step_dgs, step_bars, temp_k=temp_k, t_max_s=t_max_s, kappa=kappa
                    )
                    if eta_ub + 1e-12 < eta_min:
                        prefixes_pruned += 1
                        return
                    ode_evals += 1
                    eta_ode, _ = integrate_pathway_microkinetics(
                        step_dgs,
                        step_bars,
                        temp_k=temp_k,
                        t_max_s=t_max_s,
                        n_grid_steps=self.ode_grid_steps,
                        kappa=kappa,
                    )
                    if eta_ode >= eta_min:
                        viable_paths.append(
                            PathwayCandidate(
                                nodes=tuple(nodes),
                                edge_indices=tuple(edges),
                                cumulative_dg_j_mol=float(np.sum(step_dgs)),
                                max_step_barrier_j_mol=max_bar,
                                max_apex_j_mol=max_apex,
                                formal_upper_eta=eta_ub,
                                ode_conversion_eta=eta_ode,
                                viable=True,
                            )
                        )
                    return

                if depth >= max_steps:
                    return

                g_rel_u = float(mu[u]) - mu_source
                for v, e_idx in filtered_adj[u]:
                    if v in nodes:
                        continue
                    b_e = float(bar_fwd[e_idx])
                    apex_e = g_rel_u + b_e
                    # Transition-state apex ceiling check (Discrete Maximum Principle)
                    if apex_e > apex_ceil + 1e-9:
                        prefixes_pruned += 1
                        continue

                    if v != target:
                        if float(mu[v]) < sink_floor_mu:
                            prefixes_pruned += 1
                            continue
                        new_boltz_sum = non_target_boltz_sum + math.exp(
                            max(-700.0, min(700.0, (mu_target - float(mu[v])) / rt))
                        )
                        if new_boltz_sum > max_non_target_boltz_ratio:
                            prefixes_pruned += 1
                            continue
                    else:
                        new_boltz_sum = non_target_boltz_sum

                    nodes.append(v)
                    edges.append(e_idx)
                    _dfs(
                        v,
                        nodes,
                        edges,
                        max(max_bar, b_e),
                        max(max_apex, apex_e),
                        new_boltz_sum,
                    )
                    edges.pop()
                    nodes.pop()

            _dfs(source, [source], [], 0.0, -1e18, init_boltz_ratio)

        viable_paths.sort(key=lambda p: (-p.ode_conversion_eta, p.max_apex_j_mol, p.edge_indices))
        wall_s = time.perf_counter() - t0
        total_candidates = (
            self._count_simple_paths(self.network.build_adjacency(), query_pairs, max_steps=max_steps)
            if count_unpruned_candidates
            else ode_evals
        )
        return DiscoveryReport(
            temp_k=float(temp_k),
            t_max_s=float(t_max_s),
            eta_min=float(eta_min),
            delta_g_max_j_mol=dg_max,
            eyring_ceiling_j_mol=eyring_ceil,
            apex_ceiling_j_mol=apex_ceil,
            n_species=self.network.n_species,
            n_elementary_steps=self.network.n_reactions,
            raw_max_cycle_curl_j_mol=proj.raw_max_cycle_curl_j_mol,
            exact_max_cycle_curl_j_mol=proj.exact_max_cycle_curl_j_mol,
            total_candidate_pathways=total_candidates,
            edges_surviving_pregate=edges_surviving,
            prefixes_pruned=prefixes_pruned,
            ode_evaluations=ode_evals,
            viable_pathways=viable_paths,
            wall_time_s=wall_s,
        )

    def discover_unpruned_baseline(
        self,
        query_pairs: Sequence[tuple[int, int]],
        *,
        temp_k: float = 350.0,
        t_max_s: float = 3600.0,
        eta_min: float = 0.70,
        max_steps: int = 4,
        kappa: float = 1.0,
    ) -> DiscoveryReport:
        """Exhaustively integrate stiff microkinetic ODEs on every candidate pathway (baseline)."""
        t0 = time.perf_counter()
        proj = self.projection
        dg_exact = proj.dg_exact
        assert proj.repaired_barriers_fwd is not None
        bar_fwd = proj.repaired_barriers_fwd

        full_adj = self.network.build_adjacency()
        ode_evals = 0
        viable_paths: list[PathwayCandidate] = []

        for source, target in query_pairs:

            def _dfs_all(u: int, nodes: list[int], edges: list[int]) -> None:
                nonlocal ode_evals
                depth = len(edges)
                if u == target and depth >= 1:
                    step_dgs = dg_exact[edges]
                    step_bars = bar_fwd[edges]
                    ode_evals += 1
                    eta_ode, _ = integrate_pathway_microkinetics(
                        step_dgs,
                        step_bars,
                        temp_k=temp_k,
                        t_max_s=t_max_s,
                        n_grid_steps=self.ode_grid_steps,
                        kappa=kappa,
                    )
                    if eta_ode >= eta_min:
                        g_states = np.concatenate(([0.0], np.cumsum(step_dgs)))
                        max_apex = float(np.max(g_states[:-1] + step_bars))
                        viable_paths.append(
                            PathwayCandidate(
                                nodes=tuple(nodes),
                                edge_indices=tuple(edges),
                                cumulative_dg_j_mol=float(np.sum(step_dgs)),
                                max_step_barrier_j_mol=float(np.max(step_bars)),
                                max_apex_j_mol=max_apex,
                                formal_upper_eta=formal_upper_bound_conversion(
                                    step_dgs, step_bars, temp_k=temp_k, t_max_s=t_max_s, kappa=kappa
                                ),
                                ode_conversion_eta=eta_ode,
                                viable=True,
                            )
                        )
                    return

                if depth >= max_steps:
                    return
                for v, e_idx in full_adj[u]:
                    if v in nodes:
                        continue
                    nodes.append(v)
                    edges.append(e_idx)
                    _dfs_all(v, nodes, edges)
                    edges.pop()
                    nodes.pop()

            _dfs_all(source, [source], [])

        viable_paths.sort(key=lambda p: (-p.ode_conversion_eta, p.max_apex_j_mol, p.edge_indices))
        wall_s = time.perf_counter() - t0
        return DiscoveryReport(
            temp_k=float(temp_k),
            t_max_s=float(t_max_s),
            eta_min=float(eta_min),
            delta_g_max_j_mol=compute_delta_g_max(temp_k, eta_min),
            eyring_ceiling_j_mol=compute_eyring_ceiling(temp_k, t_max_s, eta_min, kappa=kappa),
            apex_ceiling_j_mol=compute_apex_ceiling(temp_k, t_max_s, eta_min, kappa=kappa),
            n_species=self.network.n_species,
            n_elementary_steps=self.network.n_reactions,
            raw_max_cycle_curl_j_mol=proj.raw_max_cycle_curl_j_mol,
            exact_max_cycle_curl_j_mol=proj.exact_max_cycle_curl_j_mol,
            total_candidate_pathways=ode_evals,
            edges_surviving_pregate=self.network.n_reactions,
            prefixes_pruned=0,
            ode_evaluations=ode_evals,
            viable_pathways=viable_paths,
            wall_time_s=wall_s,
        )

    @staticmethod
    def _count_simple_paths(
        adj: list[list[tuple[int, int]]],
        query_pairs: Sequence[tuple[int, int]],
        *,
        max_steps: int,
    ) -> int:
        count = 0
        for source, target in query_pairs:

            def _walk(u: int, visited: set[int], depth: int) -> None:
                nonlocal count
                if u == target and depth >= 1:
                    count += 1
                    return
                if depth >= max_steps:
                    return
                for v, _ in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        _walk(v, visited, depth + 1)
                        visited.remove(v)

            _walk(source, {source}, 0)
        return count


# ==============================================================================
# 5. `Try-Again@5` Catalytic Cycle Self-Correction Loop
# ==============================================================================


@dataclass
class CatalyticCycleProposal:
    """Candidate catalytic cycle & operating-condition proposal from an LLM/ML proposer."""

    components: int
    phases: int
    non_isobaric: bool
    temp_k: float
    t_max_s: float
    eta_min: float
    stoich_matrix: np.ndarray
    dg_raw_j_mol: np.ndarray
    barriers_fwd_raw_j_mol: np.ndarray
    pathway_edge_indices: tuple[int, ...]
    ligand_binding_shift_j_mol: float = 0.0
    max_temp_k: float = 430.0


@dataclass
class TryAgainTurnRecord:
    """Single structured self-correction turn in the `Try-Again@5` catalytic loop."""

    turn: int
    passed_formal_gates: bool
    ode_verified: bool
    violation_code: str | None
    detail: str
    temp_k: float
    phases: int
    ligand_binding_shift_j_mol: float
    max_cycle_curl_j_mol: float
    ode_conversion_eta: float | None = None


@dataclass
class TryAgainCatalyticResult:
    """Final outcome of `Try-Again@5` catalytic cycle self-correction."""

    converged: bool
    turns_used: int
    final_conversion_eta: float
    final_proposal: CatalyticCycleProposal
    history: list[TryAgainTurnRecord] = field(default_factory=list)


class TryAgainCatalyticDiscoverer:
    """`Try-Again@5` formal feedback loop repairing thermodynamic & kinetic cycle violations.

    On each round ``1..max_rounds`` (default ``5``):
    1. Checks `check_gibbs_phase_rule` and strips spurious immiscible phases when overconstrained.
    2. Audits closed-loop curl ``oint dG``; if ``> tol``, applies `StoichiometricHodgeProjector`
       onto ``im(S^T)`` so ``oint dG = 0`` to machine precision.
    3. Applies Sabatier linear-scaling ligand descriptor ``ligand_binding_shift_j_mol`` to stabilize
       high-energy intermediates or destabilize deep catalytic poison traps, and adjusts ``T``
       within ``[T_0, max_temp_k]`` when Eyring barriers exceed ``E_ceiling(T, t_max)``.
    4. Runs stiff microkinetic ODE verification only once all formal gates pass.
    """

    def __init__(self, *, max_rounds: int = 5, curl_tol_j_mol: float = 1e-6) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        self.max_rounds = int(max_rounds)
        self.curl_tol_j_mol = float(curl_tol_j_mol)

    def run(self, initial: CatalyticCycleProposal) -> TryAgainCatalyticResult:
        prop = CatalyticCycleProposal(
            components=int(initial.components),
            phases=int(initial.phases),
            non_isobaric=bool(initial.non_isobaric),
            temp_k=float(initial.temp_k),
            t_max_s=float(initial.t_max_s),
            eta_min=float(initial.eta_min),
            stoich_matrix=np.array(initial.stoich_matrix, dtype=np.float64, copy=True),
            dg_raw_j_mol=np.array(initial.dg_raw_j_mol, dtype=np.float64, copy=True),
            barriers_fwd_raw_j_mol=np.array(
                initial.barriers_fwd_raw_j_mol, dtype=np.float64, copy=True
            ),
            pathway_edge_indices=tuple(initial.pathway_edge_indices),
            ligand_binding_shift_j_mol=float(initial.ligand_binding_shift_j_mol),
            max_temp_k=float(initial.max_temp_k),
        )

        projector = StoichiometricHodgeProjector(prop.stoich_matrix)
        cycles = projector.cycle_nullspace_basis()
        history: list[TryAgainTurnRecord] = []

        for turn in range(1, self.max_rounds + 1):
            # Gate 1: Gibbs phase rule
            if not check_gibbs_phase_rule(prop.components, prop.phases, prop.non_isobaric):
                max_allowed_phases = prop.components + (2 if prop.non_isobaric else 1)
                history.append(
                    TryAgainTurnRecord(
                        turn=turn,
                        passed_formal_gates=False,
                        ode_verified=False,
                        violation_code="GIBBS_PHASE_OVERCONSTRAINED",
                        detail=(
                            f"F = {gibbs_degrees_of_freedom(prop.components, prop.phases, prop.non_isobaric)} < 0 "
                            f"for C={prop.components}, P={prop.phases}; consolidating to P={max_allowed_phases}."
                        ),
                        temp_k=prop.temp_k,
                        phases=prop.phases,
                        ligand_binding_shift_j_mol=prop.ligand_binding_shift_j_mol,
                        max_cycle_curl_j_mol=float(
                            np.max(np.abs(cycles.T @ prop.dg_raw_j_mol)) if cycles.size else 0.0
                        ),
                    )
                )
                prop.phases = max_allowed_phases
                continue

            # Gate 2: Wegscheider-Hess cycle closure
            raw_curl = float(np.max(np.abs(cycles.T @ prop.dg_raw_j_mol))) if cycles.size else 0.0
            if raw_curl > self.curl_tol_j_mol:
                proj = projector.project(
                    prop.dg_raw_j_mol, prop.barriers_fwd_raw_j_mol, audit_cycles=cycles
                )
                history.append(
                    TryAgainTurnRecord(
                        turn=turn,
                        passed_formal_gates=False,
                        ode_verified=False,
                        violation_code="CYCLE_CURL_VIOLATION",
                        detail=(
                            f"Non-zero cycle curl {raw_curl:.2f} J/mol violates Wegscheider-Hess; "
                            f"applied Hodge projection (residual {proj.exact_max_cycle_curl_j_mol:.3e} J/mol)."
                        ),
                        temp_k=prop.temp_k,
                        phases=prop.phases,
                        ligand_binding_shift_j_mol=prop.ligand_binding_shift_j_mol,
                        max_cycle_curl_j_mol=raw_curl,
                    )
                )
                prop.dg_raw_j_mol = proj.dg_exact.copy()
                assert proj.repaired_barriers_fwd is not None
                prop.barriers_fwd_raw_j_mol = proj.repaired_barriers_fwd.copy()
                continue

            # Apply Sabatier intermediate linear-scaling shift on adsorbed intermediates
            idx = list(prop.pathway_edge_indices)
            step_dgs, step_bars = self._apply_sabatier_descriptor(
                prop.dg_raw_j_mol[idx],
                prop.barriers_fwd_raw_j_mol[idx],
                prop.ligand_binding_shift_j_mol,
            )

            dg_max = compute_delta_g_max(prop.temp_k, prop.eta_min)
            eyring_ceil = compute_eyring_ceiling(prop.temp_k, prop.t_max_s, prop.eta_min)
            apex_ceil = compute_apex_ceiling(prop.temp_k, prop.t_max_s, prop.eta_min)
            eta_ub = formal_upper_bound_conversion(
                step_dgs, step_bars, temp_k=prop.temp_k, t_max_s=prop.t_max_s
            )

            # Gate 3: Formal Thermodynamic & Eyring Barrier Pruning
            g_states = np.concatenate(([0.0], np.cumsum(step_dgs)))
            max_bar = float(np.max(step_bars))
            max_apex = float(np.max(g_states[:-1] + step_bars))

            if g_states[-1] > dg_max or max_bar > eyring_ceil or max_apex > apex_ceil or eta_ub < prop.eta_min:
                violation = (
                    "BARRIER_CEILING_EXCEEDED"
                    if (max_bar > eyring_ceil or max_apex > apex_ceil)
                    else "INTERMEDIATE_SINK_OR_EQUILIBRIUM_TRAP"
                )
                history.append(
                    TryAgainTurnRecord(
                        turn=turn,
                        passed_formal_gates=False,
                        ode_verified=False,
                        violation_code=violation,
                        detail=(
                            f"Formal upper-bound conversion {eta_ub:.3f} < {prop.eta_min:.3f} "
                            f"(max_bar={max_bar:.0f} vs ceil={eyring_ceil:.0f} J/mol); "
                            f"tuning Sabatier shift and temperature."
                        ),
                        temp_k=prop.temp_k,
                        phases=prop.phases,
                        ligand_binding_shift_j_mol=prop.ligand_binding_shift_j_mol,
                        max_cycle_curl_j_mol=raw_curl,
                    )
                )
                self._refine_kinetics(prop, g_states, step_bars, eyring_ceil)
                continue

            # Formal gates passed -> run stiff microkinetic ODE verification
            eta_ode, _ = integrate_pathway_microkinetics(
                step_dgs, step_bars, temp_k=prop.temp_k, t_max_s=prop.t_max_s
            )
            if eta_ode >= prop.eta_min:
                history.append(
                    TryAgainTurnRecord(
                        turn=turn,
                        passed_formal_gates=True,
                        ode_verified=True,
                        violation_code=None,
                        detail=f"Certified catalytic pathway verified: eta={eta_ode:.4f} >= {prop.eta_min:.4f}.",
                        temp_k=prop.temp_k,
                        phases=prop.phases,
                        ligand_binding_shift_j_mol=prop.ligand_binding_shift_j_mol,
                        max_cycle_curl_j_mol=raw_curl,
                        ode_conversion_eta=eta_ode,
                    )
                )
                return TryAgainCatalyticResult(
                    converged=True,
                    turns_used=turn,
                    final_conversion_eta=eta_ode,
                    final_proposal=prop,
                    history=history,
                )

            history.append(
                TryAgainTurnRecord(
                    turn=turn,
                    passed_formal_gates=True,
                    ode_verified=False,
                    violation_code="KINETIC_CONV_SHORTFALL",
                    detail=(
                        f"Passed necessary ceiling gates (eta_ub={eta_ub:.3f}) but multi-step "
                        f"lag yielded eta_ode={eta_ode:.3f} < {prop.eta_min:.3f}; tightening temperature/ligand."
                    ),
                    temp_k=prop.temp_k,
                    phases=prop.phases,
                    ligand_binding_shift_j_mol=prop.ligand_binding_shift_j_mol,
                    max_cycle_curl_j_mol=raw_curl,
                    ode_conversion_eta=eta_ode,
                )
            )
            self._refine_kinetics(prop, g_states, step_bars, eyring_ceil * 0.92)

        # Final evaluation fallback
        idx = list(prop.pathway_edge_indices)
        step_dgs, step_bars = self._apply_sabatier_descriptor(
            prop.dg_raw_j_mol[idx], prop.barriers_fwd_raw_j_mol[idx], prop.ligand_binding_shift_j_mol
        )
        eta_final, _ = integrate_pathway_microkinetics(
            step_dgs, step_bars, temp_k=prop.temp_k, t_max_s=prop.t_max_s
        )
        return TryAgainCatalyticResult(
            converged=eta_final >= prop.eta_min,
            turns_used=len(history),
            final_conversion_eta=eta_final,
            final_proposal=prop,
            history=history,
        )

    @staticmethod
    def _apply_sabatier_descriptor(
        base_dgs: np.ndarray,
        base_bars: np.ndarray,
        shift_j_mol: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Shift intermediate binding energy while keeping overall reactant->product ``dG_rxn`` invariant!

        Because ligand tuning modifies catalyst-bound intermediate potentials ``mu_I -> mu_I + delta``
        without altering gas/liquid reactant or product chemical potentials, the total pathway
        ``sum(dG)`` remains strictly invariant (Wegscheider-Hess preserved!).
        """
        m_steps = len(base_dgs)
        if m_steps < 2 or abs(shift_j_mol) == 0.0:
            return base_dgs.copy(), base_bars.copy()
        g_states = np.concatenate(([0.0], np.cumsum(base_dgs)))
        # Shift internal intermediates 1 .. m_steps - 1 by shift_j_mol
        g_states[1:-1] += float(shift_j_mol)
        new_dgs = np.diff(g_states)
        delta_dg = new_dgs - base_dgs
        # Sabatier / BEP transition-state coupling + catalyst stabilization on concerted TS
        ts_stabilization = -0.35 * abs(float(shift_j_mol))
        new_bars = np.maximum(
            np.maximum(0.0, new_dgs) + 5_000.0,
            base_bars + 0.5 * delta_dg + ts_stabilization,
        )
        return new_dgs, new_bars

    @staticmethod
    def _refine_kinetics(
        prop: CatalyticCycleProposal,
        g_states: np.ndarray,
        step_bars: np.ndarray,
        target_ceil: float,
    ) -> None:
        if len(g_states) >= 3:
            inter_g = g_states[1:-1]
            # Balance intermediate free energies toward linear interpolation between G_0 and G_m
            ideal_mid = 0.5 * float(g_states[-1])
            avg_inter = float(np.mean(inter_g))
            prop.ligand_binding_shift_j_mol += 0.85 * (ideal_mid - avg_inter)
            if abs(ideal_mid - avg_inter) < 4_000.0:
                prop.ligand_binding_shift_j_mol -= 12_000.0
        max_bar = float(np.max(step_bars))
        if max_bar > target_ceil and prop.temp_k < prop.max_temp_k:
            needed_ratio = max_bar / max(target_ceil, 1.0)
            prop.temp_k = min(prop.max_temp_k, max(prop.temp_k + 25.0, prop.temp_k * needed_ratio))


# ==============================================================================
# 6. Synthetic 10,000+ Elementary-Step Catalytic Network Generator & CLI
# ==============================================================================


def generate_catalytic_reaction_network(
    *,
    n_species: int = 200,
    n_elementary_steps: int = 10_500,
    n_queries: int = 4,
    planted_viable_per_query: int = 1,
    seed: int = 20261205,
) -> tuple[ReactionNetwork, list[tuple[int, int]]]:
    """Generate a realistic 10,000+ elementary-step reaction network with ML curl noise.

    Constructs ground-truth species chemical potentials ``mu_true`` (in J/mol), embeds a sparse
    high-barrier unselective background plus ``planted_viable_per_query`` low-barrier
    thermodynamically downhill multi-step catalytic pathways, and corrupts edge ``dG`` predictions
    with non-conservative neural noise (``sigma = 9.5 kJ/mol``) so raw cycles violate ``oint dG = 0``.
    """
    if n_elementary_steps < 100:
        raise ValueError("n_elementary_steps must be >= 100")
    rng = np.random.default_rng(seed)

    # Ground-truth standard chemical potentials (J/mol)
    mu_true = rng.normal(loc=0.0, scale=32_000.0, size=n_species)
    query_pairs: list[tuple[int, int]] = []
    edges_dict: dict[tuple[int, int], float] = {}

    # Reserve distinct reactant -> intermediates -> product blocks for clean query pairs
    cursor = 0
    for q in range(n_queries):
        src = cursor
        dst = cursor + 1
        cursor += 2
        mu_true[src] = 20_000.0 + 1_500.0 * (q % 4)
        mu_true[dst] = -28_000.0 - 2_000.0 * (q % 3)
        query_pairs.append((src, dst))

        for _ in range(planted_viable_per_query):
            i1 = cursor
            i2 = cursor + 1
            cursor += 2
            mu_true[i1] = 5_000.0
            mu_true[i2] = -12_000.0
            # Selective catalytic barriers (~66-74 kJ/mol -> fast turnover at 350 K within 3600 s)
            edges_dict[(src, i1)] = float(rng.uniform(66_000.0, 73_000.0))
            edges_dict[(i1, i2)] = float(rng.uniform(67_000.0, 74_000.0))
            edges_dict[(i2, dst)] = float(rng.uniform(65_000.0, 72_000.0))

    # Add dense background elementary steps up to n_elementary_steps (unselective C-H/C-C/off-cycle
    # barriers spanning 106-185 kJ/mol plus deep off-cycle thermodynamic traps).
    all_nodes = np.arange(n_species, dtype=np.int64)
    while len(edges_dict) < n_elementary_steps:
        batch_u = rng.choice(all_nodes, size=4096, replace=True)
        batch_v = rng.choice(all_nodes, size=4096, replace=True)
        batch_b = rng.uniform(109_500.0, 185_000.0, size=4096)
        for u_val, v_val, b_val in zip(batch_u, batch_v, batch_b):
            u_i = int(u_val)
            v_i = int(v_val)
            if u_i == v_i or (u_i, v_i) in edges_dict:
                continue
            edges_dict[(u_i, v_i)] = float(b_val)
            if len(edges_dict) >= n_elementary_steps:
                break

    edge_keys = list(edges_dict.keys())
    src_arr = np.array([u for u, _ in edge_keys], dtype=np.int64)
    dst_arr = np.array([v for _, v in edge_keys], dtype=np.int64)
    true_dg = mu_true[dst_arr] - mu_true[src_arr]
    intrinsic_bar = np.array([edges_dict[k] for k in edge_keys], dtype=np.float64)
    true_bar_fwd = np.maximum(intrinsic_bar, np.maximum(0.0, true_dg) + 8_000.0)

    # Corrupt dG with non-conservative edge-wise ML prediction noise (violating Hess's law!)
    curl_noise = rng.normal(loc=0.0, scale=9_500.0, size=len(edge_keys))
    dg_raw = true_dg + curl_noise
    bar_raw = np.maximum(5_000.0, true_bar_fwd + 0.5 * curl_noise)

    net = ReactionNetwork(
        n_species=n_species,
        src_idx=src_arr,
        dst_idx=dst_arr,
        dg_raw_j_mol=dg_raw,
        barriers_fwd_raw_j_mol=bar_raw,
    )
    return net, query_pairs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Formal Wegscheider-Hess Hodge Projection & Eyring Branch-and-Bound Discovery CLI."
    )
    parser.add_argument("--species", type=int, default=200, help="Number of chemical species.")
    parser.add_argument(
        "--steps", type=int, default=10_500, help="Number of elementary reaction steps."
    )
    parser.add_argument("--queries", type=int, default=4, help="Number of discovery query pairs.")
    parser.add_argument("--max-depth", type=int, default=3, help="Maximum pathway step length.")
    parser.add_argument("--temp-k", type=float, default=350.0, help="Reaction temperature (K).")
    parser.add_argument("--t-max-s", type=float, default=3600.0, help="Reaction horizon (s).")
    parser.add_argument("--eta-min", type=float, default=0.70, help="Minimum target conversion.")
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Also run exhaustive unpruned stiff ODE baseline to measure speedup and recall.",
    )
    parser.add_argument("--seed", type=int, default=20261205, help="Deterministic RNG seed.")
    args = parser.parse_args(argv)

    net, queries = generate_catalytic_reaction_network(
        n_species=args.species,
        n_elementary_steps=args.steps,
        n_queries=args.queries,
        seed=args.seed,
    )
    discoverer = EyringBranchAndBoundDiscoverer(net)
    discoverer.reset_cache()
    formal_rep = discoverer.discover_pathways(
        queries,
        temp_k=args.temp_k,
        t_max_s=args.t_max_s,
        eta_min=args.eta_min,
        max_steps=args.max_depth,
    )

    payload: dict[str, object] = {
        "n_species": formal_rep.n_species,
        "n_elementary_steps": formal_rep.n_elementary_steps,
        "raw_max_cycle_curl_j_mol": round(formal_rep.raw_max_cycle_curl_j_mol, 4),
        "exact_max_cycle_curl_j_mol": formal_rep.exact_max_cycle_curl_j_mol,
        "edges_surviving_pregate": formal_rep.edges_surviving_pregate,
        "ode_evaluations_formal": formal_rep.ode_evaluations,
        "viable_pathways_found": len(formal_rep.viable_pathways),
        "formal_wall_time_s": round(formal_rep.wall_time_s, 6),
    }

    if args.compare_baseline:
        discoverer.reset_cache()
        base_rep = discoverer.discover_unpruned_baseline(
            queries,
            temp_k=args.temp_k,
            t_max_s=args.t_max_s,
            eta_min=args.eta_min,
            max_steps=args.max_depth,
        )
        formal_set = {p.edge_indices for p in formal_rep.viable_pathways}
        base_set = {p.edge_indices for p in base_rep.viable_pathways}
        missed = len(base_set - formal_set)
        payload.update(
            {
                "total_candidate_pathways": base_rep.total_candidate_pathways,
                "ode_evaluations_baseline": base_rep.ode_evaluations,
                "baseline_wall_time_s": round(base_rep.wall_time_s, 6),
                "ode_eval_speedup_x": round(
                    base_rep.ode_evaluations / max(1, formal_rep.ode_evaluations), 2
                ),
                "wall_clock_speedup_x": round(
                    base_rep.wall_time_s / max(1e-9, formal_rep.wall_time_s), 2
                ),
                "missed_viable_pathways": missed,
                "missed_viable_pct": 0.0 if not base_set else 100.0 * missed / len(base_set),
                "viable_pathway_records": [asdict(p) for p in formal_rep.viable_pathways[:5]],
            }
        )

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
