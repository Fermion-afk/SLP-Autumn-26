from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from time import perf_counter
from typing import Any, cast

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import EvolvedOperatorAnsatz
from qiskit.primitives import StatevectorEstimator
from qiskit_algorithms.optimizers import L_BFGS_B
from qiskit_nature.second_q.circuit.library import HartreeFock, UCC
from qiskit_nature.second_q.operators import FermionicOp

from ci_utils import state_energies
from ss_vqe import SS_VQE


def _mr_singles(n: int, inactive_occ: list[int], active_occ: list[int], active_virt: list[int], inactive_virt: list[int]) -> list[tuple[tuple[int], tuple[int]]]:
    holes = sorted(set(inactive_occ) | set(active_occ))
    particles = sorted(set(active_virt) | set(inactive_virt))
    return [((i,), (a,)) for i in holes for a in particles if (i < n) == (a < n)]


def _mr_doubles(n: int, inactive_occ: list[int], active_occ: list[int], active_virt: list[int], inactive_virt: list[int]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    holes = sorted(set(inactive_occ) | set(active_occ))
    particles = sorted(set(active_virt) | set(inactive_virt))
    return [((i, j), (a, b)) for i, j in combinations(holes, 2) for a, b in combinations(particles, 2) if ((i < n) + (j < n)) == ((a < n) + (b < n))]


def _mr_clusters(n: int, inactive_occ: list[int], active_occ: list[int], active_virt: list[int], inactive_virt: list[int]) -> list[Any]:
    return [*_mr_singles(n, inactive_occ, active_occ, active_virt, inactive_virt), *_mr_doubles(n, inactive_occ, active_occ, active_virt, inactive_virt)]


def _sh_excitations(n: int, inactive_occ: list[int], active_occ: list[int], active_virt: list[int], inactive_virt: list[int]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Opposite-spin (OP) and parallel-spin (SS) hole scatterers with contractible hole m in active_occ."""
    occ_a = [p for p in sorted(set(inactive_occ)) if p < n]
    occ_b = [p for p in sorted(set(inactive_occ)) if p >= n]
    vir_a = [p for p in sorted(set(inactive_virt)) if p < n]
    vir_b = [p for p in sorted(set(inactive_virt)) if p >= n]
    cso_a = [p for p in sorted(set(active_occ)) if p < n]
    cso_b = [p for p in sorted(set(active_occ)) if p >= n]
    op_pairs = [pair for i in occ_a for j in occ_b for a in vir_a for m in cso_b for pair in (((i, j), (a, m)), ((i + n, j - n), (a + n, m - n)))]
    ss_aa = [((i, j), (a, m)) for i, j in combinations(occ_a, 2) for a in vir_a for m in cso_a]
    ss_bb = [((i, j), (a, m)) for i, j in combinations(occ_b, 2) for a in vir_b for m in cso_b]
    return op_pairs + ss_aa + ss_bb


def _sp_excitations(n: int, inactive_occ: list[int], active_occ: list[int], active_virt: list[int], inactive_virt: list[int]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Opposite-spin (OP) and parallel-spin (SS) particle scatterers with contractible particle e in active_virt."""
    occ_a = [p for p in sorted(set(inactive_occ)) if p < n]
    occ_b = [p for p in sorted(set(inactive_occ)) if p >= n]
    vir_a = [p for p in sorted(set(inactive_virt)) if p < n]
    vir_b = [p for p in sorted(set(inactive_virt)) if p >= n]
    cso_a = [p for p in sorted(set(active_virt)) if p < n]
    cso_b = [p for p in sorted(set(active_virt)) if p >= n]
    op_pairs = [pair for i in occ_a for e in cso_b for a in vir_a for b in vir_b for pair in (((i, e), (a, b)), ((i + n, e - n), (a + n, b - n)))]
    ss_aa = [((i, e), (a, b)) for i in occ_a for e in cso_a for a, b in combinations(vir_a, 2)]
    ss_bb = [((i, e), (a, b)) for i in occ_b for e in cso_b for a, b in combinations(vir_b, 2)]
    return op_pairs + ss_aa + ss_bb


def build_operator_pools(num_spatial_orbitals: int, num_particles: tuple[int, int], mapper: Any, inactive_occ: list[int], active_occ: list[int], active_virt: list[int], inactive_virt: list[int]) -> dict[str, list[Any]]:
    hf_ref = HartreeFock(num_spatial_orbitals, num_particles, mapper)
    args = (num_spatial_orbitals, inactive_occ, active_occ, active_virt, inactive_virt)

    def _build_ucc(gen_fn: Callable[..., list[Any]]) -> tuple[list[Any], list[Any]]:
        ucc = UCC(num_particles=num_particles, num_spatial_orbitals=num_spatial_orbitals, excitations=lambda *_, **__: gen_fn(*args), initial_state=hf_ref, qubit_mapper=mapper)
        return list(ucc.excitation_list or []), [mapper.map(op) for op in ucc.excitation_ops()]

    c_ex, c_p = _build_ucc(_mr_clusters)
    sh_ex, sh_p = _build_ucc(_sh_excitations)
    sp_ex, sp_p = _build_ucc(_sp_excitations)
    return {"cluster_excitations": c_ex, "cluster_paulis": c_p, "sh_excitations": sh_ex, "sh_paulis": sh_p, "sp_excitations": sp_ex, "sp_paulis": sp_p}


def _screen_worker(args: tuple[Any, ...]) -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray]:
    item_id, hamiltonian, ansatze, init_pt, baseline_energies, shift, weights, s_weights = args
    estimator = StatevectorEstimator()
    optimizer = L_BFGS_B(maxfun=200_000, maxiter=10_000)
    solver = SS_VQE(cast(Any, estimator), ansatze, weights, optimizer, initial_point=init_pt)
    result = solver.compute_minimum_eigenvalue(hamiltonian)
    opt = np.asarray(result.optimal_point, dtype=float).reshape(-1)
    energies = state_energies(estimator, ansatze, hamiltonian, opt, shift)
    delta_energies = energies - baseline_energies
    score = float(np.dot(s_weights, np.abs(delta_energies)))
    return item_id, score, opt, energies, delta_energies


def _run_pool_screen(work_args: Sequence[tuple[Any, ...]], total_count: int, base_done: int, label: str, n_workers: int, mp_ctx: Any, log_fn: Callable[[str], None], on_item: Callable[[tuple[int, float, np.ndarray, np.ndarray, np.ndarray]], None], on_checkpoint: Callable[[], None] | None = None, checkpoint_interval: float = 60.0) -> None:
    workers = min(n_workers, max(1, len(work_args)))
    last_chk = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
        futures = [pool.submit(_screen_worker, arg) for arg in work_args]
        for i, fut in enumerate(as_completed(futures), 1):
            on_item(fut.result())
            done = base_done + i
            if done == 1 or done % max(1, total_count // 10) == 0 or done == total_count:
                log_fn(f"   {label} progress: {done}/{total_count} ({100.0 * done / total_count:.1f}%)")
            if on_checkpoint is not None and (perf_counter() - last_chk) >= checkpoint_interval:
                on_checkpoint()
                last_chk = perf_counter()


def screen_cluster_pool(cluster_paulis: list[Any], cluster_excitations: list[Any], init_states: list[QuantumCircuit], qubit_op: Any, shift: float, weights: np.ndarray, screening_weights: np.ndarray, initial_energies: np.ndarray, threshold_c: float, n_workers: int, mp_ctx: Any, log_fn: Callable[[str], None]) -> tuple[list[tuple[float, int, str, float, np.ndarray]], list[dict[str, Any]]]:
    n_c = len(cluster_paulis)
    if n_c == 0:
        return [], []

    c_ansatze = [[EvolvedOperatorAnsatz([op], initial_state=ref) for ref in init_states] for op in cluster_paulis]
    c_args = [(i, qubit_op, c_ansatze[i], np.array([0.0]), initial_energies, shift, weights, screening_weights) for i in range(n_c)]

    log_fn(f" --- Submethod 5a: _screen_clusters (pool={n_c}, threshold={threshold_c:.2e}, workers={min(n_workers, n_c)}) ---")
    c_raw: list[tuple[int, float, str, float, np.ndarray, np.ndarray]] = []
    _run_pool_screen(c_args, n_c, 0, "Cluster", n_workers, mp_ctx, log_fn, on_item=lambda r: c_raw.append((r[0], r[1], "Single" if len(cluster_excitations[r[0]][0]) == 1 else "Double", float(r[2][0]), r[3], r[4])))

    c_raw.sort(key=lambda x: x[0])
    cluster_screen = sorted([(score, idx, c_type, theta, energies) for idx, score, c_type, theta, energies, _ in c_raw if score > threshold_c], key=lambda item: item[0], reverse=True)
    cluster_data = [{"operator_id": idx, "type": c_type, "excitation": str(cluster_excitations[idx]), "optimal_theta": theta, "optimal_cost": float(np.dot(weights, energies)), "state_energies": energies.tolist(), "delta_energies": delta.tolist(), "screening_score": score, "threshold": float(threshold_c), "selected": bool(score > threshold_c)} for idx, score, c_type, theta, energies, delta in c_raw]
    return cluster_screen, cluster_data


def build_s_candidates(cluster_screen: list[tuple[float, int, str, float, np.ndarray]], cluster_excitations: list[Any], sh_excitations: list[Any], sp_excitations: list[Any], active_orbitals: list[int]) -> list[tuple[Any, ...]]:
    """Exact CSO commutativity matching on screened Double clusters only."""
    active_space_set = set(active_orbitals)
    s_candidates: list[tuple[Any, ...]] = []

    for rank, (_, c_idx, c_type, theta_c, e_c) in enumerate(cluster_screen):
        if c_type != "Double":
            continue
        c_ex = cluster_excitations[c_idx]
        active_in_c = active_space_set.intersection((c_ex[0][0], c_ex[1][0], c_ex[0][1], c_ex[1][1]))
        if not active_in_c:
            continue

        sh_seen: set[int] = set()
        sp_seen: set[int] = set()
        for act_orb in active_in_c:
            for j, sh_ex in enumerate(sh_excitations):
                if j not in sh_seen and sh_ex[1][1] == act_orb:
                    s_candidates.append((len(s_candidates), rank, c_idx, "h", j, theta_c, e_c))
                    sh_seen.add(j)
            for j, sp_ex in enumerate(sp_excitations):
                if j not in sp_seen and sp_ex[0][1] == act_orb:
                    s_candidates.append((len(s_candidates), rank, c_idx, "p", j, theta_c, e_c))
                    sp_seen.add(j)
    return s_candidates


def screen_s_pool(s_candidates: list[tuple[Any, ...]], cluster_paulis: list[Any], sh_paulis: list[Any], sp_paulis: list[Any], sh_excitations: list[Any], sp_excitations: list[Any], num_spatial_orbitals: int, init_states: list[QuantumCircuit], qubit_op: Any, shift: float, weights: np.ndarray, screening_weights: np.ndarray, threshold_s: float, n_workers: int, mp_ctx: Any, log_fn: Callable[[str], None], cached_results: dict[int, tuple[float, float, float, np.ndarray, np.ndarray]] | None = None, checkpoint_fn: Callable[[dict[int, Any]], None] | None = None, checkpoint_interval: float = 60.0) -> tuple[dict[int, list[tuple[Any, ...]]], list[dict[str, Any]]]:
    n_s = len(s_candidates)
    if n_s == 0:
        log_fn(" --- Submethod 5b: _screen_s (0 CSO-matched candidates) ---")
        return defaultdict(list), []

    s_results: dict[int, tuple[float, float, float, np.ndarray, np.ndarray]] = dict(cached_results or {})
    pending = [cand for cand in s_candidates if cand[0] not in s_results]
    log_fn(f" --- Submethod 5b: _screen_s (candidates={n_s}, cached={len(s_results)}, pending={len(pending)}, threshold={threshold_s:.2e}, workers={min(n_workers, max(1, len(pending)))}) ---")

    if pending:
        s_args = [(cand_idx, qubit_op, [EvolvedOperatorAnsatz([cluster_paulis[c_idx], sh_paulis[s_idx] if s_type == "h" else sp_paulis[s_idx]], initial_state=ref) for ref in init_states], np.array([theta_c, 0.01]), e_c, shift, weights, screening_weights) for cand_idx, _, c_idx, s_type, s_idx, theta_c, e_c in pending]
        _run_pool_screen(s_args, n_s, len(s_results), "S", n_workers, mp_ctx, log_fn, on_item=lambda r: s_results.__setitem__(r[0], (r[1], float(r[2][0]), float(r[2][1]), r[3], r[4])), on_checkpoint=(lambda: checkpoint_fn(s_results)) if checkpoint_fn is not None else None, checkpoint_interval=checkpoint_interval)

    accepted_by_rank: dict[int, list[tuple[float, Any, Any, str, float, float]]] = defaultdict(list)
    s_data: list[dict[str, Any]] = []
    for cand_idx, rank, c_idx, s_type, s_idx, theta_c, _ in s_candidates:
        score, theta_c_2p, theta_s_2p, energies, delta_energies = s_results[cand_idx]
        selected = score > threshold_s
        s_ex = sh_excitations[s_idx] if s_type == "h" else sp_excitations[s_idx]
        spin_tag = "SS" if (s_ex[0][0] < num_spatial_orbitals) == (s_ex[0][1] < num_spatial_orbitals) else "OP"
        label = f"{spin_tag}-S-{'hole' if s_type == 'h' else 'particle'}"
        s_data.append({"candidate_id": cand_idx, "parent_cluster_id": c_idx, "type": label, "spin_channel": spin_tag, "scatterer_kind": "hole" if s_type == "h" else "particle", "operator_id": s_idx, "excitation": str(s_ex), "optimal_theta_cluster_1p": theta_c, "optimal_theta_cluster_2p": theta_c_2p, "optimal_theta_s_2p": theta_s_2p, "optimal_cost": float(np.dot(weights, energies)), "state_energies": energies.tolist(), "delta_energies": delta_energies.tolist(), "screening_score": score, "threshold": float(threshold_s), "selected": bool(selected)})
        if selected:
            s_pauli = sh_paulis[s_idx] if s_type == "h" else sp_paulis[s_idx]
            accepted_by_rank[rank].append((score, s_pauli, s_ex, label, theta_c_2p, theta_s_2p))

    s_by_rank: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
    for rank, items in accepted_by_rank.items():
        items.sort(key=lambda item: item[0], reverse=True)
        s_by_rank[rank] = [(p, ex, lbl, th_c, th_s) for _, p, ex, lbl, th_c, th_s in items]
    return s_by_rank, s_data


def assemble_screened_ansatz(cluster_screen: list[tuple[float, int, str, float, np.ndarray]], cluster_excitations: list[Any], cluster_paulis: list[Any], s_by_rank: dict[int, list[tuple[Any, ...]]], init_states: list[QuantumCircuit]) -> tuple[list[Any], list[dict[str, Any]], np.ndarray, list[EvolvedOperatorAnsatz]]:
    """Build screened cluster + scatterer sequence, adaptive 1P/2P parameters, and EvolvedOperatorAnsatz circuits."""
    final_paulis: list[Any] = []
    final_opt_t: list[float] = []
    final_op_info: list[dict[str, Any]] = []

    for rank, (_, c_idx, c_type, theta_c_1p, _) in enumerate(cluster_screen):
        scatterers = s_by_rank.get(rank, [])
        theta_c_init = scatterers[0][3] if len(scatterers) == 1 else theta_c_1p

        final_paulis.append(cluster_paulis[c_idx])
        final_opt_t.append(theta_c_init)
        final_op_info.append({"type": c_type, "excitation": cluster_excitations[c_idx], "theta": theta_c_init})

        for s_pauli, s_ex, label, _, opt_s_theta in scatterers:
            final_paulis.append(s_pauli)
            final_opt_t.append(opt_s_theta)
            final_op_info.append({"type": label, "excitation": s_ex, "theta": opt_s_theta})

    if not final_paulis:
        raise RuntimeError("ansatz_assembler produced 0 operators; lower threshold or check NOON cutoffs.")

    initial_point = np.asarray(final_opt_t, dtype=np.float64)
    final_ansatze = [EvolvedOperatorAnsatz(final_paulis, initial_state=ref) for ref in init_states]
    return final_paulis, final_op_info, initial_point, final_ansatze


def resolve_final_paulis(final_op_info: list[dict[str, Any]], pools: dict[str, list[Any]], num_particles: tuple[int, int], num_spatial_orbitals: int, mapper: Any) -> list[Any]:
    """Reconstruct Pauli generators for checkpointed final_op_info records."""
    ex_map = {**{("Single", ex): p for ex, p in zip(pools["cluster_excitations"], pools["cluster_paulis"]) if len(ex[0]) == 1}, **{("Double", ex): p for ex, p in zip(pools["cluster_excitations"], pools["cluster_paulis"]) if len(ex[0]) == 2}, **{("OP-S-hole", ex): p for ex, p in zip(pools["sh_excitations"], pools["sh_paulis"])}, **{("SS-S-hole", ex): p for ex, p in zip(pools["sh_excitations"], pools["sh_paulis"])}, **{("OP-S-particle", ex): p for ex, p in zip(pools["sp_excitations"], pools["sp_paulis"])}, **{("SS-S-particle", ex): p for ex, p in zip(pools["sp_excitations"], pools["sp_paulis"])}}

    resolved: list[Any] = []
    for info in final_op_info:
        key = (info["type"], info["excitation"])
        if key in ex_map:
            resolved.append(ex_map[key])
        else:
            ucc_tmp = UCC(num_particles=num_particles, num_spatial_orbitals=num_spatial_orbitals, excitations=lambda *_, exc=info["excitation"], **__: [exc], initial_state=None, qubit_mapper=mapper)
            resolved.append(mapper.map(cast(FermionicOp, ucc_tmp.excitation_ops()[0])))
    return resolved