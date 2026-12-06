from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from itertools import combinations, product
from math import comb
from typing import Any, cast

import numpy as np
from pyscf import ao2mo, fci
from qiskit import transpile as qk_transpile
from qiskit.circuit import QuantumCircuit
from qiskit_nature.second_q.drivers import MethodType, PySCFDriver
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.problems import ElectronicStructureProblem
from qiskit_nature.second_q.transformers import FreezeCoreTransformer
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

def run_hf_scf(
    coordinates: str, charge: int, spin: int, basis_set: str, nfc: bool, mapper: Any
) -> dict[str, Any]:
    """Run RHF/ROHF via PySCFDriver, apply optional frozen-core, and extract active MO integrals."""
    scf_method = MethodType.RHF if spin == 0 else MethodType.ROHF
    driver = PySCFDriver(atom=coordinates, charge=charge, spin=spin, basis=basis_set, method=scf_method)
    es_problem = cast(ElectronicStructureProblem, driver.run())
    mf = driver._calc
    if not mf.converged:
        raise RuntimeError(f"SCF failed to converge after {mf.max_cycle} cycles. Last energy: {mf.e_tot:.12f} Ha")

    if nfc:
        es_problem = cast(ElectronicStructureProblem, FreezeCoreTransformer(freeze_core=True).transform(es_problem))
    if es_problem.num_particles is None or es_problem.nuclear_repulsion_energy is None:
        raise ValueError("PySCFDriver returned incomplete particle or nuclear repulsion data.")

    num_particles = es_problem.num_particles
    n_electrons = sum(num_particles)
    m = int(cast(Any, es_problem.num_spatial_orbitals))
    ncore = (mf.mol.nelectron - n_electrons) // 2 if nfc else 0

    mo_coeff = np.asarray(mf.mo_coeff[:, ncore:ncore + m], dtype=float)
    mo_energy = np.asarray(mf.mo_energy[ncore:ncore + m], dtype=float)
    mo_occ = np.asarray(mf.mo_occ[ncore:ncore + m], dtype=float)

    h1_ao = mf.get_hcore()
    if ncore > 0:
        c_core = np.asarray(mf.mo_coeff[:, :ncore], dtype=float)
        vj, vk = mf.get_jk(dm=2.0 * (c_core @ c_core.T))
        h1_ao = h1_ao + vj - 0.5 * vk

    h1e = np.asarray(mo_coeff.T @ h1_ao @ mo_coeff, dtype=float)
    eri_chem = ao2mo.restore(1, ao2mo.kernel(mf.mol, mo_coeff), m)
    h2e = np.asarray(np.swapaxes(eri_chem, 1, 2), dtype=float)
    fermionic_op = es_problem.hamiltonian.second_q_op()

    return {
        "scf_tag": scf_method.value.upper(),
        "es_problem": es_problem,
        "mf": mf,
        "hf_energy": float(mf.e_tot),
        "nuclear_repulsion": float(es_problem.nuclear_repulsion_energy),
        "shift": float(np.real(sum(es_problem.hamiltonian.constants.values()))),
        "num_particles": num_particles,
        "n_electrons": n_electrons,
        "num_spatial_orbitals": m,
        "num_spin_orbitals": 2 * m,
        "ncore": ncore,
        "mo_coeff": mo_coeff,
        "mo_energy": mo_energy,
        "mo_occ": mo_occ,
        "h1e": h1e,
        "h2e": h2e,
        "fermionic_op": fermionic_op,
        "qubit_op": mapper.map(fermionic_op),
    }

def active_hf_determinant(mf: Any, ncore: int, n_active: int) -> int:
    occ = mf.mo_occ
    if isinstance(occ, tuple):
        hf_occ = np.concatenate((
            np.asarray(occ[0][ncore:ncore + n_active]) >= 1,
            np.asarray(occ[1][ncore:ncore + n_active]) >= 1,
        ))
    else:
        arr = np.asarray(occ[ncore:ncore + n_active])
        hf_occ = np.concatenate((arr >= 1, arr >= 2))
    return sum(1 << int(p) for p in np.flatnonzero(hf_occ))

def projected_hamiltonian(fermionic_op: Any, determinants: list[int]):
    basis = {det: i for i, det in enumerate(determinants)}
    rows, cols, data = [], [], []
    for label, coeff in fermionic_op.terms():
        for col, det in enumerate(determinants):
            target, sign = det, 1
            for action, p in reversed(label):
                occupied = (target >> p) & 1
                if (action == "+" and occupied) or (action == "-" and not occupied):
                    break
                sign *= (-1) ** ((target & ((1 << p) - 1)).bit_count())
                target = (target | (1 << p)) if action == "+" else (target ^ (1 << p))
            else:
                row = basis.get(target)
                if row is not None:
                    rows.append(row)
                    cols.append(col)
                    data.append(coeff * sign)
    dim = len(determinants)
    return coo_matrix((data, (rows, cols)), shape=(dim, dim), dtype=complex).tocsc()

def lowest_eigenvectors(H: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
    dim = H.shape[0]
    if not 1 <= k <= dim:
        raise ValueError(f"Requested {k} states, but subspace dimension is {dim}.")
    if dim <= 500 or k >= dim - 1:
        energies, vectors = np.linalg.eigh(H.toarray())
        return np.real(energies[:k]), vectors[:, :k]
    v0 = np.ones(dim, dtype=complex) / np.sqrt(dim)
    energies, vectors = eigsh(H, k=k, which="SA", v0=v0)
    order = np.argsort(energies)
    return np.real(energies[order]), vectors[:, order]

def diagonalize_by_sector(fermionic_op: Any, sectors: dict[tuple[int, int], list[int]], k: int, shift: float = 0.0, deg_tol: float = 1e-8) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Diagonalize H within each (N_alpha, N_beta) sector and return all computed roots sorted globally by energy."""
    all_dets = [det for sec in sorted(sectors) for det in sectors[sec]]
    det_to_idx = {det: idx for idx, det in enumerate(all_dets)}

    sec_ops = {sec: projected_hamiltonian(fermionic_op, sec_dets) for sec, sec_dets in sorted(sectors.items()) if sec_dets}
    sec_res = {sec: lowest_eigenvectors(H_sec, min(k, len(sectors[sec]))) for sec, H_sec in sec_ops.items()}

    while True:
        global_e = sorted(float(e) + shift for evals, _ in sec_res.values() for e in evals)
        e_cut = global_e[k - 1]
        expanded = False
        for sec, H_sec in sec_ops.items():
            evals, _ = sec_res[sec]
            n_sec = len(sectors[sec])
            if len(evals) < n_sec and (float(evals[-1]) + shift) <= e_cut + deg_tol:
                sec_res[sec] = lowest_eigenvectors(H_sec, len(evals) + 1)
                expanded = True
        if not expanded:
            break

    candidates: list[tuple[float, np.ndarray]] = []
    for sec, (evals, evecs) in sec_res.items():
        sec_dets = sectors[sec]
        for col in range(len(evals)):
            full_vec = np.zeros(len(all_dets), dtype=complex)
            for row, det in enumerate(sec_dets):
                full_vec[det_to_idx[det]] = evecs[row, col]
            candidates.append((float(evals[col]) + shift, full_vec))

    candidates.sort(key=lambda item: item[0])
    return all_dets, np.asarray([e for e, _ in candidates], dtype=float), np.column_stack([v for _, v in candidates])

    candidates.sort(key=lambda item: item[0])
    selected = candidates[:k]
    return all_dets, np.asarray([e for e, _ in selected], dtype=float), np.column_stack([v for _, v in selected])

def compute_s2_expectation(determinants: list[int], coeffs: np.ndarray, n_spatial: int) -> float:
    """Exact <Phi|S^2|Phi> = <Phi|S_z^2 + S_z|Phi> + ||S_+ |Phi>||^2."""
    alpha_mask = (1 << n_spatial) - 1
    sz_part = 0.0
    s_plus: dict[int, complex] = defaultdict(complex)
    for det, c in zip(determinants, coeffs):
        if abs(c) < 1e-15:
            continue
        ms = 0.5 * ((det & alpha_mask).bit_count() - (det >> n_spatial).bit_count())
        sz_part += (abs(c) ** 2) * (ms * ms + ms)
        for p in range(n_spatial):
            p_a, p_b = p, p + n_spatial
            if not ((det >> p_a) & 1) and ((det >> p_b) & 1):
                between = ((1 << p_b) - 1) ^ ((1 << (p_a + 1)) - 1)
                sign = -1.0 if (det & between).bit_count() % 2 else 1.0
                s_plus[det ^ (1 << p_a) ^ (1 << p_b)] += sign * c
    return float(np.real(sz_part + sum(abs(a) ** 2 for a in s_plus.values())))

def build_cis_initial_states(mf: Any, fermionic_op: Any, ncore: int, m: int, n_spin: int, n_elec: int, n_states: int, 
                             shift: float, deg_tol: float = 1e-8) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Generate CSF-closed fixed-N CIS subspace, sort all sector roots globally, and slice the first n_states."""
    hf_det = active_hf_determinant(mf, ncore, m)
    occ = [p for p in range(n_spin) if (hf_det >> p) & 1]
    virt = [p for p in range(n_spin) if not ((hf_det >> p) & 1)]

    raw_dets = {hf_det} | {hf_det ^ (1 << i) ^ (1 << a) for i in occ for a in virt}
    closed_dets: set[int] = set()
    for det in raw_dets:
        doubly = [p for p in range(m) if ((det >> p) & 1) + ((det >> (p + m)) & 1) == 2]
        singly = [p for p in range(m) if ((det >> p) & 1) + ((det >> (p + m)) & 1) == 1]
        base = sum((1 << p) | (1 << (p + m)) for p in doubly)
        for spins in product((0, m), repeat=len(singly)):
            closed_dets.add(base | sum(1 << (p + s) for p, s in zip(singly, spins)))

    alpha_mask = (1 << m) - 1
    sectors: dict[tuple[int, int], list[int]] = defaultdict(list)
    for det in sorted(closed_dets):
        na, nb = (det & alpha_mask).bit_count(), (det >> m).bit_count()
        if na + nb == n_elec:
            sectors[(na, nb)].append(det)

    dets, all_energies, all_evecs = diagonalize_by_sector(fermionic_op, sectors, n_states, shift=shift, deg_tol=deg_tol)
    energies, evecs = all_energies[:n_states], all_evecs[:, :n_states]
    s2 = np.asarray([compute_s2_expectation(dets, evecs[:, i], m) for i in range(n_states)], dtype=float)
    return dets, energies, evecs, s2, all_energies, all_evecs, sorted(sectors)

def solve_exact_fixed_n(fermionic_op: Any, m: int, n_spin: int, n_elec: int, n_states: int, shift: float) -> tuple[int, np.ndarray, np.ndarray]:
    """Exact fixed-N FCI diagonalization sector-by-sector with <S^2>."""
    total_dim = int(comb(n_spin, n_elec))
    if not 1 <= n_states <= total_dim:
        raise ValueError(f"Requested {n_states} states, but fixed-N space dim is {total_dim}.")
    sectors = {(na, n_elec - na): [sum(1 << p for p in occ_a) | sum(1 << (q + m) for q in occ_b) for occ_a in combinations(range(m), na) for occ_b in combinations(range(m), n_elec - na)] for na in range(max(0, n_elec - m), min(m, n_elec) + 1)}
    dets, all_energies, all_evecs = diagonalize_by_sector(fermionic_op, sectors, n_states, shift=shift)
    energies, evecs = all_energies[:n_states], all_evecs[:, :n_states]
    s2 = np.asarray([compute_s2_expectation(dets, evecs[:, i], m) for i in range(n_states)], dtype=float)
    return total_dim, energies, s2

def determinants_to_circuits(dets: list[int], evecs: np.ndarray, num_spin_orbitals: int) -> list[QuantumCircuit]:
    """Compile sparse determinant statevectors into purely unitary U/CX circuits (no initialize/reset)."""
    circuits: list[QuantumCircuit] = []
    for col in range(evecs.shape[1]):
        terms = [(det, complex(amp)) for det, amp in zip(dets, evecs[:, col]) if abs(amp) > 1e-12]
        qc = QuantumCircuit(num_spin_orbitals)
        if not terms:
            circuits.append(qc)
            continue

        norm = float(np.linalg.norm([a for _, a in terms]))
        terms = [(d, a / norm) for d, a in terms]
        active_qubits = sorted({q for d, _ in terms for q in range(num_spin_orbitals) if (d >> q) & 1})
        if not active_qubits:
            qc.global_phase = float(np.angle(terms[0][1]))
            circuits.append(qc)
            continue

        sub_sv = np.zeros(1 << len(active_qubits), dtype=complex)
        for d, a in terms:
            sub_sv[sum(((d >> q) & 1) << bit for bit, q in enumerate(active_qubits))] = a

        def _prep_subspace(qubits: list[int], vec: np.ndarray, ctrls: list[int]) -> None:
            if not qubits:
                ph = float(np.angle(vec[0]))
                if abs(ph) > 1e-12:
                    qc.p(ph, ctrls[0]) if len(ctrls) == 1 else qc.mcp(ph, ctrls[:-1], ctrls[-1])
                return
            half = 1 << (len(qubits) - 1)
            v0, v1 = vec[:half], vec[half:]
            n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
            if float(np.hypot(n0, n1)) < 1e-15:
                return
            target, rest = qubits[-1], qubits[:-1]
            theta = 2.0 * float(np.arctan2(n1, n0))
            if abs(theta) > 1e-12:
                qc.mcry(theta, ctrls, target) if ctrls else qc.ry(theta, target)
            if n0 > 1e-14:
                qc.x(target)
                _prep_subspace(rest, v0 / n0, ctrls + [target])
                qc.x(target)
            if n1 > 1e-14:
                _prep_subspace(rest, v1 / n1, ctrls + [target])

        _prep_subspace(active_qubits, sub_sv, [])
        circuits.append(qc)
    return qk_transpile(circuits, basis_gates=["u", "cx"], optimization_level=1)

def state_energies(
    estimator: Any, ansatze: Sequence[QuantumCircuit], operator: Any, point: np.ndarray | None = None, shift: float = 0.0
) -> np.ndarray:
    pubs = [(ansatz, operator) if point is None else (ansatz, operator, point) for ansatz in ansatze]
    return np.asarray([float(np.real(r.data.evs)) + shift for r in estimator.run(pubs).result()], dtype=float)

def _split_to_pyscf_sectors(dets: list[int], vec: np.ndarray, m: int) -> dict[tuple[int, int], np.ndarray]:
    alpha_mask = (1 << m) - 1
    grouped: dict[tuple[int, int], list[tuple[int, int, complex]]] = defaultdict(list)
    for det, amp in zip(dets, vec):
        if abs(amp) > 1e-16:
            oa, ob = det & alpha_mask, det >> m
            grouped[(oa.bit_count(), ob.bit_count())].append((oa, ob, amp))
    sectors: dict[tuple[int, int], np.ndarray] = {}
    for (na, nb), items in grouped.items():
        civec = np.zeros((fci.cistring.num_strings(m, na), fci.cistring.num_strings(m, nb)), dtype=vec.dtype)
        for oa, ob, amp in items:
            civec[fci.cistring.str2addr(m, na, oa), fci.cistring.str2addr(m, nb, ob)] = amp
        sectors[(na, nb)] = civec
    return sectors

def _eval_pyscf_ci(fn: Callable[..., np.ndarray], civec: np.ndarray, *args: Any, complex_imag: bool = False) -> np.ndarray:
    if np.iscomplexobj(civec):
        re = fn(np.ascontiguousarray(np.real(civec)), *args)
        im = fn(np.ascontiguousarray(np.imag(civec)), *args)
        return re + (1j * im if complex_imag else im)
    return fn(np.ascontiguousarray(civec), *args)

def build_spin_summed_1rdm(dets: list[int], vec: np.ndarray, m: int) -> np.ndarray:
    gamma = np.zeros((m, m), dtype=float)
    for (na, nb), civec in _split_to_pyscf_sectors(dets, vec, m).items():
        gamma += _eval_pyscf_ci(fci.direct_spin1.make_rdm1, civec, m, (na, nb), complex_imag=False)
    return 0.5 * (gamma + gamma.T)

def rotate_ci_vectors_to_no(
    dets: list[int], evecs: np.ndarray, u: np.ndarray, m: int, tol: float = 1e-12
) -> tuple[list[int], np.ndarray]:
    n_roots = evecs.shape[1]
    u_c = np.ascontiguousarray(u, dtype=float)
    rot_maps: list[dict[int, complex]] = [defaultdict(complex) for _ in range(n_roots)]
    for k in range(n_roots):
        for (na, nb), civec in _split_to_pyscf_sectors(dets, evecs[:, k], m).items():
            rot_ci = _eval_pyscf_ci(fci.addons.transform_ci_for_orbital_rotation, civec, m, (na, nb), u_c, complex_imag=True)
            strs_a = fci.cistring.gen_strings4orblist(range(m), na)
            strs_b = fci.cistring.gen_strings4orblist(range(m), nb)
            for ia, ib in zip(*np.where(np.abs(rot_ci) > tol)):
                rot_maps[k][int(strs_a[ia]) | (int(strs_b[ib]) << m)] += complex(rot_ci[ia, ib])
    no_dets = sorted({det for rm in rot_maps for det in rm})
    det_idx = {det: i for i, det in enumerate(no_dets)}
    no_evecs = np.zeros((len(no_dets), n_roots), dtype=evecs.dtype)
    for k, rm in enumerate(rot_maps):
        for det, amp in rm.items():
            no_evecs[det_idx[det], k] = amp if np.iscomplexobj(no_evecs) else float(np.real(amp))
    return no_dets, no_evecs

def transform_to_no_basis(dets: list[int], sci_vecs: np.ndarray, sci_energies: np.ndarray, all_sci_vecs: np.ndarray, 
                          all_sci_energies: np.ndarray, target_idx: int, h1e: np.ndarray, h2e: np.ndarray, mo_coeff: np.ndarray, 
                          m: int, n_spin: int, shift: float, occ_threshold: float, virt_threshold: float, mapper: Any, estimator: Any, 
                          deg_tol: float = 1e-8) -> dict[str, Any]:
    """Build equal-weight 1-RDM over all roots degenerate with target_idx, classify NOs, and rotate the nis initial states."""
    deg_indices = [int(i) for i in np.flatnonzero(np.abs(all_sci_energies - all_sci_energies[target_idx]) <= deg_tol)]
    gamma = sum((build_spin_summed_1rdm(dets, all_sci_vecs[:, i], m) for i in deg_indices), np.zeros((m, m), dtype=float)) / len(deg_indices)
    evals, evecs = np.linalg.eigh(gamma)
    order = np.argsort(evals)[::-1]
    noons = np.clip(evals[order], 0.0, 2.0)
    u = evecs[:, order]
    e_bar = 1e-7
    oi_sp = [p for p, n in enumerate(noons) if n > occ_threshold - e_bar]
    oa_sp = [p for p, n in enumerate(noons) if 1.0 - e_bar < n <= occ_threshold - e_bar]
    va_sp = [p for p, n in enumerate(noons) if virt_threshold - e_bar < n <= 1.0 - e_bar]
    vi_sp = [p for p, n in enumerate(noons) if n <= virt_threshold - e_bar]

    inactive_occ = oi_sp + [p + m for p in oi_sp]
    active_occ = oa_sp + [p + m for p in oa_sp]
    active_virt = va_sp + [p + m for p in va_sp]
    inactive_virt = vi_sp + [p + m for p in vi_sp]

    h1e_no = u.T @ h1e @ u
    h2e_no = np.einsum("pi,qj,pqrs,rk,sl->ijkl", u, u, h2e, u, u, optimize=True)
    elec_energy = ElectronicEnergy.from_raw_integrals(h1e_no, h2e_no)
    elec_energy.constants = {"shift": shift}
    fermionic_op = elec_energy.second_q_op()
    qubit_op = mapper.map(fermionic_op)

    no_dets, sci_vecs_no = rotate_ci_vectors_to_no(dets, sci_vecs, u, m)
    init_states = qk_transpile(determinants_to_circuits(no_dets, sci_vecs_no, n_spin), optimization_level=1)
    initial_energies = state_energies(estimator, init_states, qubit_op, shift=shift)

    return {"rdm1_spatial": gamma, "noons": noons, "no_transform": u, "no_coeff": mo_coeff @ u,
             "spatial_classes": (oi_sp, oa_sp, va_sp, vi_sp), "deg_indices": deg_indices, 
             "inactive_occ": inactive_occ, "active_occ": active_occ, "active_virt": active_virt, 
             "inactive_virt": inactive_virt, "active_orbitals": active_occ + active_virt, 
             "h1e_no": h1e_no, "h2e_no": h2e_no, "fermionic_op": fermionic_op, "qubit_op": qubit_op, 
             "no_determinants": no_dets, "sci_eigenvectors_no": sci_vecs_no, "init_states": init_states, 
             "initial_energies": initial_energies, "max_rot_err": float(np.max(np.abs(initial_energies - sci_energies)))}