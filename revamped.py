from __future__ import annotations

import json
import multiprocessing as mp
import os
import signal
import warnings
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
from qiskit import transpile as qk_transpile
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import EvolvedOperatorAnsatz
from qiskit.primitives import StatevectorEstimator
from qiskit_algorithms.optimizers import L_BFGS_B
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
from qiskit_nature.second_q.mappers import JordanWignerMapper
from qiskit_nature.second_q.problems import ElectronicStructureProblem

from ci_utils import build_cis_initial_states, determinants_to_circuits, run_hf_scf, solve_exact_fixed_n, state_energies, transform_to_no_basis
from operators import assemble_screened_ansatz, build_operator_pools, build_s_candidates, resolve_final_paulis, screen_cluster_pool, screen_s_pool
from ss_vqe import SS_VQE

warnings.filterwarnings("ignore")

_STAGE_ORDER = ["HF_SOLVER", "initialize_states", "compute_1rdm", "compute_exact_spectrum", "pool_creator", "screen_clusters", "screener", "ansatz_assembler", "final_vqe_runner"]

class ss_compass_vqe:
    _CHK_SCALARS = ("hf_energy", "nuclear_repulsion", "shift", "best_cost")
    _CHK_INTS = ("n_electrons", "num_spatial_orbitals", "num_spin_orbitals", "ncore", "vqe_eval_count")
    _CHK_LISTS = ("sci_determinants", "no_determinants", "inactive_occ", "active_occ", "active_virt", "inactive_virt", "active_orbitals")
    _CHK_ARRAYS = ("mo_coeff", "mo_energy", "mo_occ", "h1e", "h2e", "sci_eigenvectors", "sci_energies", "sci_s2", "sci_all_eigenvectors", "sci_all_energies", "rdm1_spatial", "noons", "no_transform", "no_coeff", "h1e_no", "h2e_no", "sci_eigenvectors_no", "initial_energies", "exact_energies", "exact_s2", "initial_point", "state_energies", "latest_params", "latest_state_energies", "best_params", "best_state_energies")

    def __init__(self, coordinates: str, spin: int, charge: int, basis_set: str, weights: Sequence[float], no_init_states: int, threshold: Sequence[float], screening_weights: Sequence[float] | None = None, nfc: bool = True, log_file: str | Path | None = None, occ_threshold: float = 1.90, virt_threshold: float = 0.1) -> None:
        self.coordinates = coordinates
        self.spin = int(spin)
        self.charge = int(charge)
        self.basis_set = basis_set
        self.no_init_states = int(no_init_states)
        self.nfc = bool(nfc)
        self.occ_threshold = float(occ_threshold)
        self.virt_threshold = float(virt_threshold)

        if screening_weights is None:
            sum_w = float(sum(weights))
            screening_weights = [float(w) / sum_w for w in weights[::-1]]

        self.weights = np.asarray(weights, dtype=float)
        self.screening_weights = np.asarray(screening_weights, dtype=float)
        self.threshold = np.asarray(threshold, dtype=float)

        if self.no_init_states < 1:
            raise ValueError("no_init_states must be >= 1.")
        if len(self.weights) != self.no_init_states or len(self.screening_weights) != self.no_init_states:
            raise ValueError("weights and screening_weights must have length no_init_states.")
        if self.threshold.shape != (2,) or np.any(self.threshold < 0):
            raise ValueError("threshold must be a 2-element non-negative sequence [Cluster_thresh, S_thresh].")

        sched_getaffinity = getattr(os, "sched_getaffinity", None)
        self.n_workers = len(cast(Any, sched_getaffinity(0))) if callable(sched_getaffinity) else (os.cpu_count() or 1)
        self._mp_ctx = mp.get_context("spawn")
        self.estimator = StatevectorEstimator()
        self.optimizer = L_BFGS_B(maxfun=200_000, maxiter=10_000)
        self.mapper = JordanWignerMapper()

        now_dt = datetime.now().astimezone()
        self.job_id = f"{now_dt.day}.{now_dt.month}.{now_dt.year}.{now_dt.hour:02d}.{now_dt.minute:02d}.{now_dt.second:02d}"
        self.log_path = Path(log_file) if log_file is not None else Path(f"ss_compass_vqe_{self.job_id}.log")
        self.chk_path = self.log_path.with_name(self.log_path.stem + ".chk.npz")
        self._log_fh = None
        self._stdout_alive = True
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        self._current_stage = "INIT"
        self._completed_stage: str | None = None
        self._run_start: float | None = None

        # Stage 1: HF_SOLVER
        self.es_problem: ElectronicStructureProblem | None = None
        self.mf: Any = None
        self.hf_energy: float | None = None
        self.nuclear_repulsion: float | None = None
        self.shift: float | None = None
        self.num_particles: tuple[int, int] | None = None
        self.n_electrons: int | None = None
        self.num_spatial_orbitals: int | None = None
        self.num_spin_orbitals: int | None = None
        self.ncore: int = 0
        self.mo_coeff: np.ndarray | None = None
        self.mo_energy: np.ndarray | None = None
        self.mo_occ: np.ndarray | None = None
        self.h1e: np.ndarray | None = None
        self.h2e: np.ndarray | None = None
        self.fermionic_op: Any = None
        self.qubit_op: Any = None

        # Stage 2: initialize_states
        self.sci_determinants: list[int] | None = None
        self.sci_eigenvectors: np.ndarray | None = None
        self.sci_energies: np.ndarray | None = None
        self.sci_s2: np.ndarray | None = None
        self.sci_all_eigenvectors: np.ndarray | None = None
        self.sci_all_energies: np.ndarray | None = None

        # Stage 3: compute_1rdm
        self.rdm1_spatial: np.ndarray | None = None
        self.noons: np.ndarray | None = None
        self.no_transform: np.ndarray | None = None
        self.no_coeff: np.ndarray | None = None
        self.inactive_occ: list[int] = []
        self.active_occ: list[int] = []
        self.active_virt: list[int] = []
        self.inactive_virt: list[int] = []
        self.active_orbitals: list[int] = []
        self.h1e_no: np.ndarray | None = None
        self.h2e_no: np.ndarray | None = None
        self.no_determinants: list[int] | None = None
        self.sci_eigenvectors_no: np.ndarray | None = None
        self.init_states: list[QuantumCircuit] | None = None
        self.initial_energies: np.ndarray | None = None

        # Stage 3b: Exact fixed-N reference spectrum
        self.exact_energies: np.ndarray | None = None
        self.exact_s2: np.ndarray | None = None

        # Stage 4-7: Pools, screening, ansatz & VQE state
        self.cluster_excitations: list[Any] = []
        self.sh_excitations: list[Any] = []
        self.sp_excitations: list[Any] = []
        self.cluster_paulis: list[Any] = []
        self.sh_paulis: list[Any] = []
        self.sp_paulis: list[Any] = []
        self.cluster_screen: list[tuple[float, int, str, float, np.ndarray]] = []
        self.cluster_screening_data: list[dict[str, Any]] = []
        self.s_candidates: list[tuple[Any, ...]] = []
        self.s_by_rank: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        self.s_screening_data: list[dict[str, Any]] = []
        self._s_partial_results: dict[int, Any] = {}
        self.final_paulis: list[Any] = []
        self.final_op_info: list[dict[str, Any]] = []
        self.initial_point: np.ndarray | None = None
        self.final_ansatze: list[QuantumCircuit] | None = None
        self.final_result: Any = None
        self.state_energies: np.ndarray | None = None
        self.vqe_eval_count: int = 0
        self.latest_params: np.ndarray | None = None
        self.latest_state_energies: np.ndarray | None = None
        self.best_cost: float = float("inf")
        self.best_params: np.ndarray | None = None
        self.best_state_energies: np.ndarray | None = None

    # ------------------------------------------------------------------
    # Logging & Atomic Checkpointing
    # ------------------------------------------------------------------
    def _ensure_log(self, append: bool = False) -> None:
        if self._log_fh is not None and not self._log_fh.closed:
            return
        mode = "a" if append and self.log_path.exists() else "w"
        self._log_fh = open(self.log_path, mode, encoding="utf-8", buffering=1)
        if mode == "w":
            now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
            scf_tag = "RHF" if self.spin == 0 else "ROHF"
            self._log("*" * 74)
            self._log(" SS-COMPASS-VQE  |  Subspace-Search Commutativity-Screened VQE")
            self._log(f" Job ID: {self.job_id}  |  Started: {now}  |  Workers: {self.n_workers}")
            self._log("*" * 74)
            self._log("-" * 74)
            self._log(f" # {scf_tag}/{self.basis_set}  NFC={self.nfc}  NIS={self.no_init_states}  Thresh=({self.threshold[0]:.2e}, {self.threshold[1]:.2e})")
            self._log(f"   NOON_Cutoffs = ({self.occ_threshold:.2f}, {self.virt_threshold:.2f})")
            self._log(f"   Weights      = {np.array2string(self.weights, precision=6)}")
            self._log(f"   Scr_Weights  = {np.array2string(self.screening_weights, precision=6)}")
            self._log("-" * 74)
            self._log(f" Charge = {self.charge:2d}   Multiplicity = {self.spin + 1} (2S = {self.spin})")
            self._log(f" Checkpoint file: {self.chk_path}")
            self._log("-" * 74)

    def _log(self, line: str = "", also_stdout: bool = True) -> None:
        self._ensure_log(append=True)
        assert self._log_fh is not None
        self._log_fh.write(line + "\n")
        self._log_fh.flush()
        os.fsync(self._log_fh.fileno())
        if also_stdout and self._stdout_alive:
            try:
                print(line, flush=True)
            except OSError:
                self._stdout_alive = False

    def _log_stage_header(self, stage_name: str) -> None:
        self._current_stage = stage_name
        idx = _STAGE_ORDER.index(stage_name) + 1 if stage_name in _STAGE_ORDER else 0
        now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        self._log(f"\n{'='*74}\n [Stage {idx}/{len(_STAGE_ORDER)}] Entering {stage_name}  ({now})\n{'='*74}")

    def _require(self, *attrs: str) -> None:
        missing = [a for a in attrs if getattr(self, a, None) is None]
        if missing:
            raise RuntimeError(f"Cannot run {self._current_stage}: missing prerequisite attribute(s) {missing}.")

    def _write_json(self, suffix: str, data: Any) -> Path:
        path = self.log_path.with_name(self.log_path.stem + suffix)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        return path

    def save_checkpoint(self, completed_stage: str | None = None) -> None:
        if completed_stage is not None:
            self._completed_stage = completed_stage

        payload: dict[str, Any] = {"job_id": np.array(self.job_id), "coordinates": np.array(self.coordinates), "spin": np.array(self.spin), "charge": np.array(self.charge), 
                                   "basis_set": np.array(self.basis_set), "weights": self.weights, "screening_weights": self.screening_weights, "no_init_states": np.array(self.no_init_states), 
                                   "threshold": self.threshold, "nfc": np.array(self.nfc), "occ_threshold": np.array(self.occ_threshold), "virt_threshold": np.array(self.virt_threshold), 
                                   "completed_stage": np.array(self._completed_stage or ""), "current_stage": np.array(self._current_stage)}

        for key in (*self._CHK_SCALARS, *self._CHK_INTS, *self._CHK_LISTS, *self._CHK_ARRAYS, "num_particles"):
            val = getattr(self, key, None)
            if val is not None:
                payload[key] = val if isinstance(val, np.ndarray) else np.asarray(val)

        for name, val in (("cluster_screen", self.cluster_screen), ("s_by_rank", dict(self.s_by_rank)), ("_s_partial_results", self._s_partial_results), ("final_op_info", self.final_op_info)):
            if val:
                payload[name] = np.array(val, dtype=object)

        tmp_path = self.chk_path.with_name(self.chk_path.name + ".tmp.npz")
        np.savez(tmp_path, **payload)
        os.replace(tmp_path, self.chk_path)

    @classmethod
    def resume(cls, checkpoint_path: str | Path, log_file: str | Path | None = None) -> ss_compass_vqe:
        """Restore solver state from a .chk.npz checkpoint file."""
        chk_p = Path(checkpoint_path)
        chk = np.load(chk_p, allow_pickle=True)
        resolved_log = Path(log_file) if log_file is not None else chk_p.with_name(chk_p.name.removesuffix(".chk.npz") + ".log")
        obj = cls(coordinates=str(chk["coordinates"].item()), spin=int(chk["spin"].item()), charge=int(chk["charge"].item()), basis_set=str(chk["basis_set"].item()), weights=chk["weights"].tolist(), no_init_states=int(chk["no_init_states"].item()), threshold=chk["threshold"].tolist(), screening_weights=chk["screening_weights"].tolist(), nfc=bool(chk["nfc"].item()), log_file=resolved_log, occ_threshold=float(chk["occ_threshold"].item()) if "occ_threshold" in chk else 1.90, virt_threshold=float(chk["virt_threshold"].item()) if "virt_threshold" in chk else 0.1)

        if "job_id" in chk and str(chk["job_id"].item()):
            obj.job_id = str(chk["job_id"].item())

        for key in cls._CHK_SCALARS:
            if key in chk:
                setattr(obj, key, float(chk[key].item()))
        for key in cls._CHK_INTS:
            if key in chk:
                setattr(obj, key, int(chk[key].item()))
        for key in cls._CHK_LISTS:
            if key in chk:
                setattr(obj, key, chk[key].tolist())
        for key in cls._CHK_ARRAYS:
            if key in chk:
                setattr(obj, key, chk[key])

        if "num_particles" in chk:
            obj.num_particles = tuple(int(x) for x in chk["num_particles"].tolist())  # type: ignore[assignment]
        if "cluster_screen" in chk:
            obj.cluster_screen = list(chk["cluster_screen"].tolist())
        if "s_by_rank" in chk:
            obj.s_by_rank = defaultdict(list, chk["s_by_rank"].item())
        if "_s_partial_results" in chk:
            obj._s_partial_results = chk["_s_partial_results"].item()
        if "final_op_info" in chk:
            obj.final_op_info = list(chk["final_op_info"].tolist())
        obj._completed_stage = str(chk["completed_stage"].item()) or None

        h1, h2 = (obj.h1e_no, obj.h2e_no) if (obj.h1e_no is not None and obj.h2e_no is not None) else (obj.h1e, obj.h2e)
        if h1 is not None and h2 is not None and obj.shift is not None:
            elec = ElectronicEnergy.from_raw_integrals(h1, h2)
            elec.constants = {"shift": obj.shift}
            obj.fermionic_op = elec.second_q_op()
            obj.qubit_op = obj.mapper.map(obj.fermionic_op)

        if obj.no_determinants is not None and obj.sci_eigenvectors_no is not None and obj.num_spin_orbitals is not None:
            obj.init_states = determinants_to_circuits(obj.no_determinants, obj.sci_eigenvectors_no, obj.num_spin_orbitals)

        if obj._completed_stage in {"pool_creator", "screen_clusters", "screener", "ansatz_assembler", "final_vqe_runner"} and obj.num_spatial_orbitals is not None and obj.num_particles is not None:
            pools = build_operator_pools(obj.num_spatial_orbitals, obj.num_particles, obj.mapper, obj.inactive_occ, obj.active_occ, obj.active_virt, obj.inactive_virt)
            for k, v in pools.items():
                setattr(obj, k, v)
            if obj._completed_stage in {"ansatz_assembler", "final_vqe_runner"} and obj.final_op_info and obj.init_states is not None:
                obj.final_paulis = resolve_final_paulis(obj.final_op_info, pools, obj.num_particles, obj.num_spatial_orbitals, obj.mapper)
                obj.final_ansatze = [EvolvedOperatorAnsatz(obj.final_paulis, initial_state=ref) for ref in obj.init_states]

        now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        obj._log(f"\n{'*'*74}\n RESTORED FROM CHECKPOINT at {now} | Job ID: {obj.job_id} | Last stage: {obj._completed_stage or 'NONE'}\n{'*'*74}")
        return obj

    # ------------------------------------------------------------------
    # Pipeline Stages 1–7
    # ------------------------------------------------------------------
    def HF_SOLVER(self) -> dict[str, Any]:
        stage_start = perf_counter()
        self._log_stage_header("HF_SOLVER")
        scf_data = run_hf_scf(self.coordinates, self.charge, self.spin, self.basis_set, self.nfc, self.mapper)
        scf_tag = scf_data.pop("scf_tag")
        for k, v in scf_data.items():
            setattr(self, k, v)

        self._log(f" SCF Done:  E({scf_tag}) = {self.hf_energy:18.12f} Ha  |  Active MOs = {self.num_spatial_orbitals} (Core = {self.ncore})")
        self._log(f" Active Electrons: N_alpha = {cast(tuple[int, int], self.num_particles)[0]}, N_beta = {cast(tuple[int, int], self.num_particles)[1]} (Total N = {self.n_electrons})")
        self._log(f" Nuclear Repulsion = {self.nuclear_repulsion:16.12f} Ha  |  Shift = {self.shift:16.12f} Ha")
        self._log(f" HF_SOLVER completed in {perf_counter() - stage_start:.2f} s.")
        self.save_checkpoint("HF_SOLVER")
        return {k: scf_data[k] for k in ("hf_energy", "num_particles", "n_electrons", "num_spatial_orbitals", "mo_coeff", "mo_energy", "mo_occ", "h1e", "h2e", "shift")}

    def initialize_states(self) -> dict[str, Any]:
        stage_start = perf_counter()
        self._log_stage_header("initialize_states")
        self._require("mf", "fermionic_op", "num_spatial_orbitals", "num_spin_orbitals", "n_electrons", "shift")

        self.sci_determinants, self.sci_energies, self.sci_eigenvectors, self.sci_s2, self.sci_all_energies, self.sci_all_eigenvectors, sectors = build_cis_initial_states(self.mf, self.fermionic_op, self.ncore, cast(int, self.num_spatial_orbitals), cast(int, self.num_spin_orbitals), cast(int, self.n_electrons), self.no_init_states, cast(float, self.shift))
        self._log(f" Spin sectors explored (N={self.n_electrons}): {sectors}")
        self._log(f" CSF-closed fixed-N CIS determinant space dimension: {len(self.sci_determinants)}")
        self._log(f"   {'Root':>4}   {'E_SCI (Ha)':>18}   {'Delta_E (Ha)':>14}   {'<S^2>':>8}   {'Mult':>4}")
        self._log(f"   {'-'*4}   {'-'*18}   {'-'*14}   {'-'*8}   {'-'*4}")
        e0 = self.sci_energies[0]
        for i, (en, s2) in enumerate(zip(self.sci_energies, self.sci_s2)):
            mult = int(round(np.sqrt(max(0.0, 1.0 + 4.0 * s2))))
            self._log(f"   {i:>4}   {en:18.12f}   {en - e0:14.8f}   {s2:8.4f}   {mult:>4}")
        self._log(f" initialize_states completed in {perf_counter() - stage_start:.2f} s.")
        self.save_checkpoint("initialize_states")
        return {"sci_determinants": self.sci_determinants, "sci_eigenvectors": self.sci_eigenvectors, "sci_energies": self.sci_energies, "sci_s2": self.sci_s2}

    def compute_1rdm(self, state_index: int | None = None) -> dict[str, Any]:
        stage_start = perf_counter()
        self._log_stage_header("compute_1rdm")
        self._require("sci_determinants", "sci_eigenvectors", "sci_energies", "h1e", "h2e", "mo_coeff", "num_spatial_orbitals", "num_spin_orbitals", "shift")
        m = cast(int, self.num_spatial_orbitals)
        sci_energies = cast(np.ndarray, self.sci_energies)
        sci_vecs = cast(np.ndarray, self.sci_eigenvectors)
        all_sci_energies = self.sci_all_energies if self.sci_all_energies is not None else sci_energies
        all_sci_vecs = self.sci_all_eigenvectors if self.sci_all_eigenvectors is not None else sci_vecs
        target_idx = (self.no_init_states - 1) if state_index is None else int(state_index)
        if not 0 <= target_idx < len(sci_energies):
            raise ValueError(f"state_index {target_idx} out of range for {len(sci_energies)} states.")

        no_data = transform_to_no_basis(cast(list[int], self.sci_determinants), sci_vecs, sci_energies, all_sci_vecs, all_sci_energies, target_idx, cast(np.ndarray, self.h1e), cast(np.ndarray, self.h2e), cast(np.ndarray, self.mo_coeff), m, cast(int, self.num_spin_orbitals), cast(float, self.shift), self.occ_threshold, self.virt_threshold, self.mapper, self.estimator)
        oi_sp, oa_sp, va_sp, _ = no_data.pop("spatial_classes")
        deg_indices = no_data.pop("deg_indices")
        max_rot_err = no_data.pop("max_rot_err")
        for k, v in no_data.items():
            setattr(self, k, v)

        self._log(f" 1-RDM state-averaged over degenerate root(s) {deg_indices} (g={len(deg_indices)}, E={sci_energies[target_idx]:.10f} Ha)")
        self._log(f"   {'NO':>3}   {'NOON':>10}   {'Class':<16}   {'Spin-Orbitals (a, b)'}")
        self._log(f"   {'-'*3}   {'-'*10}   {'-'*16}   {'-'*20}")
        for p, occ_num in enumerate(cast(np.ndarray, self.noons)):
            cls_tag = "O_I (Inact-Occ)" if p in oi_sp else "O_A (Act-Occ)" if p in oa_sp else "V_A (Act-Virt)" if p in va_sp else "V_I (Inact-Virt)"
            self._log(f"   {p:>3}   {occ_num:10.6f}   {cls_tag:<16}   ({p}, {p + m})")
        self._log(f" Unitary NO-basis invariance check: max |E_NO - E_SCI| = {max_rot_err:.2e} Ha")
        self._log(f" Compiled {len(cast(list[QuantumCircuit], self.init_states))} sparse Givens circuits on {self.num_spin_orbitals} NO qubits.")
        self._log(f" compute_1rdm completed in {perf_counter() - stage_start:.2f} s.")
        self.save_checkpoint("compute_1rdm")
        return {k: no_data[k] for k in ("noons", "no_transform", "inactive_occ", "active_occ", "active_virt", "inactive_virt", "init_states", "initial_energies")}

    def compute_exact_spectrum(self) -> np.ndarray:
        stage_start = perf_counter()
        self._log_stage_header("compute_exact_spectrum")
        self._require("fermionic_op", "num_spatial_orbitals", "num_spin_orbitals", "n_electrons", "shift")

        total_dim, self.exact_energies, self.exact_s2 = solve_exact_fixed_n(self.fermionic_op, cast(int, self.num_spatial_orbitals), cast(int, self.num_spin_orbitals), cast(int, self.n_electrons), self.no_init_states, cast(float, self.shift))
        self._log(f" Fixed-N Hilbert space dimension (N={self.n_electrons}, 2M={self.num_spin_orbitals}): {total_dim}")
        for i, (ex, s2) in enumerate(zip(self.exact_energies, self.exact_s2)):
            mult = int(round(np.sqrt(max(0.0, 1.0 + 4.0 * s2))))
            self._log(f"   Exact Root {i:>2}: {ex:18.12f} Ha  |  <S^2> = {s2:8.4f}  |  Mult = {mult}")
        self._log(f" compute_exact_spectrum completed in {perf_counter() - stage_start:.2f} s.")
        self.save_checkpoint("compute_exact_spectrum")
        return self.exact_energies

    def pool_creator(self) -> dict[str, Any]:
        stage_start = perf_counter()
        self._log_stage_header("pool_creator")
        self._require("num_spatial_orbitals", "num_particles")
        m = cast(int, self.num_spatial_orbitals)
        pools = build_operator_pools(m, cast(tuple[int, int], self.num_particles), self.mapper, self.inactive_occ, self.active_occ, self.active_virt, self.inactive_virt)
        for key, val in pools.items():
            setattr(self, key, val)

        n_singles = sum(1 for ex in self.cluster_excitations if len(ex[0]) == 1)
        n_doubles = len(self.cluster_excitations) - n_singles
        n_sh_ss = sum(1 for ex in self.sh_excitations if (ex[0][0] < m) == (ex[0][1] < m))
        n_sp_ss = sum(1 for ex in self.sp_excitations if (ex[0][0] < m) == (ex[0][1] < m))
        self._log(f" NO-Basis Operator Pools (OP + SS Scatterers, Active CSO = {self.active_orbitals}):")
        self._log(f"   Clusters = {len(self.cluster_paulis)} (Singles = {n_singles}, Doubles = {n_doubles})  |  Sh = {len(self.sh_paulis)} (OP = {len(self.sh_paulis) - n_sh_ss}, SS = {n_sh_ss})  |  Sp = {len(self.sp_paulis)} (OP = {len(self.sp_paulis) - n_sp_ss}, SS = {n_sp_ss})")
        self._log(f" pool_creator completed in {perf_counter() - stage_start:.2f} s.")
        self.save_checkpoint("pool_creator")
        return pools

    def screener(self) -> dict[str, Any]:
        stage_start = perf_counter()
        self._log_stage_header("screener")
        self._require("qubit_op", "init_states", "initial_energies", "shift", "cluster_paulis", "num_spatial_orbitals")

        if self._completed_stage != "screen_clusters":
            t0 = perf_counter()
            self.cluster_screen, self.cluster_screening_data = screen_cluster_pool(self.cluster_paulis, self.cluster_excitations, cast(list[QuantumCircuit], self.init_states), self.qubit_op, cast(float, self.shift), self.weights, self.screening_weights, cast(np.ndarray, self.initial_energies), float(self.threshold[0]), self.n_workers, self._mp_ctx, self._log)
            n_acc_s = sum(1 for item in self.cluster_screen if item[2] == "Single")
            self._log(f" Saved Cluster screening data to {self._write_json('_cluster_screening.json', self.cluster_screening_data)}")
            self._log(f" _screen_clusters accepted {len(self.cluster_screen)}/{len(self.cluster_paulis)} (Singles = {n_acc_s}, Doubles = {len(self.cluster_screen) - n_acc_s}) in {perf_counter() - t0:.2f} s.")
            self.save_checkpoint("screen_clusters")

        t0 = perf_counter()
        self.s_candidates = build_s_candidates(self.cluster_screen, self.cluster_excitations, self.sh_excitations, self.sp_excitations, self.active_orbitals)

        def checkpoint_s(p: dict[int, Any]) -> None:
            self._s_partial_results = dict(p)
            self.save_checkpoint()

        self.s_by_rank, self.s_screening_data = screen_s_pool(self.s_candidates, self.cluster_paulis, self.sh_paulis, self.sp_paulis, self.sh_excitations, self.sp_excitations, cast(int, self.num_spatial_orbitals), cast(list[QuantumCircuit], self.init_states), self.qubit_op, cast(float, self.shift), self.weights, self.screening_weights, float(self.threshold[1]), self.n_workers, self._mp_ctx, self._log, cached_results=self._s_partial_results, checkpoint_fn=checkpoint_s)
        self._s_partial_results = {}
        acc_s = [item for items in self.s_by_rank.values() for item in items]
        counts = {lbl: sum(1 for item in acc_s if item[2] == lbl) for lbl in ("OP-S-hole", "SS-S-hole", "OP-S-particle", "SS-S-particle")}
        self._log(f" Saved S-scatterer screening data to {self._write_json('_s_screening.json', self.s_screening_data)}")
        self._log(f" _screen_s accepted {len(acc_s)}/{len(self.s_candidates)} (OP-Sh={counts['OP-S-hole']}, SS-Sh={counts['SS-S-hole']}, OP-Sp={counts['OP-S-particle']}, SS-Sp={counts['SS-S-particle']}) in {perf_counter() - t0:.2f} s.")
        self._log(f" screener completed in {perf_counter() - stage_start:.2f} s.")
        self.save_checkpoint("screener")
        return {"cluster_screen": self.cluster_screen, "s_by_rank": dict(self.s_by_rank), "cluster_screening": self.cluster_screening_data, "s_screening": self.s_screening_data}

    def ansatz_assembler(self, init_states: list[QuantumCircuit] | None = None) -> list[QuantumCircuit]:
        stage_start = perf_counter()
        self._log_stage_header("ansatz_assembler")
        if init_states is not None:
            self.init_states = init_states
        self._require("init_states")

        final_paez, final_op_info, initial_point, final_ansatze = assemble_screened_ansatz(self.cluster_screen, self.cluster_excitations, self.cluster_paulis, self.s_by_rank, cast(list[QuantumCircuit], self.init_states))
        self.final_paulis = final_paez
        self.final_op_info = final_op_info
        self.initial_point = initial_point
        self.final_ansatze = cast(list[QuantumCircuit], final_ansatze)
        self._log(f" Assembled Ansatz: {len(self.final_paulis)} operator(s), {len(self.initial_point)} parameter(s).")
        self._log(f"   {'#':>4}   {'Type':<14}   {'Excitation':<30}   {'Theta_Init':>10}")
        self._log(f"   {'-'*4}   {'-'*14}   {'-'*30}   {'-'*10}")
        for i, info in enumerate(self.final_op_info, 1):
            self._log(f"   {i:>4}   {info['type']:<14}   {str(info['excitation']):<30}   {info['theta']:10.6f}")
        self._log(f" ansatz_assembler completed in {perf_counter() - stage_start:.2f} s.")
        self.save_checkpoint("ansatz_assembler")
        return self.final_ansatze

    def final_vqe_runner(self, log_interval: int = 1, checkpoint_interval: int = 25) -> dict[str, Any]:
        stage_start = perf_counter()
        self._log_stage_header("final_vqe_runner")
        self._require("qubit_op", "final_ansatze", "initial_point", "shift")

        ansatze = cast(list[QuantumCircuit], self.final_ansatze)
        circuits = ansatze if isinstance(self.estimator, StatevectorEstimator) else qk_transpile(ansatze, optimization_level=1)
        e_shift, w_sum = cast(float, self.shift), float(np.sum(self.weights))
        start_pt = np.asarray(self.best_params, dtype=np.float64) if (self.best_params is not None and len(self.best_params) == len(cast(np.ndarray, self.initial_point))) else np.asarray(self.initial_point, dtype=np.float64)
        self._log(f" Starting Global SS-VQE: {len(start_pt)} parameters | {len(circuits)} states | Resumed evals = {self.vqe_eval_count}")

        def _vqe_callback(_eval_count: int, params: np.ndarray, cost: float, metadata: dict[str, Any]) -> None:
            self.vqe_eval_count += 1
            step = self.vqe_eval_count
            p_copy = np.asarray(params, dtype=float).copy()
            self.latest_params = p_copy
            total_cost = float(cost) + w_sum * e_shift
            raw_e = metadata.get("state_energies")
            cur_e = (np.asarray(raw_e, dtype=float) + e_shift) if raw_e is not None else None

            improved = total_cost < self.best_cost
            if improved:
                self.best_cost, self.best_params = total_cost, p_copy.copy()
                if cur_e is not None:
                    self.best_state_energies = cur_e.copy()

            if step == 1 or step % log_interval == 0:
                e_str = "[" + ", ".join(f"{val:.8f}" for val in cur_e) + "]" if cur_e is not None else "N/A"
                self._log(f"   Eval {step:>5d} | Weighted E = {total_cost:16.10f} Ha | States = {e_str} | Best = {self.best_cost:16.10f} Ha")

            if improved or (checkpoint_interval > 0 and step % checkpoint_interval == 0):
                self.latest_state_energies = cur_e.copy() if cur_e is not None else state_energies(self.estimator, circuits, self.qubit_op, p_copy, shift=e_shift)
                self.save_checkpoint()

        interrupted: dict[str, int | None] = {"sig": None}
        prev_int, prev_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, lambda s, _: (_ for _ in ()).throw(KeyboardInterrupt(interrupted.update(sig=s))))
        signal.signal(signal.SIGTERM, lambda s, _: (_ for _ in ()).throw(KeyboardInterrupt(interrupted.update(sig=s))))

        try:
            solver = SS_VQE(cast(Any, self.estimator), circuits, self.weights, self.optimizer, initial_point=start_pt, callback=_vqe_callback)
            self.final_result = solver.compute_minimum_eigenvalue(self.qubit_op)
            opt_params = np.asarray(self.final_result.optimal_point, dtype=float)
            self.state_energies = state_energies(self.estimator, circuits, self.qubit_op, opt_params, shift=e_shift)
            self.best_params, self.best_state_energies = opt_params.copy(), self.state_energies.copy()
            self.best_cost = float(np.dot(self.weights, self.state_energies))
        except KeyboardInterrupt:
            self._log(f"\n [WARN] Interrupted (signal={interrupted['sig']}) at eval {self.vqe_eval_count}. Saving recovery checkpoint...")
            if self.best_params is not None:
                self.best_state_energies = state_energies(self.estimator, circuits, self.qubit_op, self.best_params, shift=e_shift)
                self.state_energies = self.best_state_energies.copy()
            self.save_checkpoint()
            raise
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

        has_ex = self.exact_energies is not None
        self._log(f"\n {'Root':>4}   {'E_Init (Ha)':>18}   {'E_SS-VQE (Ha)':>18}" + (f"   {'E_Exact (Ha)':>18}   {'Error (mHa)':>12}" if has_ex else ""))
        self._log(f" {'-'*4}   {'-'*18}   {'-'*18}" + (f"   {'-'*18}   {'-'*12}" if has_ex else ""))
        for i, e_fin in enumerate(self.state_energies):
            row = f" {i:>4}   {cast(np.ndarray, self.initial_energies)[i]:18.12f}   {e_fin:18.12f}"
            if self.exact_energies is not None:
                row += f"   {self.exact_energies[i]:18.12f}   {(e_fin - self.exact_energies[i]) * 1e3:12.6f}"
            self._log(row)

        self._log(f" final_vqe_runner completed in {perf_counter() - stage_start:.2f} s ({self.vqe_eval_count} evals).")
        self.save_checkpoint("final_vqe_runner")
        return {"state_energies": self.state_energies, "optimal_params": self.best_params, "best_cost": self.best_cost, "vqe_eval_count": self.vqe_eval_count, "cluster_screening": self.cluster_screening_data, "s_screening": self.s_screening_data, "result": self.final_result}

    def run(self, compute_exact: bool = False, rdm_state_index: int | None = None) -> dict[str, Any]:
        self._run_start = perf_counter()
        idx = _STAGE_ORDER.index(self._completed_stage) if self._completed_stage in _STAGE_ORDER else -1

        if idx < _STAGE_ORDER.index("HF_SOLVER"):
            self.HF_SOLVER()
        if idx < _STAGE_ORDER.index("initialize_states"):
            self.initialize_states()
        if idx < _STAGE_ORDER.index("compute_1rdm"):
            self.compute_1rdm(state_index=rdm_state_index)
        if compute_exact and self.exact_energies is None:
            self.compute_exact_spectrum()
        if idx < _STAGE_ORDER.index("pool_creator"):
            self.pool_creator()
        if idx < _STAGE_ORDER.index("screener"):
            self.screener()
        if idx < _STAGE_ORDER.index("ansatz_assembler"):
            self.ansatz_assembler()
        res = self.final_vqe_runner()

        self._log(f"\n{'*'*74}\n Normal termination of SS-COMPASS-VQE in {perf_counter() - self._run_start:.2f} s.\n{'*'*74}")
        if self._log_fh is not None and not self._log_fh.closed:
            self._log_fh.close()
        return res