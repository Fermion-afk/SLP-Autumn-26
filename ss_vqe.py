# IMPORTANT NOTE
# This code assumes that all the ansatz in a list of ansatz ansatze (as it is called in this code) are similar in terms
# of the number of parameters, number of qubits, Bounds of the parameter, Layout, and Share the Same initial Point

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Sequence
from time import time
from typing import Any, cast

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import EvolvedOperatorAnsatz
from qiskit.primitives import BaseEstimatorV2, StatevectorEstimator
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from qiskit.quantum_info.operators.base_operator import BaseOperator
from qiskit_algorithms import VQEResult
from qiskit_algorithms.custom_types import Transpiler
from qiskit_algorithms.exceptions import AlgorithmError
from qiskit_algorithms.gradients import BaseEstimatorGradient,ParamShiftEstimatorGradient,ReverseEstimatorGradient
from qiskit_algorithms.list_or_dict import ListOrDict
from qiskit_algorithms.minimum_eigensolvers.minimum_eigensolver import MinimumEigensolver
from qiskit_algorithms.observables_evaluator import estimate_observables
from qiskit_algorithms.optimizers import Minimizer, Optimizer, OptimizerResult
from qiskit_algorithms.utils import validate_bounds, validate_initial_point
from qiskit_algorithms.utils.set_batching import _set_default_batchsize
from qiskit_algorithms.variational_algorithm import VariationalAlgorithm

logger = logging.getLogger(__name__)

class SS_VQEResult(VQEResult):
    def __init__(self) -> None:
        super().__init__()
        self.optimal_circuits: list[QuantumCircuit] = []
        self.aux_operators_evaluated_by_state: (list[ListOrDict[tuple[complex, dict[str, Any]]] | None] | None
        ) = None

class _FastStatevectorAdjointEngine:
    """
    Exact matrix-free statevector forward + reverse-adjoint engine for
    EvolvedOperatorAnsatz circuits under StatevectorEstimator.

    Evolves |psi_k(theta)> = prod_m exp(-i * theta_m * G_m) |init_k> directly on
    complex128 statevectors and computes both E_k(theta) and dE_k/dtheta_m in a
    single forward+backward sweep, caching the last evaluated parameter vector
    so L-BFGS-B's paired fun(x) and jac(x) calls share a single pass.
    """
    def __init__(
        self,
        ansatze: list[QuantumCircuit],
        operator: BaseOperator,
        weights: np.ndarray,
        callback: Callable[[int, np.ndarray, float, dict[str, Any]], None] | None = None,
    ) -> None:
        self.weights = np.asarray(weights, dtype=float)
        self.callback = callback
        self.eval_count = 0

        evolved_list = [self._unwrap_evolved(qc) for qc in ansatze]
        if any(ev is None for ev in evolved_list):
            raise TypeError("Fast adjoint engine requires EvolvedOperatorAnsatz circuits.")

        ref_ev = cast(EvolvedOperatorAnsatz, evolved_list[0])
        self.num_qubits = ref_ev.num_qubits
        self.num_parameters = ref_ev.num_parameters

        # Extract initial statevectors |init_k> once
        self.init_svs: list[np.ndarray] = []
        for ev in cast(list[EvolvedOperatorAnsatz], evolved_list):
            if ev.initial_state is None:
                sv = np.zeros(1 << self.num_qubits, dtype=np.complex128)
                sv[0] = 1.0
            else:
                sv = np.asarray(Statevector.from_instruction(ev.initial_state).data, dtype=np.complex128)
            self.init_svs.append(sv)

        # Precompile sparse/matrix-free Pauli action for Hamiltonian H
        h_sparse_op = (
            operator.simplify()
            if isinstance(operator, SparsePauliOp)
            else SparsePauliOp.from_operator(cast(Operator, operator)).simplify()
        )
        self.h_terms = self._compile_pauli_terms(h_sparse_op)

        # Precompile generators G_m (assumed mutually commuting Pauli strings per generator,
        # which holds identically for JW-mapped fermionic excitation operators a^dag a - h.c.)
        self.generators: list[list[tuple[float, np.ndarray, np.ndarray, complex]]] = []
        for op in (ref_ev.operators or []):
            if op is None:
                continue
            sp_op = (
                op.simplify()
                if isinstance(op, SparsePauliOp)
                else SparsePauliOp.from_operator(op).simplify()
            )
            self.generators.append(self._compile_pauli_terms(sp_op))

        self._cache_x: np.ndarray | None = None
        self._cache_cost: float = 0.0
        self._cache_grad: np.ndarray = np.zeros(self.num_parameters, dtype=float)
        self._cache_energies: np.ndarray = np.zeros(len(self.init_svs), dtype=float)

    @staticmethod
    def _unwrap_evolved(qc: QuantumCircuit) -> EvolvedOperatorAnsatz | None:
        if isinstance(qc, EvolvedOperatorAnsatz):
            return qc
        # Handle 1-level transpiled wrapper where the single instruction is EvolvedOperatorAnsatz
        if len(qc.data) == 1 and isinstance(qc.data[0].operation, EvolvedOperatorAnsatz):
            return qc.data[0].operation
        return None

    @staticmethod
    def _compile_pauli_terms(
        sp_op: SparsePauliOp,
    ) -> list[tuple[float, np.ndarray, np.ndarray, complex]]:
        """Compile each Pauli term into (coeff, x_mask, z_mask, phase) for O(2^n) vector action."""
        terms: list[tuple[float, np.ndarray, np.ndarray, complex]] = []
        n_q = sp_op.num_qubits
        if n_q is None:
            raise ValueError("SparsePauliOp must have a defined number of qubits")
        idx = np.arange(1 << n_q, dtype=np.uint32)
        for i, coeff in enumerate(cast(Any,sp_op.coeffs)):
            pauli = sp_op.paulis[i]
            if abs(coeff) < 1e-16:
                continue
            x_mask = 0
            z_mask = 0
            y_count = 0
            for q in range(n_q):
                if pauli.x[q]:
                    x_mask |= 1 << q
                if pauli.z[q]:
                    z_mask |= 1 << q
                if pauli.x[q] and pauli.z[q]:
                    y_count += 1
            perm = idx ^ np.uint32(x_mask)
            # Parity of (idx & z_mask) gives (-1)^(popcount)
            z_bits = idx & np.uint32(z_mask)
            parity = np.zeros(1 << n_q, dtype=np.int8)
            tmp = z_bits.copy()
            while np.any(tmp):
                parity ^= (tmp & 1).astype(np.int8)
                tmp >>= 1
            sign = np.where(parity == 0, 1.0, -1.0)
            phase = ((-1j) ** y_count) * complex(coeff)
            terms.append((float(np.real(coeff)) if abs(np.imag(coeff)) < 1e-14 else 0.0, perm, sign, phase))
        return terms

    @staticmethod
    def _apply_pauli_sum(
        sv: np.ndarray, terms: list[tuple[float, np.ndarray, np.ndarray, complex]]
    ) -> np.ndarray:
        out = np.zeros_like(sv)
        for _, perm, sign, phase in terms:
            out += phase * sign * sv[perm]
        return out

    def _apply_generator_exp(
        self,
        sv: np.ndarray,
        gen_terms: list[tuple[float, np.ndarray, np.ndarray, complex]],
        theta: float,
    ) -> np.ndarray:
        """Apply exp(-i * theta * G) where G = sum_a c_a P_a (mutually commuting Pauli terms)."""
        if abs(theta) < 1e-16:
            return sv.copy()
        cur = sv
        for _, perm, sign, phase in gen_terms:
            # Each term in Hermitian G has real phase_eff = phase (since G is Hermitian)
            c_real = float(np.real(phase))
            c_imag = float(np.imag(phase))
            if abs(c_imag) < 1e-13:
                angle = theta * c_real
                cur = np.cos(angle) * cur - 1j * np.sin(angle) * (sign * cur[perm])
            else:
                # General complex scalar fallback via Taylor/scaling if non-Hermitian term appears
                g_sv = self._apply_pauli_sum(cur, gen_terms)
                return cur - 1j * theta * g_sv
        return cur

    def _evaluate_both(self, x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=float).reshape(self.num_parameters)
        if self._cache_x is not None and np.array_equal(x_arr, self._cache_x):
            return self._cache_cost, self._cache_grad, self._cache_energies

        n_states = len(self.init_svs)
        state_energies = np.zeros(n_states, dtype=float)
        total_grad = np.zeros(self.num_parameters, dtype=float)

        for k in range(n_states):
            # Forward pass storing intermediate states
            traj: list[np.ndarray] = [self.init_svs[k]]
            cur = self.init_svs[k]
            for m in range(self.num_parameters):
                cur = self._apply_generator_exp(cur, self.generators[m], float(x_arr[m]))
                traj.append(cur)

            h_psi = self._apply_pauli_sum(cur, self.h_terms)
            e_k = float(np.real(np.vdot(cur, h_psi)))
            state_energies[k] = e_k

            # Reverse-adjoint sweep: d/dtheta_m <psi|H|psi> = 2 * Im(<chi_m | G_m | psi_m>)
            chi = h_psi
            w_k = float(self.weights[k])
            for m in range(self.num_parameters - 1, -1, -1):
                psi_m = traj[m + 1]
                g_psi = self._apply_pauli_sum(psi_m, self.generators[m])
                grad_m = 2.0 * float(np.imag(np.vdot(chi, g_psi)))
                total_grad[m] += w_k * grad_m
                if m > 0:
                    chi = self._apply_generator_exp(chi, self.generators[m], -float(x_arr[m]))

        cost = float(np.dot(self.weights, state_energies))
        self._cache_x = x_arr.copy()
        self._cache_cost = cost
        self._cache_grad = total_grad
        self._cache_energies = state_energies
        return cost, total_grad, state_energies

    def fun(self, parameters: np.ndarray) -> np.ndarray | float:
        params_2d = np.reshape(parameters, (-1, self.num_parameters))
        costs = np.zeros(len(params_2d), dtype=float)
        for idx, p in enumerate(params_2d):
            cost, _, energies = self._evaluate_both(p)
            costs[idx] = cost
            if self.callback is not None:
                self.eval_count += 1
                self.callback(self.eval_count, p, cost, {"state_energies": energies.copy()})
        return float(costs[0]) if len(costs) == 1 else costs

    def jac(self, parameters: np.ndarray) -> np.ndarray:
        _, grad, _ = self._evaluate_both(parameters)
        return grad.copy()

class SS_VQE(VariationalAlgorithm, MinimumEigensolver):

    def __init__(
        self,
        estimator: BaseEstimatorV2,
        ansatze: list[QuantumCircuit],
        weights: np.ndarray,
        optimizer: Optimizer | Minimizer,
        *,
        gradient: BaseEstimatorGradient | None = None,
        initial_point: np.ndarray | None = None,
        callback: Callable[[int, np.ndarray, float, dict[str, Any]], None] | None = None,
        transpiler: Transpiler | None = None,
        transpiler_options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        self.estimator = estimator
        self._ansatze = ansatze
        self._original_ansatze = ansatze
        self.weights = np.asarray(weights, dtype=float)

        if not self._ansatze:
            raise ValueError("SS-VQE requires at least one ansatz.")
        if self.weights.ndim != 1:
            raise ValueError("Weights must be a one-dimensional array.")
        if len(self._ansatze) != len(self.weights):
            raise ValueError("Number of ansatze must match number of weights.")
        if not np.all(np.isfinite(self.weights)):
            raise ValueError("Weights must be finite.")

        num_parameters = self._ansatze[0].num_parameters
        for i, ansatz in enumerate(self._ansatze):
            if ansatz.num_parameters != num_parameters:
                raise ValueError(f"Ansatz {i} has {ansatz.num_parameters} parameters; expected {num_parameters}.")
                    
        self.optimizer = optimizer
        self.gradient = gradient
        self.initial_point = initial_point
        self.callback = callback

        self._transpiler = transpiler
        self._transpiler_options = transpiler_options if transpiler_options is not None else {}

        if self._transpiler is not None:
            self.ansatze = ansatze

    @property
    def initial_point(self) -> np.ndarray | None:
        return self._initial_point

    @initial_point.setter
    def initial_point(self, initial_point: np.ndarray | None) -> None:
        self._initial_point = initial_point

    @property
    def ansatze(self) -> list[QuantumCircuit]:
        return cast(list[QuantumCircuit], self._ansatze)

    @ansatze.setter
    def ansatze(self, value: list[QuantumCircuit]) -> None:
        if self._transpiler is not None:
            transpiled: list[QuantumCircuit] = []
            for ansatz in value:
                result = self._transpiler.run(ansatz, **self._transpiler_options)
                if isinstance(result, list):
                    transpiled.extend(result)
                else:
                    transpiled.append(result)
            if len(transpiled) != len(value):
                raise ValueError("Transpilation changed the number of ansatz circuits.")
            self._ansatze = transpiled
        else:
            self._ansatze = value

    def compute_minimum_eigenvalue(
        self,
        operator: BaseOperator,
        aux_operators: ListOrDict[BaseOperator] | None = None,
    ) -> SS_VQEResult:
        if not self.ansatze:
            raise ValueError("SS-VQE requires at least one ansatz.")
        if self.ansatze[0].layout is not None:
            operator = cast(Any, operator).apply_layout(self.ansatze[0].layout)

        self._check_operator_ansatze(operator)
        initial_point = validate_initial_point(self.initial_point, self.ansatze[0])
        bounds = validate_bounds(self.ansatze[0])
        start_time = time()

        # Use fast exact statevector adjoint engine whenever running noiseless StatevectorEstimator
        # on EvolvedOperatorAnsatz without a custom user gradient; otherwise fall back to batched V2 primitives.
        use_fast_engine = (isinstance(self.estimator, StatevectorEstimator)
                    and self.gradient is None
                    and self.ansatze[0].layout is None)
            
        if use_fast_engine:
            try:
                fast_engine = _FastStatevectorAdjointEngine(self.ansatze, operator, self.weights, callback=self.callback)
                evaluate_energy = fast_engine.fun
                evaluate_gradient: Any = fast_engine.jac
            except Exception:
                evaluate_energy = self.ss_get_evaluate_energy(self.ansatze, operator, self.weights)
                evaluate_gradient = self.ss_get_evaluate_gradient(self.ansatze, operator, self.weights)
        else:
            evaluate_energy = self.ss_get_evaluate_energy(self.ansatze, operator, self.weights)
            evaluate_gradient = (self.gradient
                            if self.gradient is not None
                            else self.ss_get_evaluate_gradient(self.ansatze, operator, self.weights))

        # Main optimizer call (objects for energy and gradient evaluations passed on this)
        if callable(self.optimizer):
            optimizer_result = cast(
                OptimizerResult,
                self.optimizer(fun=evaluate_energy,  # type: ignore[arg-type]
                            x0=initial_point,
                            jac=cast(Any, evaluate_gradient),
                            bounds=cast(Any, bounds)))

        else:
            was_updated = _set_default_batchsize(self.optimizer)
            optimizer_result = self.optimizer.minimize(
                fun=evaluate_energy,  # type: ignore[arg-type]
                x0=initial_point,
                jac=evaluate_gradient,  # type: ignore[arg-type]
                bounds=cast(Any, bounds))
            if was_updated:
                self.optimizer.set_max_evals_grouped(None)

        optimizer_time = time() - start_time
        logger.info("Optimization complete in %s seconds.\nFound optimal point %s",
                    optimizer_time,
                    optimizer_result.x)

        if aux_operators is not None:
            if optimizer_result.x is None:
                raise ValueError("Optimizer did not return an optimal parameter vector.")
            aux_operators_evaluated = []
            for ansatz in self.ansatze:
                current_aux_operators: ListOrDict[BaseOperator] = aux_operators
                if ansatz.layout is not None:
                    zero_op = SparsePauliOp.from_list(
                        [("I" * len(ansatz.layout.final_index_layout()), 0)]
                    )
                    if isinstance(aux_operators, list):
                        converted: ListOrDict[BaseOperator] = [
                            cast(BaseOperator, zero_op) for _ in aux_operators
                        ]
                        for i, op in enumerate(aux_operators):
                            if op is not None:
                                converted[i] = cast(
                                    BaseOperator,
                                    zero_op.apply_layout(ansatz.layout)
                                    if op == 0
                                    else cast(Any, op).apply_layout(ansatz.layout),
                                )
                    else:
                        converted = {}
                        for key, op in aux_operators.items():
                            if op is not None:
                                converted[key] = cast(
                                    BaseOperator,
                                    zero_op.apply_layout(ansatz.layout)
                                    if op == 0
                                    else cast(Any, op).apply_layout(ansatz.layout),
                                )
                    current_aux_operators = converted

                evaluated = estimate_observables(
                    self.estimator,
                    ansatz,
                    current_aux_operators,
                    cast(Sequence[float], optimizer_result.x),
                )
                aux_operators_evaluated.append(evaluated)
        else:
            aux_operators_evaluated = None

        return self._build_ss_vqe_result(
            self.ansatze,
            optimizer_result,
            aux_operators_evaluated,  # type: ignore[arg-type]
            optimizer_time,
        )

    @classmethod
    def supports_aux_operators(cls) -> bool:
        return True

    def ss_get_evaluate_energy(
        self, ansatze: list[QuantumCircuit], operator: BaseOperator, weights: np.ndarray
    ) -> Callable[[np.ndarray], np.ndarray | float]:
        num_parameters = ansatze[0].num_parameters
        n_states = len(ansatze)
        weights_col = np.asarray(weights, dtype=float)[:, None]
        eval_count = 0

        def evaluate_energy(parameters: np.ndarray) -> np.ndarray | float:
            nonlocal eval_count
            params_2d = np.reshape(parameters, (-1, num_parameters))
            n_parameter_sets = len(params_2d)

            # Single batched primitive call across all parameter sets and reference states
            pubs = [(ansatz, operator, params.tolist())
                for params in params_2d
                for ansatz in ansatze]
            try:
                pub_results = self.estimator.run(pubs).result()
            except Exception as exc:
                raise AlgorithmError("The primitive job to evaluate the SS-VQE energy failed!") from exc
            
            raw_evs = np.asarray([float(np.asarray(cast(Any, pub_results[idx].data).evs).reshape(-1)[0])
                                                for idx in range(len(pubs))],dtype=float)
                
            # Shape: (n_states, n_parameter_sets)
            energies = raw_evs.reshape(n_parameter_sets, n_states).T
            cost_values = np.sum(weights_col * energies, axis=0)

            if self.callback is not None:
                base_meta = dict(pub_results[0].metadata)
                for idx_p, (params, value) in enumerate(zip(params_2d, cost_values)):
                    eval_count += 1
                    meta = dict(base_meta)
                    meta["state_energies"] = energies[:, idx_p].copy()
                    self.callback(eval_count, params, float(value), meta)

            return float(cost_values[0]) if n_parameter_sets == 1 else cost_values

        return evaluate_energy

    def ss_get_evaluate_gradient(
        self,
        ansatze: list[QuantumCircuit],
        operator: BaseOperator,
        weights: np.ndarray,
    ) -> Callable[[np.ndarray], np.ndarray]:
        if self.gradient is not None:
            gradient = self.gradient
        elif isinstance(self.estimator, StatevectorEstimator):
            gradient = ReverseEstimatorGradient()
        else:
            gradient = ParamShiftEstimatorGradient(self.estimator)

        n_states = len(ansatze)
        ops_batch = [operator] * n_states
        weights_col = np.asarray(weights, dtype=float)[:, None]

        def evaluate_gradient(parameters: np.ndarray) -> np.ndarray:
            p_list = np.asarray(parameters, dtype=float).reshape(-1).tolist()
            try:
                job = gradient.run(ansatze, ops_batch, [p_list] * n_states)
                gradients = np.asarray(job.result().gradients, dtype=float)
            except Exception as exc:
                raise AlgorithmError(
                    "The primitive job to evaluate the SS-VQE gradient failed!"
                ) from exc

            return np.sum(weights_col * gradients, axis=0)

        return evaluate_gradient

    def _check_operator_ansatze(self, operator: BaseOperator) -> None:
        """Check that the number of qubits of operator and ansatz match and that the ansatz is parameterized."""
        if operator.num_qubits != self.ansatze[0].num_qubits:
            try:
                logger.info(
                    "Trying to resize ansatz to match operator on %s qubits.", operator.num_qubits
                )
                cast(Any, self.ansatze[0]).num_qubits = operator.num_qubits
                warnings.warn(
                    "Previously, it was possible to pass to VQE a BlueprintCircuit as an "
                    "ansatz without its number of qubits being set, the algorithm taking care "
                    "of setting it. Since BlueprintCircuits are now deprecated, and those "
                    "being the only ones that can have their number of qubits set after their "
                    "initialization, this behavior is now also deprecated, and won't be "
                    "supported once the oldest supported Qiskit version is 3.0. As such, users "
                    "that made use of this feature would now need to ensure that the ansatz "
                    "they pass to these algorithms have their number of qubits set and matching "
                    "with that of the operator they wish to run the algorithm on.",
                    category=DeprecationWarning,
                )
            except AttributeError as error:
                raise AlgorithmError(
                    "The number of qubits of the ansatz does not match the "
                    "operator, and the ansatz does not allow setting the "
                    "number of qubits using `num_qubits`."
                ) from error

        if self.ansatze[0].num_parameters == 0:
            raise AlgorithmError("The ansatz must be parameterized, but has no free parameters.")

    def _build_ss_vqe_result(
        self,
        ansatze: list[QuantumCircuit],
        optimizer_result: OptimizerResult,
        aux_operators_evaluated: list[ListOrDict[tuple[complex, dict[str, Any]]] | None] | None,
        optimizer_time: float,
    ) -> SS_VQEResult:
        if optimizer_result.fun is None:
            raise ValueError("Optimizer did not return an optimal objective value.")
        if optimizer_result.x is None:
            raise ValueError("Optimizer did not return optimal parameters.")
        if optimizer_result.nfev is None:
            raise ValueError("Optimizer did not return the number of function evaluations.")
        if not ansatze:
            raise ValueError("SS-VQE requires at least one ansatz circuit.")

        optimal_point = np.asarray(optimizer_result.x, dtype=float).reshape(-1)
        if len(ansatze[0].parameters) != len(optimal_point):
            raise ValueError(
                "The number of optimized parameters does not match the parameters in the ansatz."
            )

        result = SS_VQEResult()
        result.optimal_circuits = [
            ansatz.assign_parameters(dict(zip(ansatz.parameters, optimal_point)))
            for ansatz in ansatze
        ]
        result.eigenvalue = float(optimizer_result.fun)
        result.cost_function_evals = int(optimizer_result.nfev)
        result.optimal_point = optimal_point
        result.optimal_parameters = dict(zip(ansatze[0].parameters, optimal_point))
        result.optimal_value = float(optimizer_result.fun)
        result.optimizer_time = optimizer_time
        result.aux_operators_evaluated_by_state = aux_operators_evaluated
        result.optimizer_result = optimizer_result
        return result