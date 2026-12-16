from __future__ import annotations

import sys
from collections import defaultdict
from datetime import datetime
from math import comb
from pathlib import Path
from typing import Any
import numpy as np
from qiskit_nature.second_q.mappers import JordanWignerMapper

from operators import build_operator_pools


def reconstruct_log(chk_path: str | Path, out_log: str | Path | None = None) -> Path:
    chk_p = Path(chk_path)
    chk = np.load(chk_p, allow_pickle=True)
    log_p = Path(out_log) if out_log is not None else chk_p.with_name(chk_p.name.removesuffix(".chk.npz") + "_reconstructed.log")

    job_id = str(chk["job_id"].item())
    coordinates = str(chk["coordinates"].item())
    spin = int(chk["spin"].item())
    charge = int(chk["charge"].item())
    basis_set = str(chk["basis_set"].item())
    weights = np.asarray(chk["weights"], dtype=float)
    screening_weights = np.asarray(chk["screening_weights"], dtype=float)
    no_init_states = int(chk["no_init_states"].item())
    threshold = np.asarray(chk["threshold"], dtype=float)
    nfc = bool(chk["nfc"].item())
    occ_threshold = float(chk["occ_threshold"].item()) if "occ_threshold" in chk else 1.90
    virt_threshold = float(chk["virt_threshold"].item()) if "virt_threshold" in chk else 0.10
    completed_stage = str(chk["completed_stage"].item()) or "NONE"
    current_stage = str(chk["current_stage"].item()) or "UNKNOWN"

    scf_tag = "RHF" if spin == 0 else "ROHF"
    lines: list[str] = []

    def add(line: str = "") -> None:
        lines.append(line)

    add("*" * 74)
    add(" SS-COMPASS-VQE  |  Subspace-Search Commutativity-Screened VQE")
    add(f" Job ID: {job_id}  |  Reconstructed: {datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    add("*" * 74)
    add("-" * 74)
    add(f" # {scf_tag}/{basis_set}  NFC={nfc}  NIS={no_init_states}  Thresh=({threshold[0]:.2e}, {threshold[1]:.2e})")
    add(f"   Coordinates  = {coordinates}")
    add(f"   NOON_Cutoffs = ({occ_threshold:.2f}, {virt_threshold:.2f})")
    add(f"   Weights      = {np.array2string(weights, precision=6)}")
    add(f"   Scr_Weights  = {np.array2string(screening_weights, precision=6)}")
    add("-" * 74)
    add(f" Charge = {charge:2d}   Multiplicity = {spin + 1} (2S = {spin})")
    add(f" Checkpoint file: {chk_p}  (Completed: {completed_stage} | Current: {current_stage})")
    add("-" * 74)

    # Stage 1: HF_SOLVER
    if "hf_energy" in chk:
        m = int(chk["num_spatial_orbitals"].item())
        ncore = int(chk["ncore"].item())
        n_elec = int(chk["n_electrons"].item())
        na, nb = [int(x) for x in chk["num_particles"].tolist()]
        add(f"\n{'='*74}\n [Stage 1/9] Entering HF_SOLVER\n{'='*74}")
        add(f" SCF Done:  E({scf_tag}) = {float(chk['hf_energy'].item()):18.12f} Ha  |  Active MOs = {m} (Core = {ncore})")
        add(f" Active Electrons: N_alpha = {na}, N_beta = {nb} (Total N = {n_elec})")
        add(f" Nuclear Repulsion = {float(chk['nuclear_repulsion'].item()):16.12f} Ha  |  Shift = {float(chk['shift'].item()):16.12f} Ha")

    # Stage 2: initialize_states
    if "sci_energies" in chk:
        sci_dets = chk["sci_determinants"].tolist()
        sci_e = np.asarray(chk["sci_energies"], dtype=float)
        sci_s2 = np.asarray(chk["sci_s2"], dtype=float)
        add(f"\n{'='*74}\n [Stage 2/9] Entering initialize_states\n{'='*74}")
        add(f" CSF-closed fixed-N CIS determinant space dimension: {len(sci_dets)}")
        add(f"   {'Root':>4}   {'E_SCI (Ha)':>18}   {'Delta_E (Ha)':>14}   {'<S^2>':>8}   {'Mult':>4}")
        add(f"   {'-'*4}   {'-'*18}   {'-'*14}   {'-'*8}   {'-'*4}")
        e0 = float(sci_e[0])
        for i, (en, s2) in enumerate(zip(sci_e, sci_s2)):
            mult = int(round(np.sqrt(max(0.0, 1.0 + 4.0 * float(s2)))))
            add(f"   {i:>4}   {float(en):18.12f}   {float(en) - e0:14.8f}   {float(s2):8.4f}   {mult:>4}")

    # Stage 3: compute_1rdm
    if "noons" in chk:
        m = int(chk["num_spatial_orbitals"].item())
        n_spin = int(chk["num_spin_orbitals"].item())
        noons = np.asarray(chk["noons"], dtype=float)
        oi_sp = {p for p in chk["inactive_occ"].tolist() if p < m}
        oa_sp = {p for p in chk["active_occ"].tolist() if p < m}
        va_sp = {p for p in chk["active_virt"].tolist() if p < m}
        sci_e = np.asarray(chk["sci_energies"], dtype=float)
        init_e = np.asarray(chk["initial_energies"], dtype=float)
        all_e = np.asarray(chk["sci_all_energies"], dtype=float) if "sci_all_energies" in chk else sci_e
        target_idx = no_init_states - 1
        deg_indices = [int(i) for i in np.flatnonzero(np.abs(all_e - all_e[target_idx]) <= 1e-8)]
        add(f"\n{'='*74}\n [Stage 3/9] Entering compute_1rdm\n{'='*74}")
        add(f" 1-RDM state-averaged over degenerate root(s) {deg_indices} (g={len(deg_indices)}, E={sci_e[target_idx]:.10f} Ha)")
        add(f"   {'NO':>3}   {'NOON':>10}   {'Class':<16}   {'Spin-Orbitals (a, b)'}")
        add(f"   {'-'*3}   {'-'*10}   {'-'*16}   {'-'*20}")
        for p, occ_num in enumerate(noons):
            cls_tag = "O_I (Inact-Occ)" if p in oi_sp else "O_A (Act-Occ)" if p in oa_sp else "V_A (Act-Virt)" if p in va_sp else "V_I (Inact-Virt)"
            add(f"   {p:>3}   {float(occ_num):10.6f}   {cls_tag:<16}   ({p}, {p + m})")
        add(f" Unitary NO-basis invariance check: max |E_NO - E_SCI| = {float(np.max(np.abs(init_e - sci_e))):.2e} Ha")
        add(f" Compiled {no_init_states} sparse Givens circuits on {n_spin} NO qubits.")

    # Stage 4: compute_exact_spectrum
    if "exact_energies" in chk:
        n_elec = int(chk["n_electrons"].item())
        n_spin = int(chk["num_spin_orbitals"].item())
        ex_e = np.asarray(chk["exact_energies"], dtype=float)
        ex_s2 = np.asarray(chk["exact_s2"], dtype=float)
        add(f"\n{'='*74}\n [Stage 4/9] Entering compute_exact_spectrum\n{'='*74}")
        add(f" Fixed-N Hilbert space dimension (N={n_elec}, 2M={n_spin}): {comb(n_spin, n_elec)}")
        for i, (ex, s2) in enumerate(zip(ex_e, ex_s2)):
            mult = int(round(np.sqrt(max(0.0, 1.0 + 4.0 * float(s2)))))
            add(f"   Exact Root {i:>2}: {float(ex):18.12f} Ha  |  <S^2> = {float(s2):8.4f}  |  Mult = {mult}")

    # Stage 5: pool_creator
    pools: dict[str, list[Any]] | None = None
    if "inactive_occ" in chk and "num_particles" in chk:
        from qiskit_nature.second_q.mappers import JordanWignerMapper
        m = int(chk["num_spatial_orbitals"].item())
        num_particles = (int(chk["num_particles"][0]), int(chk["num_particles"][1]))
        pools = build_operator_pools(m, num_particles, JordanWignerMapper(), chk["inactive_occ"].tolist(), chk["active_occ"].tolist(), chk["active_virt"].tolist(), chk["inactive_virt"].tolist())
        n_singles = sum(1 for ex in pools["cluster_excitations"] if len(ex[0]) == 1)
        n_doubles = len(pools["cluster_excitations"]) - n_singles
        n_sh_ss = sum(1 for ex in pools["sh_excitations"] if (ex[0][0] < m) == (ex[0][1] < m))
        n_sp_ss = sum(1 for ex in pools["sp_excitations"] if (ex[0][0] < m) == (ex[0][1] < m))
        add(f"\n{'='*74}\n [Stage 5/9] Entering pool_creator\n{'='*74}")
        add(f" NO-Basis Operator Pools (OP + SS Scatterers, Active CSO = {chk['active_orbitals'].tolist()}):")
        add(f"   Clusters = {len(pools['cluster_paulis'])} (Singles = {n_singles}, Doubles = {n_doubles})  |  Sh = {len(pools['sh_paulis'])} (OP = {len(pools['sh_paulis']) - n_sh_ss}, SS = {n_sh_ss})  |  Sp = {len(pools['sp_paulis'])} (OP = {len(pools['sp_paulis']) - n_sp_ss}, SS = {n_sp_ss})")

    # Stage 6: screener
    if "cluster_screen" in chk:
        c_scr = list(chk["cluster_screen"].tolist())
        s_rank = defaultdict(list, chk["s_by_rank"].item()) if "s_by_rank" in chk else defaultdict(list)
        n_acc_s = sum(1 for item in c_scr if item[2] == "Single")
        acc_s = [item for items in s_rank.values() for item in items]
        counts = {lbl: sum(1 for item in acc_s if item[2] == lbl) for lbl in ("OP-S-hole", "SS-S-hole", "OP-S-particle", "SS-S-particle")}
        total_c = str(len(pools["cluster_paulis"])) if pools is not None else "?"
        add(f"\n{'='*74}\n [Stage 6/9] Entering screener\n{'='*74}")
        add(f" _screen_clusters accepted {len(c_scr)}/{total_c} (Singles = {n_acc_s}, Doubles = {len(c_scr) - n_acc_s}).")
        add(f" _screen_s accepted {len(acc_s)} (OP-Sh={counts['OP-S-hole']}, SS-Sh={counts['SS-S-hole']}, OP-Sp={counts['OP-S-particle']}, SS-Sp={counts['SS-S-particle']}).")

    # Stage 7: ansatz_assembler
    if "final_op_info" in chk and "initial_point" in chk:
        op_info = list(chk["final_op_info"].tolist())
        init_pt = np.asarray(chk["initial_point"], dtype=float)
        add(f"\n{'='*74}\n [Stage 7/9] Entering ansatz_assembler\n{'='*74}")
        add(f" Assembled Ansatz: {len(op_info)} operator(s), {len(init_pt)} parameter(s).")
        add(f"   {'#':>4}   {'Type':<14}   {'Excitation':<30}   {'Theta_Init':>10}")
        add(f"   {'-'*4}   {'-'*14}   {'-'*30}   {'-'*10}")
        for i, info in enumerate(op_info, 1):
            add(f"   {i:>4}   {info['type']:<14}   {str(info['excitation']):<30}   {float(info['theta']):10.6f}")

    # Stage 8: final_vqe_runner (current checkpointed VQE state)
    if "vqe_eval_count" in chk and int(chk["vqe_eval_count"].item()) > 0:
        eval_cnt = int(chk["vqe_eval_count"].item())
        best_cost = float(chk["best_cost"].item())
        n_params = len(chk["initial_point"]) if "initial_point" in chk else 0
        add(f"\n{'='*74}\n [Stage 8/9] Entering final_vqe_runner  (ACTIVE / IN-PROGRESS)\n{'='*74}")
        add(f" Starting Global SS-VQE: {n_params} parameters | {no_init_states} states | Checkpointed evals = {eval_cnt}")

        if "latest_state_energies" in chk:
            lat_e = np.asarray(chk["latest_state_energies"], dtype=float)
            lat_cost = float(np.dot(weights, lat_e))
            lat_str = "[" + ", ".join(f"{v:.8f}" for v in lat_e) + "]"
            add(f"   Eval {eval_cnt:>5d} | Weighted E = {lat_cost:16.10f} Ha | States = {lat_str} | Best = {best_cost:16.10f} Ha")

        if "best_state_energies" in chk:
            best_e = np.asarray(chk["best_state_energies"], dtype=float)
            init_e = np.asarray(chk["initial_energies"], dtype=float)
            has_ex = "exact_energies" in chk
            ex_e = np.asarray(chk["exact_energies"], dtype=float) if has_ex else None
            add(f"\n Current Best Checkpoint Snapshot (Eval {eval_cnt}, Best Cost = {best_cost:16.10f} Ha):")
            add(f" {'Root':>4}   {'E_Init (Ha)':>18}   {'E_Best (Ha)':>18}" + (f"   {'E_Exact (Ha)':>18}   {'Error (mHa)':>12}" if has_ex else ""))
            add(f" {'-'*4}   {'-'*18}   {'-'*18}" + (f"   {'-'*18}   {'-'*12}" if has_ex else ""))
            for i, e_b in enumerate(best_e):
                row = f" {i:>4}   {float(init_e[i]):18.12f}   {float(e_b):18.12f}"
                if ex_e is not None:
                    row += f"   {float(ex_e[i]):18.12f}   {(float(e_b) - float(ex_e[i])) * 1e3:12.6f}"
                add(row)

    text = "\n".join(lines) + "\n"
    log_p.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved reconstructed log to: {log_p}")
    return log_p


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python reconstruct_log.py <path/to/file.chk.npz>")
    reconstruct_log(sys.argv[1])