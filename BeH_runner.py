from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from revamped import ss_compass_vqe


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    chk_file = base_dir / "beh_eq_nano.chk.npz"
    log_file = base_dir / "beh_eq_nano.log"
    screening_file = base_dir / "beh_eq_screening.json"

    if chk_file.exists():
        solver = ss_compass_vqe.resume(chk_file, log_file=log_file)
    else:
        solver = ss_compass_vqe(coordinates="Be 0.0 0.0 0.0; H 0.0 0.0 1.3424", spin=1, charge=0, basis_set="sto-3g", weights=[8 / 17, 8 / 17, 1 / 17], screening_weights=[1 / 52, 1 / 52, 50 / 52], no_init_states=3, threshold=[5e-6, 1e-6], nfc=False, occ_threshold=1.99, virt_threshold=0.1, log_file=log_file)

    results = solver.run(compute_exact=True)

    if solver.cluster_screening_data or solver.s_screening_data or not screening_file.exists():
        screening_report = {"job_id": solver.job_id, "cluster_screening": solver.cluster_screening_data, "s_screening": solver.s_screening_data}
        with open(screening_file, "w", encoding="utf-8") as fh:
            json.dump(screening_report, fh, indent=2)

    print("\nFinal Energies (Ha):", np.array2string(results["state_energies"], precision=10))
    if solver.exact_energies is not None:
        print("Exact Energies (Ha):", np.array2string(solver.exact_energies, precision=10))


if __name__ == "__main__":
    main()
