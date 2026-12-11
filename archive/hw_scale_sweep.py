"""Scale sweep on IBM Heron (fair fixed-budget).
q=4 ZZ feature map (reps=2, full), planted-sparse, n in {40, 80}, 2 seeds each.
Skip n=120 because time on hardware exceeds a full day.
"""
import os
import sys
import time
import json
import numpy as np

from hw_planted_sparse_n50 import (
    FEATURE_MAP, FM_Q, oracle_zz_kernel, build_zz_meas_circ, run_arm_fixed,
)
from online_aqka_gp_hardware import (
    gp_alpha_weights, gp_marg_weights, gp_evaluate, SIGMA_N,
)
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.quantum_info import Statevector


def main():
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        sys.exit("set QISKIT_IBM_TOKEN")
    backend_name = os.environ.get("AQKA_BACKEND", "ibm_kawasaki")
    instance = os.environ.get("AQKA_INSTANCE", "<INSTANCE>")
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                instance=instance)
    backend = svc.backend(backend_name)
    print(f"connecting: {backend_name} queue={backend.status().pending_jobs}",
          flush=True)

    n_test = 40
    n_anchors_by_n = {80: 8}
    ns = [80]
    seeds = [700, 701]
    budget_mult = 50
    warm_frac = 0.1
    floor_frac = 0.5

    arms = [("uniform", None),
            ("aqka_alpha", gp_alpha_weights),
            ("aqka_marg",  gp_marg_weights)]

    all_out = []
    t_start = time.time()
    for n_train in ns:
        n_pairs = n_train * (n_train + 1) // 2
        B_total = budget_mult * n_pairs
        n_anchors = n_anchors_by_n[n_train]
        for ci, seed in enumerate(seeds):
            print(f"\n=== n={n_train} seed {seed} B={B_total} "
                  f"({time.time()-t_start:.0f}s) ===", flush=True)
            rng = np.random.default_rng(seed)
            X = rng.uniform(0, np.pi, size=(n_train + n_test, FM_Q))
            Xtr, Xte = X[:n_train], X[n_train:]
            K_train_oracle = oracle_zz_kernel(Xtr)
            K_test_oracle = np.array([[
                float(np.abs(np.vdot(
                    np.asarray(Statevector(FEATURE_MAP.assign_parameters(list(Xte[i]))).data),
                    np.asarray(Statevector(FEATURE_MAP.assign_parameters(list(Xtr[j]))).data),
                )) ** 2) for j in range(n_train)] for i in range(n_test)])
            anchor_idx = rng.choice(n_train, size=n_anchors, replace=False)
            c_planted = np.zeros(n_train)
            c_planted[anchor_idx] = rng.standard_normal(n_anchors)
            ytr = K_train_oracle @ c_planted + SIGMA_N * rng.standard_normal(n_train)
            yte = K_test_oracle @ c_planted + SIGMA_N * rng.standard_normal(n_test)

            pairs = [(i, j) for i in range(n_train) for j in range(i, n_train)]
            train_circs = [build_zz_meas_circ(Xtr[i], Xtr[j]) for (i, j) in pairs]
            pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
            train_circs_t = pm.run(train_circs)

            with Session(backend=backend) as session:
                sampler = SamplerV2(mode=session)
                for arm_name, sens_fn in arms:
                    K, used = run_arm_fixed(arm_name, sampler, train_circs_t, pairs,
                                              n_train, ytr, B_total, warm_frac,
                                              floor_frac, sens_fn)
                    rmse, nll = gp_evaluate(K, K_train_oracle, K_test_oracle, ytr, yte)
                    print(f"  {arm_name:12s}: shots={used} "
                          f"RMSE={rmse:.3f} NLL={nll:.3f}", flush=True)
                    all_out.append(dict(n=n_train, seed=seed, B=B_total,
                                         arm=arm_name, backend=backend_name,
                                         used=used, rmse=rmse, nll=nll))
                    # save partial AFTER EACH ARM (robust to 525 API errors)
                    with open("gp_hw_scale_partial.json", "w") as f:
                        json.dump(all_out, f, indent=2)

    print(f"\ntotal time: {time.time() - t_start:.1f}s")
    with open("gp_hw_scale_final.json", "w") as f:
        json.dump(all_out, f, indent=2)
    print("saved gp_hw_scale_final.json")


if __name__ == "__main__":
    main()
