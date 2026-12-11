"""Planted-sparse quantum data on IBM Heron (fair fixed-budget).
n=50, q=4 ZZ feature map (reps=2, full entanglement), planted-sparse m=6.
3 seeds x 3 arms (uniform, aqka_alpha, aqka_marg) at B=50*n_pairs = 63750 shots.

Every arm consumes the full 63750-shot budget (fixed-budget allocator).
"""
import os
import sys
import time
import json
import numpy as np

from online_aqka_live_sweep import (
    submit_pubs, build_meas_circ, psd_project, N_QUBITS, ZERO_KEY,
)
from online_aqka_gp_hardware import (
    gp_alpha_weights, gp_marg_weights, gp_evaluate, SIGMA_N,
)
from online_aqka_gp_hardware_fixed import run_arm_fixed
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector


# Build ZZ feature-map based measurement circuit and oracle K (statevector).
FM_Q = 4
FM_REPS = 2
FEATURE_MAP = ZZFeatureMap(feature_dimension=FM_Q, reps=FM_REPS, entanglement="full")


def build_zz_meas_circ(x_i, x_j):
    """U(x_j)^dagger U(x_i) |0> measurement circuit."""
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    qr = QuantumRegister(FM_Q, "q")
    cr = ClassicalRegister(FM_Q, "c")
    qc = QuantumCircuit(qr, cr)
    fm_i = FEATURE_MAP.assign_parameters(list(x_i))
    fm_j = FEATURE_MAP.assign_parameters(list(x_j))
    qc.compose(fm_i, inplace=True)
    qc.compose(fm_j.inverse(), inplace=True)
    qc.measure(qr, cr)
    return qc


def oracle_zz_kernel(X):
    """Compute K(x_i, x_j) via statevector simulation."""
    n = X.shape[0]
    svs = [np.asarray(Statevector(FEATURE_MAP.assign_parameters(list(x))).data) for x in X]
    K = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = float(np.abs(np.vdot(svs[i], svs[j])) ** 2)
    return np.clip(K, 0.0, 1.0)


def main():
    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        sys.exit("set QISKIT_IBM_TOKEN")
    backend_name = os.environ.get("AQKA_BACKEND", "ibm_kawasaki")
    instance = os.environ.get("AQKA_INSTANCE", "<INSTANCE>")
    print(f"connecting to {backend_name} / {instance}...", flush=True)
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                instance=instance)
    backend = svc.backend(backend_name)
    print(f"  status={backend.status().status_msg}, queue={backend.status().pending_jobs}",
          flush=True)

    n_train = n_test = 50
    n_anchors = 6
    n_pairs = n_train * (n_train + 1) // 2  # 1275
    budget_mult = 50                          # B = 63750
    seeds = [604, 605, 606, 607]  # 603 already saved in previous run
    warm_frac = 0.1
    floor_frac = 0.5

    print(f"HW planted-sparse: N={n_train}, m={n_anchors}, n_pairs={n_pairs}, "
          f"B={budget_mult*n_pairs}, seeds={seeds}", flush=True)

    arms = [("uniform", None),
            ("aqka_alpha", gp_alpha_weights),
            ("aqka_marg",  gp_marg_weights)]

    all_out = []
    t_start = time.time()
    for ci, seed in enumerate(seeds):
        print(f"\n=== seed {seed} ({ci+1}/{len(seeds)}, {time.time()-t_start:.0f}s) ===",
              flush=True)
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, np.pi, size=(n_train + n_test, FM_Q))
        Xtr, Xte = X[:n_train], X[n_train:]
        print(f"  oracle K (statevector)...", flush=True)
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

        B_total = budget_mult * n_pairs
        print(f"\n--- FIXED-BUDGET B={B_total} ---", flush=True)
        with Session(backend=backend) as session:
            sampler = SamplerV2(mode=session)
            for arm_name, sens_fn in arms:
                K, used = run_arm_fixed(arm_name, sampler, train_circs_t, pairs,
                                          n_train, ytr, B_total, warm_frac,
                                          floor_frac, sens_fn)
                rmse, nll = gp_evaluate(K, K_train_oracle, K_test_oracle, ytr, yte)
                print(f"  {arm_name:12s}: shots={used} "
                      f"RMSE={rmse:.3f} NLL={nll:.3f}", flush=True)
                all_out.append(dict(seed=seed, n=n_train, B=B_total,
                                     arm=arm_name, backend=backend_name,
                                     used=used, rmse=rmse, nll=nll))
                # save partial AFTER EACH ARM (robust to 525 API errors on Session close)
                with open("gp_hw_planted_n50_extra_partial.json", "w") as f:
                    json.dump(all_out, f, indent=2)

    print(f"\ntotal time: {time.time() - t_start:.1f}s")
    with open("gp_hw_planted_n50_extra_final.json", "w") as f:
        json.dump(all_out, f, indent=2)
    print("saved gp_hw_planted_n50_extra_final.json")


if __name__ == "__main__":
    main()
