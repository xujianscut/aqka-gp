"""AQKA-GP hardware validation on IBM Heron.

Run on raiden: connects to ibm_berlin, builds quantum-kernel Gram matrix
via shot-budgeted inversion-test circuits, fits GP regression, reports
test RMSE under three shot allocators (uniform, AQKA-GP |alpha|, AQKA-GP marg-lik).

n=20 training + 20 test, planted-sparse y, single seed (extendable to multi-seed).
Two budgets: B = 32*n_pairs and B = 128*n_pairs.
"""
import os
import sys
import time
import json
import numpy as np

from online_aqka_live_sweep import (
    oracle_K, submit_pubs, build_meas_circ, psd_project, N_QUBITS, ZERO_KEY,
)
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager


SIGMA_N = 0.3


def gp_alpha_weights(K_hat, y, sigma_n=SIGMA_N):
    """Sensitivity = |alpha_i alpha_j| * sqrt(K(1-K)); alpha = (K + s_n^2 I)^{-1} y."""
    n = K_hat.shape[0]
    K_psd = psd_project(K_hat)
    alpha = np.linalg.solve(K_psd + sigma_n ** 2 * np.eye(n), y)
    g = np.abs(np.outer(alpha, alpha))
    var = np.clip(K_psd * (1 - K_psd), 1e-6, None)
    return g * np.sqrt(var)


def gp_marg_weights(K_hat, y, sigma_n=SIGMA_N):
    """Sensitivity = |0.5 Ainv - 0.5 alpha alpha^T| * sqrt(K(1-K))."""
    n = K_hat.shape[0]
    A = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
    Ainv = np.linalg.inv(A)
    alpha = Ainv @ y
    g = np.abs(0.5 * Ainv - 0.5 * np.outer(alpha, alpha))
    var = np.clip(K_hat * (1 - K_hat), 1e-6, None)
    return g * np.sqrt(var)


def round_alloc_gp(w, B, current, pairs, floor_frac):
    """Allocate B shots: floor_frac uniform, rest weighted by w."""
    n = len(pairs)
    arr = np.array([w[i, j] for (i, j) in pairs])
    if arr.sum() < 1e-12:
        arr = np.ones_like(arr)
    target = ((1 - floor_frac) * B / arr.sum()) * arr
    floor_shots = max(1, int(floor_frac * B / n))
    target = target + floor_shots
    delta = np.maximum(0.0, target - current)
    if delta.sum() > B:
        delta = delta * (B / delta.sum())
    di = np.floor(delta).astype(int)
    leftover = B - int(di.sum())
    if leftover > 0:
        idx = np.argsort(-arr)[:leftover]
        di[idx] += 1
    return di


def gp_evaluate(K_est, K_train_oracle, K_test_oracle, ytr, yte, sigma_n=SIGMA_N):
    """GP regression test RMSE + NLL, with adaptive jitter."""
    n = K_est.shape[0]
    K_psd = psd_project(K_est)
    A = K_psd + sigma_n ** 2 * np.eye(n)
    alpha = np.linalg.solve(A, ytr)
    mu = K_test_oracle @ alpha
    var_diag = 1.0 - np.sum((np.linalg.solve(A, K_test_oracle.T)) * K_test_oracle.T, axis=0)
    var_diag = np.clip(var_diag + sigma_n ** 2, 1e-4, None)
    rmse = float(np.sqrt(np.mean((mu - yte) ** 2)))
    nll = float(np.mean(0.5 * np.log(2 * np.pi * var_diag) + (yte - mu) ** 2 / (2 * var_diag)))
    return rmse, nll


def run_arm_gp(label, sampler, circs_t, pairs, n_train, ytr, B_total,
                T, warm_frac, floor_frac, sens_fn):
    counts = np.zeros(len(pairs))
    shots = np.zeros(len(pairs), dtype=int)

    def cur_K():
        K = np.full((n_train, n_train), 0.5)
        for k, (i, j) in enumerate(pairs):
            if shots[k] > 0:
                p = counts[k] / shots[k]
                K[i, j] = p; K[j, i] = p
        np.fill_diagonal(K, 1.0)
        return K

    if label == "uniform":
        per = B_total // len(pairs)
        extra = B_total - per * len(pairs)
        adds = np.full(len(pairs), per, dtype=int)
        if extra > 0:
            adds[:extra] += 1
        c = submit_pubs(sampler, circs_t, adds, label=f"{label}/full")
        counts += c; shots += adds
        return cur_K(), int(shots.sum())

    # AQKA-GP: warmup + iterative
    B_warm = max(1, int(warm_frac * B_total))
    s_warm = max(1, B_warm // len(pairs))
    warm = np.full(len(pairs), s_warm, dtype=int)
    c0 = submit_pubs(sampler, circs_t, warm, label=f"{label}/warm")
    counts += c0; shots += warm

    B_rem = B_total - int(shots.sum())
    for t in range(T):
        Br = B_rem // (T - t)
        if Br <= 0:
            break
        K_hat = cur_K()
        w = sens_fn(K_hat, ytr)
        delta = round_alloc_gp(w, Br, shots.astype(float), pairs, floor_frac)
        c_t = submit_pubs(sampler, circs_t, delta, label=f"{label}/r{t+1}")
        counts += c_t; shots += delta
        B_rem -= int(delta.sum())
    return cur_K(), int(shots.sum())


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
    print(f"  status={backend.status().status_msg}, queue="
          f"{backend.status().pending_jobs}", flush=True)

    n_train = n_test = 20
    n_anchors = 5
    n_pairs = n_train * (n_train + 1) // 2  # 210
    budget_mults = [32, 128]                  # B = mult * n_pairs
    seeds = [300]
    T = 3
    warm_frac = 0.1
    floor_frac = 0.5

    print(f"N={n_train}, m={n_anchors}, n_pairs={n_pairs}, "
          f"budgets={budget_mults}x_npairs, seeds={seeds}")

    arms = [("uniform", None),
            ("aqka_alpha", gp_alpha_weights),
            ("aqka_marg",  gp_marg_weights)]

    all_out = []
    t_start = time.time()
    for ci, seed in enumerate(seeds):
        print(f"\n=== seed {seed} ({ci+1}/{len(seeds)}, "
              f"{time.time()-t_start:.0f}s) ===", flush=True)
        rng = np.random.default_rng(seed)
        X = rng.uniform(0, np.pi, size=(n_train + n_test, N_QUBITS))
        Xtr, Xte = X[:n_train], X[n_train:]

        print(f"  oracle K (statevector)...", flush=True)
        K_train_oracle = oracle_K(Xtr, Xtr)
        K_test_oracle = oracle_K(Xte, Xtr)
        anchor_idx = rng.choice(n_train, size=n_anchors, replace=False)
        c_planted = np.zeros(n_train)
        c_planted[anchor_idx] = rng.standard_normal(n_anchors)
        ytr = K_train_oracle @ c_planted + SIGMA_N * rng.standard_normal(n_train)
        yte = K_test_oracle @ c_planted + SIGMA_N * rng.standard_normal(n_test)

        pairs = [(i, j) for i in range(n_train) for j in range(i, n_train)]
        train_circs = [build_meas_circ(Xtr[i], Xtr[j]) for (i, j) in pairs]
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
        train_circs_t = pm.run(train_circs)

        for mult in budget_mults:
            B_total = mult * n_pairs
            print(f"\n--- budget B={B_total} (mult={mult}) ---", flush=True)
            with Session(backend=backend) as session:
                sampler = SamplerV2(mode=session)
                for arm_name, sens_fn in arms:
                    K, used = run_arm_gp(arm_name, sampler, train_circs_t, pairs,
                                          n_train, ytr, B_total, T, warm_frac,
                                          floor_frac, sens_fn)
                    rmse, nll = gp_evaluate(K, K_train_oracle, K_test_oracle,
                                              ytr, yte)
                    print(f"  {arm_name:12s}: shots={used} "
                          f"RMSE={rmse:.3f} NLL={nll:.3f}", flush=True)
                    all_out.append(dict(seed=seed, mult=mult, B=B_total,
                                         arm=arm_name, used=used,
                                         rmse=rmse, nll=nll))
            with open("gp_hardware_partial.json", "w") as f:
                json.dump(all_out, f, indent=2)

    print(f"\ntotal time: {time.time() - t_start:.1f}s")
    with open("gp_hardware_final.json", "w") as f:
        json.dump(all_out, f, indent=2)
    print("saved gp_hardware_final.json")


if __name__ == "__main__":
    main()
