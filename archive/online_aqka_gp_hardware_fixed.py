"""Fixed-budget AQKA-GP hardware experiment.

Repairs the iterative-allocator leakage of the original hardware run by
(a) consuming the full budget in TWO rounds: warmup + uniform-floor (one batch),
    then sensitivity-driven top-up (one batch);
(b) re-normalizing the top-up so the actual shots used equal the residual
    budget exactly.

Result: AQKA arms now use the same B_total as uniform, restoring a fair
fixed-budget head-to-head.
"""
import os
import sys
import time
import json
import numpy as np

from online_aqka_live_sweep import (
    oracle_K, submit_pubs, build_meas_circ, psd_project, N_QUBITS, ZERO_KEY,
)
from online_aqka_gp_hardware import (
    gp_alpha_weights, gp_marg_weights, gp_evaluate, SIGMA_N,
)
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager


def run_arm_fixed(label, sampler, circs_t, pairs, n_train, ytr, B_total,
                    warm_frac, floor_frac, sens_fn):
    """Two-batch fixed-budget allocator: warmup+floor (B_floor), top-up (B_rem).
    No iterative rounds, no per-pair clamp leakage. Final shots = B_total."""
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

    # AQKA-GP fixed-budget: 1 warmup/floor batch, 1 sensitivity-driven top-up
    B_floor = int((floor_frac + warm_frac) * B_total)
    per_floor = max(1, B_floor // len(pairs))
    floor_adds = np.full(len(pairs), per_floor, dtype=int)
    c0 = submit_pubs(sampler, circs_t, floor_adds, label=f"{label}/floor")
    counts += c0; shots += floor_adds
    used_so_far = int(shots.sum())
    B_rem = B_total - used_so_far
    if B_rem <= 0:
        return cur_K(), used_so_far

    K_hat = cur_K()
    w = sens_fn(K_hat, ytr)
    arr = np.array([w[i, j] for (i, j) in pairs])
    if arr.sum() < 1e-12:
        arr = np.ones_like(arr)
    target = (B_rem / arr.sum()) * arr
    add = np.floor(target).astype(int)
    leftover = B_rem - int(add.sum())
    if leftover > 0:
        idx = np.argsort(-arr)[:leftover]
        add[idx] += 1
    c1 = submit_pubs(sampler, circs_t, add, label=f"{label}/sens")
    counts += c1; shots += add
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
    budget_mults = [128]
    seeds = [500, 501, 502]
    warm_frac = 0.1
    floor_frac = 0.5

    print(f"FIXED-BUDGET N={n_train}, m={n_anchors}, n_pairs={n_pairs}, "
          f"budgets={budget_mults}x_npairs, seeds={seeds}", flush=True)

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
            print(f"\n--- FIXED-BUDGET B={B_total} (mult={mult}) ---", flush=True)
            with Session(backend=backend) as session:
                sampler = SamplerV2(mode=session)
                for arm_name, sens_fn in arms:
                    K, used = run_arm_fixed(arm_name, sampler, train_circs_t, pairs,
                                              n_train, ytr, B_total, warm_frac,
                                              floor_frac, sens_fn)
                    rmse, nll = gp_evaluate(K, K_train_oracle, K_test_oracle,
                                              ytr, yte)
                    print(f"  {arm_name:12s}: shots={used} "
                          f"RMSE={rmse:.3f} NLL={nll:.3f}", flush=True)
                    all_out.append(dict(seed=seed, mult=mult, B=B_total,
                                         arm=arm_name, backend=backend_name,
                                         used=used, rmse=rmse, nll=nll))
            with open("gp_hardware_fixed_partial.json", "w") as f:
                json.dump(all_out, f, indent=2)

    print(f"\ntotal time: {time.time() - t_start:.1f}s")
    with open("gp_hardware_fixed_final.json", "w") as f:
        json.dump(all_out, f, indent=2)
    print("saved gp_hardware_fixed_final.json")


if __name__ == "__main__":
    main()
