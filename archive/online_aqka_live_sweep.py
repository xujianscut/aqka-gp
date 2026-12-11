"""
Multi-seed online adaptive AQKA on real hardware (default: ibm_aachen).

Runs at two scales (N=20 with 5 seeds, N=30 with 3 seeds) for tight statistics
plus a larger-scale demonstration. Each (N, seed) pair runs AQKA + uniform
arms back-to-back inside a single Session for calibration consistency.
"""
import os
import sys
import time
import json
import argparse
import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session

from phase0 import krr_alpha, psd_project


N_QUBITS = 4
ZERO_KEY = "0" * N_QUBITS


def build_meas_circ(x_i, x_j):
    fm = ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear")
    qc = QuantumCircuit(N_QUBITS)
    qc.compose(fm.assign_parameters(x_i), inplace=True)
    qc.compose(fm.assign_parameters(x_j).inverse(), inplace=True)
    qc.measure_all()
    return qc.decompose().decompose()


def build_no_meas_circ(x_i, x_j):
    fm = ZZFeatureMap(N_QUBITS, reps=2, entanglement="linear")
    qc = QuantumCircuit(N_QUBITS)
    qc.compose(fm.assign_parameters(x_i), inplace=True)
    qc.compose(fm.assign_parameters(x_j).inverse(), inplace=True)
    return qc.decompose().decompose()


def oracle_K(X1, X2):
    n1, n2 = X1.shape[0], X2.shape[0]
    K = np.zeros((n1, n2))
    for i in range(n1):
        for j in range(n2):
            if np.allclose(X1[i], X2[j]):
                K[i, j] = 1.0
                continue
            qc = build_no_meas_circ(X1[i], X2[j])
            sv = Statevector(qc)
            K[i, j] = float(np.abs(sv.data[0]) ** 2)
    return K


def target_weights(K_hat, ytr, lam):
    n = K_hat.shape[0]
    K_psd = psd_project(K_hat)
    A = np.linalg.inv(K_psd + lam * np.eye(n))
    alpha = A @ ytr
    beta = A @ alpha
    g = -2 * lam ** 2 * (np.outer(beta, alpha) + np.outer(alpha, beta))
    var = np.clip(K_psd * (1.0 - K_psd), 1e-6, None)
    return np.abs(g) * np.sqrt(var)


def round_alloc(w, B, current, pairs, eta_e):
    n = len(pairs)
    arr = np.array([w[i, j] for (i, j) in pairs])
    if arr.sum() < 1e-12:
        arr = np.ones_like(arr)
    target = (B / arr.sum()) * arr
    delta = np.maximum(0.0, target - current)
    floor = eta_e * B / n
    delta = np.maximum(delta, floor)
    if delta.sum() > B:
        delta = delta * (B / delta.sum())
    di = np.floor(delta).astype(int)
    leftover = B - int(di.sum())
    if leftover > 0:
        idx = np.argsort(-arr)[:leftover]
        di[idx] += 1
    return di


def submit_pubs(sampler, circs_t, shots, label=""):
    pubs = []
    keep = []
    for k, s in enumerate(shots):
        if s <= 0:
            continue
        pubs.append((circs_t[k], None, int(s)))
        keep.append(k)
    if not pubs:
        return np.zeros(len(circs_t))
    t0 = time.time()
    print(f"      [{label}] {len(pubs)} pubs, {sum(s for s in shots if s>0)} shots", flush=True)
    job = sampler.run(pubs)
    try:
        jid = job.job_id()
        print(f"        job {jid[:12]}...", flush=True)
    except Exception:
        pass
    res = job.result()
    print(f"        done in {time.time()-t0:.1f}s", flush=True)
    cz = np.zeros(len(circs_t))
    for pub_i, k in enumerate(keep):
        try:
            cd = res[pub_i].data.meas.get_counts()
        except Exception:
            cd = res[pub_i].data.c.get_counts()
        cz[k] = cd.get(ZERO_KEY, 0)
    return cz


def run_arm(label, sampler, circs_t, pairs, n_train, c_planted, B_total,
            T, warm_frac, lam, eta_e):
    counts = np.zeros(len(pairs))
    shots = np.zeros(len(pairs), dtype=int)
    B_warm = max(1, int(warm_frac * B_total))
    s_warm = max(1, B_warm // len(pairs))
    warm = np.full(len(pairs), s_warm, dtype=int)
    c0 = submit_pubs(sampler, circs_t, warm, label=f"{label}/warm")
    counts += c0
    shots += warm

    def cur_K():
        K = np.full((n_train, n_train), 0.5)
        for k, (i, j) in enumerate(pairs):
            if shots[k] > 0:
                p = counts[k] / shots[k]
                K[i, j] = p
                K[j, i] = p
        np.fill_diagonal(K, 1.0)
        return K

    B_rem = B_total - int(shots.sum())
    if label == "aqka" and B_rem > 0:
        K_warm = cur_K()
        ytr = (psd_project(K_warm) + lam * np.eye(n_train)) @ c_planted
        for t in range(T):
            Br = B_rem // (T - t)
            if Br <= 0:
                break
            K_hat = cur_K()
            w = target_weights(K_hat, ytr, lam)
            delta = round_alloc(w, Br, shots.astype(float), pairs, eta_e)
            c_t = submit_pubs(sampler, circs_t, delta, label=f"{label}/r{t+1}")
            counts += c_t
            shots += delta
            B_rem -= int(delta.sum())
    elif label == "uniform":
        per = B_rem // len(pairs)
        extra = B_rem - per * len(pairs)
        adds = np.full(len(pairs), per, dtype=int)
        if extra > 0:
            adds[:extra] += 1
        c_u = submit_pubs(sampler, circs_t, adds, label=f"{label}/main")
        counts += c_u
        shots += adds
    return cur_K(), int(shots.sum())


def evaluate(K_est, K_train_oracle, K_test_oracle, c_planted, lam, n_train):
    K_psd = psd_project(K_est)
    ytr = (K_train_oracle + lam * np.eye(n_train)) @ c_planted
    yte = K_test_oracle @ c_planted
    alpha = krr_alpha(K_psd, ytr, lam)
    pred_val = K_test_oracle @ alpha
    pred = np.sign(pred_val); pred[pred == 0] = 1
    target = np.sign(yte); target[target == 0] = 1
    acc = float(np.mean(pred == target))
    mse = float(np.mean((pred_val - yte) ** 2))
    return acc, mse


def run_one(svc, backend, n_train, n_test, n_anchors, seed, T, warm_frac, lam,
             eta_e, B_total, save_prefix):
    print(f"\n  -- (N={n_train}, m={n_anchors}, seed={seed}, B={B_total}) --",
          flush=True)
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, np.pi, size=(n_train + n_test, N_QUBITS))
    Xtr, Xte = X[:n_train], X[n_train:]
    anchor_idx = rng.choice(n_train, size=n_anchors, replace=False)
    c_planted = np.zeros(n_train)
    c_planted[anchor_idx] = rng.normal(size=n_anchors)

    print(f"    oracle K (statevector)...", flush=True)
    K_train_oracle = oracle_K(Xtr, Xtr)
    K_test_oracle = oracle_K(Xte, Xtr)

    pairs = [(i, j) for i in range(n_train) for j in range(i, n_train)]
    train_circs = [build_meas_circ(Xtr[i], Xtr[j]) for (i, j) in pairs]
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    train_circs_t = pm.run(train_circs)

    with Session(backend=backend) as session:
        sampler = SamplerV2(mode=session)
        K_aqka, sa = run_arm("aqka", sampler, train_circs_t, pairs, n_train,
                              c_planted, B_total, T, warm_frac, lam, eta_e)
        K_unif, su = run_arm("uniform", sampler, train_circs_t, pairs, n_train,
                              c_planted, B_total, T, warm_frac, lam, eta_e)

    acc_a, mse_a = evaluate(K_aqka, K_train_oracle, K_test_oracle, c_planted, lam, n_train)
    acc_u, mse_u = evaluate(K_unif, K_train_oracle, K_test_oracle, c_planted, lam, n_train)
    print(f"    => AQKA {acc_a:.3f} (mse {mse_a:.3f}) vs uniform {acc_u:.3f} "
          f"(mse {mse_u:.3f})  gap {100*(acc_a-acc_u):+.1f} pts", flush=True)

    np.savez(f"{save_prefix}_N{n_train}_seed{seed}.npz",
             K_aqka=K_aqka, K_unif=K_unif,
             K_train_oracle=K_train_oracle, K_test_oracle=K_test_oracle,
             c_planted=c_planted, anchor_idx=anchor_idx,
             acc_a=acc_a, mse_a=mse_a, acc_u=acc_u, mse_u=mse_u,
             shots_a=sa, shots_u=su, n_anchors=n_anchors,
             B_total=B_total, T=T, warm_frac=warm_frac, lam=lam, eta_e=eta_e)
    return {"acc_a": acc_a, "mse_a": mse_a, "acc_u": acc_u, "mse_u": mse_u}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="ibm_aachen")
    p.add_argument("--instance", default=os.environ.get("QISKIT_IBM_INSTANCE", "<INSTANCE>"))
    p.add_argument("--save-prefix", default="online_sweep")
    args = p.parse_args()

    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        print("ERROR: set QISKIT_IBM_TOKEN")
        sys.exit(1)
    print(f"connecting to {args.backend} via {args.instance}...", flush=True)
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", token=token,
                                instance=args.instance)
    backend = svc.backend(args.backend)
    print(f"  status={backend.status().status_msg}, queue="
          f"{backend.status().pending_jobs}", flush=True)

    configs = []
    # N=20 multi-seed at B=4*n_pairs (840)
    for seed in range(5):
        configs.append({"n_train": 20, "n_test": 20, "n_anchors": 4,
                         "seed": seed, "B_total": 840})
    # N=30 multi-seed at B=4*n_pairs (1860)
    for seed in range(3):
        configs.append({"n_train": 30, "n_test": 30, "n_anchors": 6,
                         "seed": 100 + seed, "B_total": 1860})

    results = []
    t_start = time.time()
    for ci, cfg in enumerate(configs):
        print(f"\n=== config {ci+1}/{len(configs)} ({time.time()-t_start:.0f}s) ===",
              flush=True)
        try:
            r = run_one(svc, backend, T=4, warm_frac=0.2, lam=0.01, eta_e=0.2,
                         save_prefix=args.save_prefix, **cfg)
            r.update(cfg)
            results.append(r)
            # save partial results so we can recover even if later seeds fail
            with open(f"{args.save_prefix}_partial.json", "w") as f:
                json.dump(results, f, indent=2)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            with open(f"{args.save_prefix}_partial.json", "w") as f:
                json.dump(results + [{"failed": str(e), **cfg}], f, indent=2)

    print(f"\n=== Summary ({len(results)} successful runs, "
          f"{time.time() - t_start:.0f}s total) ===")
    for N in [20, 30]:
        sub = [r for r in results if r["n_train"] == N]
        if not sub:
            continue
        accs_a = np.array([r["acc_a"] for r in sub])
        accs_u = np.array([r["acc_u"] for r in sub])
        gap = 100 * (accs_a - accs_u)
        print(f"N={N} ({len(sub)} seeds):")
        print(f"  AQKA acc  = {accs_a.mean():.3f} +/- {accs_a.std()/np.sqrt(len(sub)):.3f}")
        print(f"  uniform   = {accs_u.mean():.3f} +/- {accs_u.std()/np.sqrt(len(sub)):.3f}")
        print(f"  gap       = {gap.mean():+.1f} +/- {gap.std()/np.sqrt(len(sub)):.1f} pts")

    with open(f"{args.save_prefix}_final.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
