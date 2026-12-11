"""Multi-output GP (Cokriging / LMC) with shot-budgeted quantum kernel.

q-output GP with separable kernel: cov(y_t(x), y_t'(x')) = B[t,t'] k(x, x').
The big Gram matrix is K_big = B ⊗ K (size nq x nq); posterior:
  alpha = (K_big + sigma_n^2 I)^{-1} vec(Y)
  Y_test_pred = (B ⊗ K_*) alpha (reshaped)

For shot-budgeted setting only the k(x,x') part is noisy; B is treated as
known (or learned cheaply outside the quantum kernel).

Sensitivity: differentiate test prediction error w.r.t. K[i,j] entries.
For the Kronecker structure, the resulting sensitivity is
  sens(K[i,j]) = sum_t alpha_{t,i} alpha_{t,j} * b_tt
which reduces to |sum_t alpha_t alpha_t^T|_{ij} (B-weighted sum over outputs).
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0 import alloc_uniform, psd_project, rbf_kernel
from phase0_gp import _shot_jitter, alloc_aqka_gp


def make_multioutput_data(n_train=200, n_test=80, d=4, q=3, gamma=0.1,
                            sigma_n=0.3, seed=0):
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_test
    X = rng.standard_normal((n_tot, d))
    K = rbf_kernel(X, X, gamma)
    Kj = K + 1e-6 * np.eye(n_tot)
    L = np.linalg.cholesky(Kj)
    # Task covariance: PSD random q x q matrix
    W = rng.standard_normal((q, q))
    B = W @ W.T + 0.1 * np.eye(q)
    B = B / np.max(np.linalg.eigvalsh(B))
    Lb = np.linalg.cholesky(B + 1e-6 * np.eye(q))
    F = L @ rng.standard_normal((n_tot, q)) @ Lb.T  # n_tot x q
    Y = F + sigma_n * rng.standard_normal((n_tot, q))
    return X[:n_train], X[n_train:], Y[:n_train], Y[n_train:], K, B


def mtgp_predict(K_train, K_test_train, Y_train, B, sigma_n, jitter=1e-3):
    """Predictive mean for separable multi-output GP."""
    n, q = Y_train.shape
    K_psd = psd_project(K_train) + (sigma_n ** 2 + jitter) * np.eye(n)
    Binv = np.linalg.inv(B + 1e-6 * np.eye(q))
    # Per-output decomposition: alpha = K_psd^{-1} Y @ Binv? No -- proper:
    # Kron(B, K) alpha = vec(Y) => alpha solves (K+sigma^2/||B||) per-output mixing
    # Simpler: solve in eigenbasis of B
    eigB, Vb = np.linalg.eigh(B + 1e-6 * np.eye(q))
    Z = Y_train @ Vb       # n x q in eigenbasis
    alpha = np.zeros_like(Z)
    for k in range(q):
        Atmp = eigB[k] * K_psd + (sigma_n ** 2) * np.eye(n)
        alpha[:, k] = np.linalg.solve(Atmp, Z[:, k]) * eigB[k]
    alpha_orig = alpha @ Vb.T  # n x q
    return K_test_train @ alpha_orig


def mtgp_test_rmse(K_train, K_test_train, Y_train, Y_test, B, sigma_n, jitter=1e-3):
    Y_pred = mtgp_predict(K_train, K_test_train, Y_train, B, sigma_n, jitter)
    return float(np.sqrt(np.mean((Y_test - Y_pred) ** 2)))


def acquisition_mtgp(K_hat, Y, B, sigma_n):
    """Sensitivity from sum_t alpha_t alpha_t^T B[t,t]."""
    n, q = Y.shape
    K_psd = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
    eigB, Vb = np.linalg.eigh(B + 1e-6 * np.eye(q))
    Z = Y @ Vb
    sens = np.zeros((n, n))
    for k in range(q):
        Atmp = eigB[k] * K_psd + (sigma_n ** 2) * np.eye(n)
        ak = np.linalg.solve(Atmp, Z[:, k]) * eigB[k]
        sens += eigB[k] * np.abs(np.outer(ak, ak))
    return sens


def run_one(seed, B_shots, n_train=200, q=3, sigma_n=0.3):
    Xtr, Xte, Y_train, Y_test, K_oracle_all, B = make_multioutput_data(
        n_train=n_train, q=q, sigma_n=sigma_n, seed=seed)
    K_tr = K_oracle_all[:n_train, :n_train]
    K_te = K_oracle_all[n_train:n_train + Y_test.shape[0], :n_train]

    out = {}
    out["oracle"] = mtgp_test_rmse(K_tr, K_te, Y_train, Y_test, B, sigma_n)

    rng_u = np.random.default_rng(seed * 1_000_003 + B_shots + 1)
    est = alloc_uniform(K_tr, B_shots, rng_u)
    K_hat = psd_project(est.Khat())
    jit = _shot_jitter(est, n_train)
    out["uniform"] = mtgp_test_rmse(K_hat, K_te, Y_train, Y_test, B, sigma_n, jitter=jit)

    rng_a = np.random.default_rng(seed * 1_000_003 + B_shots + 2)
    sens = lambda K, _y, _l: acquisition_mtgp(K, Y_train, B, sigma_n)
    est = alloc_aqka_gp(K_tr, Y_train[:, 0], B_shots, rng_a, sens, sigma_n)
    K_hat = psd_project(est.Khat())
    jit = _shot_jitter(est, n_train)
    out["aqka_mtgp"] = mtgp_test_rmse(K_hat, K_te, Y_train, Y_test, B, sigma_n, jitter=jit)
    return out


def main():
    seeds = list(range(6))
    budgets = [200_000, 1_000_000, 5_000_000, 20_000_000]
    methods = ["uniform", "aqka_mtgp"]
    q = 3

    t0 = time.time()
    res = {m: np.zeros((len(seeds), len(budgets))) for m in methods}
    oracle = []
    for si, s in enumerate(seeds):
        for bi, B in enumerate(budgets):
            r = run_one(s, B)
            for m in methods:
                res[m][si, bi] = r[m]
            if bi == 0: oracle.append(r["oracle"])
        print(f"seed {s} done ({time.time()-t0:.0f}s) oracle={oracle[-1]:.3f}")

    oracle_mean = float(np.mean(oracle))
    print(f"\n=== Multi-output GP test RMSE (n=200, q={q}, 6 seeds, oracle={oracle_mean:.3f}) ===")
    print(f"{'B':>10s}  " + " ".join(f"{m:>14s}" for m in methods))
    for bi, B in enumerate(budgets):
        cells = [f"{res[m][:,bi].mean():.3f}±{res[m][:,bi].std()/np.sqrt(len(seeds)):.3f}"
                 for m in methods]
        print(f"{B:>10d}  " + " ".join(f"{c:>14s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"uniform":"tab:blue","aqka_mtgp":"tab:red"}
    labels = {"uniform":"uniform",
              "aqka_mtgp":rf"AQKA-MT-GP (Cokriging, $q={q}$)"}
    ax.axhline(oracle_mean, color="k", ls="--", alpha=0.5,
               label=f"oracle ({oracle_mean:.3f})")
    for m in methods:
        mu = res[m].mean(0); se = res[m].std(0)/np.sqrt(len(seeds))
        ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                    lw=2, ms=8, capsize=4, label=labels[m])
    ax.set_xscale("log")
    ax.set_xlabel(r"total shot budget $B$")
    ax.set_ylabel("test RMSE")
    ax.set_title(rf"Multi-output GP / Cokriging ($n=200$, $q={q}$, 6 seeds)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11, loc="best")
    fig.tight_layout()
    fig.savefig("phase0_gp_multioutput.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_multioutput.npz", budgets=budgets, oracle=oracle_mean,
             **{m: res[m] for m in methods})
    print("saved phase0_gp_multioutput.{png,npz}")


if __name__ == "__main__":
    main()
