"""Heteroscedastic GP regression with shot-budgeted quantum kernel.

y_i ~ N(f(x_i), sigma^2(x_i)) with sigma^2(x_i) = sigma_0^2 * (1 + lambda * ||x_i||^2)
(input-dependent noise, fixed not learned). Posterior:
  alpha = (K + diag(sigma^2(x))) ^{-1} y
The Sigma-weighted inverse breaks the rank-1 structure of the homoscedastic case,
making sensitivities more heterogeneous. AQKA should benefit more here.

Sensitivity: same |alpha_i alpha_j| structure but with Sigma-weighted alpha.
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0 import alloc_uniform, alloc_random, psd_project, all_pairs
from phase0_gp import (
    make_data_gp, _shot_jitter, gp_posterior, alloc_aqka_gp,
)


def make_data_hetero(n_train=200, n_test=80, d=4, gamma=0.1, sigma_0=0.1,
                       lam_sigma=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_test
    X = rng.standard_normal((n_tot, d))
    from phase0 import rbf_kernel
    K = rbf_kernel(X, X, gamma)
    Kj = K + 1e-6 * np.eye(n_tot)
    L = np.linalg.cholesky(Kj)
    f = L @ rng.standard_normal(n_tot)
    sigma_x = sigma_0 * np.sqrt(1 + lam_sigma * np.sum(X ** 2, axis=1))
    y = f + sigma_x * rng.standard_normal(n_tot)
    return X[:n_train], X[n_train:], y[:n_train], y[n_train:], sigma_x[:n_train], sigma_x[n_train:], K[:n_train, :n_train], K[n_train:, :n_train]


def hetero_alpha(K_hat, y, Sigma_diag, jitter=1e-3):
    n = K_hat.shape[0]
    A = psd_project(K_hat) + np.diag(Sigma_diag ** 2 + jitter)
    return np.linalg.solve(A, y)


def hetero_test_rmse(K_train, K_test_train, y_train, y_test, Sigma_train, jitter=1e-3):
    alpha = hetero_alpha(K_train, y_train, Sigma_train, jitter)
    mu = K_test_train @ alpha
    return float(np.sqrt(np.mean((y_test - mu) ** 2)))


def acquisition_hetero_alpha(K_hat, y, Sigma_diag):
    alpha = hetero_alpha(K_hat, y, Sigma_diag)
    return np.abs(np.outer(alpha, alpha))


def alloc_aqka_hetero(K_true, y, Sigma_diag, B, rng, sigma_n_eff,
                        floor_frac=0.5, warm_frac=0.1):
    """Drop-in wrapper around alloc_aqka_gp with hetero sensitivity."""
    def sens(K, y, _):
        return acquisition_hetero_alpha(K, y, Sigma_diag)
    return alloc_aqka_gp(K_true, y, B, rng, sens, sigma_n_eff,
                          floor_frac=floor_frac, warm_frac=warm_frac)


def run_one(seed, B, n_train=200, sigma_0=0.1, lam_sigma=0.5):
    Xtr, Xte, ytr, yte, Stra, Stes, K_tr, K_te = make_data_hetero(
        n_train=n_train, sigma_0=sigma_0, lam_sigma=lam_sigma, seed=seed)
    sigma_n_eff = float(np.median(Stra))

    out = {}
    out["oracle"] = hetero_test_rmse(K_tr, K_te, ytr, yte, Stra)

    rng_u = np.random.default_rng(seed * 1_000_003 + B + 1)
    est = alloc_uniform(K_tr, B, rng_u)
    K_hat = psd_project(est.Khat())
    jit = _shot_jitter(est, n_train)
    out["uniform"] = hetero_test_rmse(K_hat, K_te, ytr, yte, Stra, jitter=jit)

    rng_a = np.random.default_rng(seed * 1_000_003 + B + 2)
    est = alloc_aqka_hetero(K_tr, ytr, Stra, B, rng_a, sigma_n_eff)
    K_hat = psd_project(est.Khat())
    jit = _shot_jitter(est, n_train)
    out["aqka_hetero"] = hetero_test_rmse(K_hat, K_te, ytr, yte, Stra, jitter=jit)

    return out


def main():
    seeds = list(range(6))
    budgets = [200_000, 1_000_000, 5_000_000, 20_000_000]
    methods = ["uniform", "aqka_hetero"]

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
    print(f"\n=== Heteroscedastic GP test RMSE (n=200, 6 seeds, oracle={oracle_mean:.3f}) ===")
    print(f"{'B':>10s}  " + " ".join(f"{m:>14s}" for m in methods))
    for bi, B in enumerate(budgets):
        cells = [f"{res[m][:,bi].mean():.3f}±{res[m][:,bi].std()/np.sqrt(len(seeds)):.3f}"
                 for m in methods]
        print(f"{B:>10d}  " + " ".join(f"{c:>14s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"uniform":"tab:blue","aqka_hetero":"tab:red"}
    labels = {"uniform":"uniform","aqka_hetero":"AQKA-Hetero-GP"}
    ax.axhline(oracle_mean, color="k", ls="--", alpha=0.5,
               label=f"oracle ({oracle_mean:.3f})")
    for m in methods:
        mu = res[m].mean(0); se = res[m].std(0)/np.sqrt(len(seeds))
        ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                    lw=2, ms=8, capsize=4, label=labels[m])
    ax.set_xscale("log")
    ax.set_xlabel(r"total shot budget $B$")
    ax.set_ylabel("test RMSE")
    ax.set_title(r"Heteroscedastic GP, $\sigma^2(x) = \sigma_0^2(1 + 0.5\|x\|^2)$, 6 seeds")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11, loc="best")
    fig.tight_layout()
    fig.savefig("phase0_gp_hetero.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_hetero.npz", budgets=budgets, oracle=oracle_mean,
             **{m: res[m] for m in methods})
    print("saved phase0_gp_hetero.{png,npz}")


if __name__ == "__main__":
    main()
