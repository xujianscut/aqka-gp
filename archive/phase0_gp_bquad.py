"""Bayesian Quadrature with shot-budgeted quantum kernel.

Compute I = E_{x~pi}[f(x)] with pi = N(0, I), f ~ GP(0, k_RBF). The posterior
mean of I given observations y = (f(x_i))_{i=1}^n is
  I_hat = z^T (K + sigma_n^2 I)^{-1} y = z^T alpha
where z_i = E_{x~pi}[k(x_i, x)] is the "kernel mean embedding" of pi.

For RBF k(x,x') = exp(-gamma ||x-x'||^2) and pi = N(0, I_d):
  z_i = (1/(1+2gamma))^{d/2} exp(-gamma/(1+2gamma) ||x_i||^2)

Sensitivity of I_hat to K_ij (via inverse identity):
  partial I/partial K_ij propto |z_i alpha'_j + z_j alpha'_i|
where alpha' = A^{-1} z. This is a rank-1 outer + cross term in (z, alpha').
The pair sensitivity is highly heterogeneous: pairs where both endpoints have
large z (near origin) and large alpha' carry the most weight.
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0 import alloc_uniform, psd_project, rbf_kernel
from phase0_gp import (
    make_data_gp, _shot_jitter,
    alloc_aqka_gp, gp_posterior,
)


def kernel_mean_pi_rbf(X, gamma):
    """Kernel-mean embedding z_i = E_{x~N(0,I)}[k(x_i, x)] for RBF."""
    d = X.shape[1]
    a = 1.0 + 2.0 * gamma
    z = (1.0 / a) ** (d / 2.0) * np.exp(-gamma / a * np.sum(X ** 2, axis=1))
    return z


def acquisition_bq(K_hat, y, sigma_n, X=None, gamma=None):
    """Sensitivity for Bayesian quadrature: |z_i alpha'_j + z_j alpha'_i|.
    Here alpha' = A^{-1} z (kernel-quadrature coefficients)."""
    n = K_hat.shape[0]
    A = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
    z = kernel_mean_pi_rbf(X, gamma)
    alpha_prime = np.linalg.solve(A, z)
    return np.abs(np.outer(z, alpha_prime) + np.outer(alpha_prime, z))


def _wrap_bq(sigma_n, X, gamma):
    return lambda K, y, _lam: acquisition_bq(K, y, sigma_n, X=X, gamma=gamma)


def make_data_bq(n_train=200, d=4, gamma=0.1, sigma_n=0.3, seed=0):
    """Single GP-prior draw with known integral I_true via exact computation
    over kernel-mean embedding."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_train, d))
    K = rbf_kernel(X, X, gamma)
    Kj = K + 1e-6 * np.eye(n_train)
    L = np.linalg.cholesky(Kj)
    f = L @ rng.standard_normal(n_train)
    y = f + sigma_n * rng.standard_normal(n_train)
    z = kernel_mean_pi_rbf(X, gamma)
    # Posterior mean of I with oracle K
    alpha = np.linalg.solve(K + sigma_n ** 2 * np.eye(n_train), y)
    I_oracle = float(z @ alpha)
    return X, y, K, z, I_oracle


def bq_integral_estimate(K_hat, y, z, sigma_n, jitter=1e-3):
    n = K_hat.shape[0]
    A = psd_project(K_hat) + (sigma_n ** 2 + jitter) * np.eye(n)
    alpha = np.linalg.solve(A, y)
    return float(z @ alpha)


def run_one(seed, B, n_train=200, d=4, gamma=0.1, sigma_n=0.3):
    X, y, K_true, z, I_oracle = make_data_bq(
        n_train=n_train, d=d, gamma=gamma, sigma_n=sigma_n, seed=seed)

    sens = _wrap_bq(sigma_n, X, gamma)

    methods = {
        "uniform":  lambda rng: alloc_uniform(K_true, B, rng),
        "aqka_bq":  lambda rng: alloc_aqka_gp(K_true, y, B, rng, lambda K, y, lam: acquisition_bq(K, y, sigma_n, X=X, gamma=gamma), sigma_n),
        "aqka_alpha": lambda rng: alloc_aqka_gp(K_true, y, B, rng,
                                                  lambda K, y, lam: np.abs(np.outer(np.linalg.solve(psd_project(K)+sigma_n**2*np.eye(n_train), y), np.linalg.solve(psd_project(K)+sigma_n**2*np.eye(n_train), y))), sigma_n),
    }
    out = {"I_oracle": I_oracle}
    for m, fn in methods.items():
        rng = np.random.default_rng(seed * 1_000_003 + B * 17 + abs(hash(m)) % 991)
        est = fn(rng)
        K_hat = psd_project(est.Khat())
        jit = _shot_jitter(est, n_train)
        I_hat = bq_integral_estimate(K_hat, y, z, sigma_n, jit)
        out[m] = abs(I_hat - I_oracle)
    return out


def main():
    seeds = list(range(8))
    budgets = [200_000, 1_000_000, 5_000_000, 20_000_000]
    methods = ["uniform", "aqka_bq", "aqka_alpha"]

    t0 = time.time()
    res = {m: np.zeros((len(seeds), len(budgets))) for m in methods}
    for si, s in enumerate(seeds):
        for bi, B in enumerate(budgets):
            r = run_one(s, B)
            for m in methods:
                res[m][si, bi] = r[m]
        print(f"seed {s} done ({time.time()-t0:.0f}s)")

    print(f"\n=== Bayesian Quadrature: |I_hat - I_oracle| (8 seeds) ===")
    print(f"{'B':>10s}  " + " ".join(f"{m:>14s}" for m in methods))
    for bi, B in enumerate(budgets):
        cells = [f"{res[m][:,bi].mean():.3f}±{res[m][:,bi].std()/np.sqrt(len(seeds)):.3f}"
                 for m in methods]
        print(f"{B:>10d}  " + " ".join(f"{c:>14s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"uniform":"tab:blue","aqka_bq":"tab:red","aqka_alpha":"tab:brown"}
    labels = {"uniform":"uniform","aqka_bq":"AQKA-BQ (kernel-mean sens.)",
              "aqka_alpha":r"AQKA-GP $|\alpha\alpha|$"}
    for m in methods:
        mu = res[m].mean(0); se = res[m].std(0)/np.sqrt(len(seeds))
        ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                    lw=2, ms=8, capsize=4, label=labels[m])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"total shot budget $B$")
    ax.set_ylabel(r"$|\hat I - I_\mathrm{oracle}|$ (log)")
    ax.set_title(rf"Bayesian Quadrature ($n=200$, $d=4$, $\pi=N(0,I)$, 8 seeds)")
    ax.grid(True, alpha=0.3, which="both"); ax.legend(fontsize=11, loc="best")
    fig.tight_layout()
    fig.savefig("phase0_gp_bquad.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_bquad.npz", budgets=budgets,
             **{m: res[m] for m in methods})
    print("saved phase0_gp_bquad.{png,npz}")


if __name__ == "__main__":
    main()
