"""Full Bayesian-optimization loop on Hartmann-6 with quantum-noisy kernel.

Each BO iteration:
  1. Refit GP to all observations so far using shot budget B_iter
     (uniform or AQKA-GP shot allocation)
  2. Maximize EI over a random candidate grid; pick x_t
  3. Evaluate true f(x_t), add to dataset
Report: simple regret f(x_best) - f^* over iterations, averaged across seeds.
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

from phase0 import alloc_uniform, psd_project, rbf_kernel
from phase0_gp import (
    acquisition_gp_alpha, acquisition_gp_marg_grad,
    alloc_aqka_gp, gp_posterior, _shot_jitter,
)


def hartmann6(x):
    x = np.atleast_2d(x)
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([
        [10, 3, 17, 3.5, 1.7, 8],
        [0.05, 10, 17, 0.1, 8, 14],
        [3, 3.5, 1.7, 10, 17, 8],
        [17, 8, 0.05, 10, 0.1, 14],
    ])
    P = 1e-4 * np.array([
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381],
    ])
    out = np.zeros(x.shape[0])
    for i in range(x.shape[0]):
        inner = (A * (x[i] - P) ** 2).sum(axis=1)
        out[i] = -(alpha * np.exp(-inner)).sum()
    return out


def expected_improvement(mu, var, y_best, xi=0.01):
    sd = np.sqrt(np.clip(var, 1e-12, None))
    imp = y_best - mu - xi
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def bo_run(seed, allocator, n_init=30, n_iter=20, B_iter=500_000,
            n_cand=1000, sigma_n=0.05, gamma=2.0):
    rng = np.random.default_rng(seed)
    d = 6
    X = rng.uniform(0, 1, size=(n_init, d))
    y = hartmann6(X) + sigma_n * rng.standard_normal(n_init)
    regrets = []
    for it in range(n_iter):
        K = rbf_kernel(X, X, gamma)
        if allocator == "uniform":
            est = alloc_uniform(K, B_iter, rng)
        elif allocator == "aqka_alpha":
            est = alloc_aqka_gp(K, y, B_iter, rng, acquisition_gp_alpha, sigma_n)
        elif allocator == "aqka_marg":
            est = alloc_aqka_gp(K, y, B_iter, rng, acquisition_gp_marg_grad, sigma_n)
        K_hat = psd_project(est.Khat())
        jit = _shot_jitter(est, len(X))
        Xc = rng.uniform(0, 1, size=(n_cand, d))
        K_c = rbf_kernel(Xc, X, gamma)
        mu, var = gp_posterior(K_hat, K_c, y, sigma_n, jitter=jit)
        ei = expected_improvement(mu, var, float(y.min()))
        idx = int(np.argmax(ei))
        x_new = Xc[idx]
        y_new = float(hartmann6(x_new.reshape(1, -1))[0]
                       + sigma_n * rng.standard_normal())
        X = np.vstack([X, x_new]); y = np.append(y, y_new)
        regrets.append(float(y.min() + 3.32237))
    return regrets


def main():
    seeds = list(range(8))
    n_iter = 20
    n_init = 30
    B_iter = 500_000
    allocators = ["uniform", "aqka_alpha", "aqka_marg"]

    t0 = time.time()
    out = {a: np.zeros((len(seeds), n_iter)) for a in allocators}
    for si, s in enumerate(seeds):
        for a in allocators:
            r = bo_run(s, a, n_init=n_init, n_iter=n_iter, B_iter=B_iter)
            out[a][si] = r
        print(f"seed {s}: " + " ".join(f"{a}={out[a][si,-1]:.3f}" for a in allocators)
              + f" ({time.time()-t0:.0f}s)")

    print("\n=== Hartmann-6 simple regret over BO iterations (8 seeds) ===")
    print(f"{'iter':>5s}  " + " ".join(f"{a:>14s}" for a in allocators))
    for it in range(n_iter):
        cells = []
        for a in allocators:
            mu = out[a][:, it].mean(); se = out[a][:, it].std()/np.sqrt(len(seeds))
            cells.append(f"{mu:.3f}±{se:.3f}")
        if it in (0, 4, 9, 14, 19):
            print(f"{it+1:>5d}  " + " ".join(f"{c:>14s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"uniform":"tab:blue","aqka_alpha":"tab:red","aqka_marg":"tab:brown"}
    labels = {"uniform":"uniform",
              "aqka_alpha":r"AQKA-GP $|\alpha_i\alpha_j|$",
              "aqka_marg":"AQKA-GP marg-lik"}
    iters = np.arange(1, n_iter + 1)
    for a in allocators:
        mu = out[a].mean(0); se = out[a].std(0)/np.sqrt(len(seeds))
        ax.errorbar(iters, mu, yerr=se, fmt="-o", color=colors[a],
                    lw=2, ms=6, capsize=3, label=labels[a])
    ax.set_xlabel("BO iteration")
    ax.set_ylabel(r"simple regret on Hartmann-6")
    ax.set_title(r"Full BO loop, $B_{\mathrm{iter}}=5\!\times\!10^5$ shots, 8 seeds")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig("phase0_gp_bo_loop.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_bo_loop.npz", **{a: out[a] for a in allocators})
    print("saved phase0_gp_bo_loop.{png,npz}")


if __name__ == "__main__":
    main()
