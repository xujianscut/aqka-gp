"""Online streaming GP regression with shot-budgeted quantum kernel.

At each step t = 1, ..., T:
  - new data point x_t arrives, true y_t = f(x_t) + noise
  - predict y_hat_t from current GP fit (without seeing y_t)
  - cumulative regret += (y_t - y_hat_t)^2
  - retrain GP on (X_{1:t}, y_{1:t}) with shot budget B_step
Methods: uniform, AQKA-GP {alpha, marg}. Report cumulative MSE.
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
    acquisition_gp_alpha, acquisition_gp_marg_grad,
    alloc_aqka_gp, gp_posterior, _shot_jitter,
)


def make_stream(n_total=120, d=4, gamma=0.5, sigma_n=0.3, seed=0):
    """Single GP-prior draw, then stream points in arrival order."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, size=(n_total, d))
    K = rbf_kernel(X, X, gamma)
    Kj = K + 1e-6 * np.eye(n_total)
    L = np.linalg.cholesky(Kj)
    f = L @ rng.standard_normal(n_total)
    y = f + sigma_n * rng.standard_normal(n_total)
    return X, y


def stream_run(seed, allocator, T=80, warmup=20, B_step=200_000,
                d=4, gamma=0.5, sigma_n=0.3):
    X, y = make_stream(n_total=T + warmup, d=d, gamma=gamma,
                        sigma_n=sigma_n, seed=seed)
    rng = np.random.default_rng(seed)
    cum_sq = 0.0
    cum_traj = []
    for t in range(warmup, T + warmup):
        Xtr = X[:t]; ytr = y[:t]
        K_tr = rbf_kernel(Xtr, Xtr, gamma)
        if allocator == "uniform":
            est = alloc_uniform(K_tr, B_step, rng)
        elif allocator == "aqka_alpha":
            est = alloc_aqka_gp(K_tr, ytr, B_step, rng, acquisition_gp_alpha, sigma_n)
        elif allocator == "aqka_marg":
            est = alloc_aqka_gp(K_tr, ytr, B_step, rng, acquisition_gp_marg_grad, sigma_n)
        K_hat = psd_project(est.Khat())
        jit = _shot_jitter(est, t)
        K_te = rbf_kernel(X[t:t+1], Xtr, gamma)
        mu, _ = gp_posterior(K_hat, K_te, ytr, sigma_n, jitter=jit)
        cum_sq += float((y[t] - mu[0]) ** 2)
        cum_traj.append(cum_sq / (t - warmup + 1))  # running MSE
    return np.array(cum_traj)


def main():
    seeds = list(range(6))
    T = 60
    warmup = 30
    B_step = 200_000
    allocators = ["uniform", "aqka_alpha", "aqka_marg"]

    t0 = time.time()
    out = {a: np.zeros((len(seeds), T)) for a in allocators}
    for si, s in enumerate(seeds):
        for a in allocators:
            out[a][si] = stream_run(s, a, T=T, warmup=warmup, B_step=B_step)
        print(f"seed {s}: " +
              " ".join(f"{a}={out[a][si,-1]:.3f}" for a in allocators)
              + f" ({time.time()-t0:.0f}s)")

    print("\n=== running cumulative MSE on streaming GP (6 seeds) ===")
    for t_show in [10, 30, 60]:
        if t_show > T: continue
        cells = [f"{out[a][:,t_show-1].mean():.3f}±{out[a][:,t_show-1].std()/np.sqrt(len(seeds)):.3f}"
                 for a in allocators]
        print(f"  t={t_show:>3d}  " + " ".join(f"{c:>14s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"uniform":"tab:blue","aqka_alpha":"tab:red","aqka_marg":"tab:brown"}
    labels = {"uniform":"uniform",
              "aqka_alpha":r"AQKA-GP $|\alpha_i\alpha_j|$",
              "aqka_marg":"AQKA-GP marg-lik"}
    iters = np.arange(1, T + 1)
    for a in allocators:
        mu = out[a].mean(0); se = out[a].std(0)/np.sqrt(len(seeds))
        ax.errorbar(iters, mu, yerr=se, fmt="-", color=colors[a],
                    lw=2, capsize=3, label=labels[a])
        ax.fill_between(iters, mu-se, mu+se, color=colors[a], alpha=0.15)
    ax.set_xlabel("streaming step $t$")
    ax.set_ylabel("running test MSE")
    ax.set_title(rf"Online streaming GP, $B_{{\mathrm{{step}}}}=2\!\times\!10^5$, 6 seeds")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig("phase0_gp_online.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_online.npz", **{a: out[a] for a in allocators})
    print("saved phase0_gp_online.{png,npz}")


if __name__ == "__main__":
    main()
