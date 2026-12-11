"""BO surrogate quality experiment: compare uniform vs AQKA-GP kernel fit
on quality of EI maximization, given the same shot budget.

Setup:
  1. Sample n_train query points uniformly in [0,1]^d, evaluate f(x).
  2. Fit GP to (X, y) with quantum-noisy kernel built under either uniform
     or AQKA-GP shot allocation.
  3. Evaluate EI(x*) at a dense grid of candidate test points x*.
  4. Pick the argmax-EI candidate; report its true f-regret vs. the
     known argmax of f.

Functions: Branin (2D), Hartmann-3, Hartmann-6.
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


# ---- benchmark functions (all minimization, mapped to standardized [0,1]^d) ----

def branin(x):
    """x in [0,1]^2. Standard Branin minimum is 0.397887."""
    x = np.atleast_2d(x)
    x1 = 15 * x[:, 0] - 5
    x2 = 15 * x[:, 1]
    a, b, c = 1, 5.1 / (4 * np.pi ** 2), 5 / np.pi
    r, s, t = 6, 10, 1 / (8 * np.pi)
    return a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s


def hartmann3(x):
    x = np.atleast_2d(x)
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([[3.0, 10, 30], [0.1, 10, 35], [3.0, 10, 30], [0.1, 10, 35]])
    P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470],
                          [1091, 8732, 5547], [381, 5743, 8828]])
    out = np.zeros(x.shape[0])
    for i in range(x.shape[0]):
        inner = (A * (x[i] - P) ** 2).sum(axis=1)
        out[i] = -(alpha * np.exp(-inner)).sum()
    return out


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


FUNCS = {
    "branin": (branin, 2, 0.397887),
    "hartmann3": (hartmann3, 3, -3.86278),
    "hartmann6": (hartmann6, 6, -3.32237),
}


def expected_improvement(mu, var, y_best, xi=0.01):
    sd = np.sqrt(np.clip(var, 1e-12, None))
    imp = y_best - mu - xi
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def run_one(fn_name, B, seed, allocator_name, n_train=120, n_cand=2000,
             sigma_n=0.05, gamma=2.0):
    func, d, _ = FUNCS[fn_name]
    rng = np.random.default_rng(seed)
    Xtr = rng.uniform(0, 1, size=(n_train, d))
    ytr = func(Xtr) + sigma_n * rng.standard_normal(n_train)
    Xcand = rng.uniform(0, 1, size=(n_cand, d))
    ycand_true = func(Xcand)

    K_tr = rbf_kernel(Xtr, Xtr, gamma)
    K_cand_tr = rbf_kernel(Xcand, Xtr, gamma)

    if allocator_name == "uniform":
        est = alloc_uniform(K_tr, B, rng)
    elif allocator_name == "aqka_alpha":
        est = alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n)
    elif allocator_name == "aqka_marg":
        est = alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_marg_grad, sigma_n)
    else:
        raise ValueError(allocator_name)
    K_hat = psd_project(est.Khat())
    jit = _shot_jitter(est, n_train)

    mu, var = gp_posterior(K_hat, K_cand_tr, ytr, sigma_n, jitter=jit)
    y_best = float(ytr.min())
    ei = expected_improvement(mu, var, y_best)
    idx = int(np.argmax(ei))
    return float(ycand_true[idx])


def main():
    seeds = list(range(8))
    budgets = [200_000, 1_000_000, 5_000_000]
    allocators = ["uniform", "aqka_alpha", "aqka_marg"]
    functions = list(FUNCS.keys())

    out = {}
    for fn_name in functions:
        _, _, f_min = FUNCS[fn_name]
        t0 = time.time()
        regret = np.zeros((len(allocators), len(seeds), len(budgets)))
        for ai, a in enumerate(allocators):
            for si, s in enumerate(seeds):
                for bi, B in enumerate(budgets):
                    y_pick = run_one(fn_name, B, s, a)
                    regret[ai, si, bi] = y_pick - f_min
        out[fn_name] = regret
        print(f"\n=== {fn_name} simple regret (f_min={f_min:.3f}), 8 seeds ===")
        print(f"{'B':>10s}  " + " ".join(f"{a:>12s}" for a in allocators))
        for bi, B in enumerate(budgets):
            cells = []
            for ai in range(len(allocators)):
                r = regret[ai, :, bi]
                cells.append(f"{r.mean():.3f}±{r.std()/np.sqrt(len(seeds)):.2f}")
            print(f"{B:>10d}  " + " ".join(f"{c:>12s}" for c in cells))
        print(f"  time: {time.time()-t0:.1f}s")

    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, len(functions), figsize=(5*len(functions), 4.5))
    colors = {"uniform": "tab:blue", "aqka_alpha": "tab:red", "aqka_marg": "tab:brown"}
    labels = {"uniform": "uniform", "aqka_alpha": r"AQKA-GP $|\alpha_i\alpha_j|$",
              "aqka_marg": "AQKA-GP marg-lik"}
    for ax, fn_name in zip(axes, functions):
        regret = out[fn_name]
        for ai, a in enumerate(allocators):
            mu = regret[ai].mean(0); se = regret[ai].std(0) / np.sqrt(len(seeds))
            ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[a],
                        lw=2, ms=7, capsize=4, label=labels[a])
        ax.set_xscale("log")
        ax.set_xlabel(r"shot budget $B$")
        ax.set_ylabel("simple regret")
        ax.set_title(f"BO surrogate: {fn_name}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig("phase0_gp_bo.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_bo.npz", **{f: out[f] for f in out})
    print("\nsaved phase0_gp_bo.{png,npz}")


if __name__ == "__main__":
    main()
