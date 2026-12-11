"""N-scaling experiment: vary n_train in {50,100,200,400,600} on dense synthetic
GP at the moderate-budget regime (B = 50 * n_pairs), 5 seeds. Shows that
AQKA-GP gain holds across scales."""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0 import alloc_uniform, alloc_random, psd_project
from phase0_gp import (
    make_data_gp, acquisition_gp_alpha,
    acquisition_gp_marg_grad, acquisition_gp_loo,
    alloc_aqka_gp, gp_test_rmse, _shot_jitter,
)


def run_one(seed, n_train, budget_mult=50, sigma_n=0.3):
    n_test = max(40, n_train // 4)
    Xtr, Xte, ytr, yte, K_tr, K_te = make_data_gp(
        n_train=n_train, n_test=n_test, d=6, gamma=0.1,
        sigma_n=sigma_n, seed=seed)
    n_pairs = n_train * (n_train + 1) // 2
    B = budget_mult * n_pairs

    methods = {
        "uniform":  lambda rng: alloc_uniform(K_tr, B, rng),
        "gp_alpha": lambda rng: alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n),
        "gp_loo":   lambda rng: alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_loo, sigma_n),
        "gp_marg":  lambda rng: alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_marg_grad, sigma_n),
    }
    out = {"B": B, "n_pairs": n_pairs}
    for m, fn in methods.items():
        rng = np.random.default_rng(seed * 1_000_003 + n_train * 17 + abs(hash(m)) % 991)
        est = fn(rng)
        K_hat = psd_project(est.Khat())
        jit = _shot_jitter(est, n_train)
        out[m] = gp_test_rmse(K_hat, K_te, ytr, yte, sigma_n, jit)
    return out


def main():
    ns = [50, 100, 200, 400, 600]
    seeds = list(range(5))
    methods = ["uniform", "gp_alpha", "gp_loo", "gp_marg"]
    rmse = {m: np.zeros((len(seeds), len(ns))) for m in methods}
    t0 = time.time()
    for ni, n in enumerate(ns):
        for si, s in enumerate(seeds):
            r = run_one(s, n)
            for m in methods:
                rmse[m][si, ni] = r[m]
        print(f"n={n} B={r['B']:,} done ({time.time()-t0:.0f}s)")

    print("\n=== test RMSE by n (5 seeds, B = 50 n_pairs) ===")
    header = " ".join(f"{m:>13s}" for m in methods)
    print(f"{'n':>5s}  {header}")
    for ni, n in enumerate(ns):
        cells = [f"{rmse[m][:,ni].mean():.3f}±{rmse[m][:,ni].std()/np.sqrt(len(seeds)):.3f}"
                 for m in methods]
        print(f"{n:>5d}  " + " ".join(f"{c:>13s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(7.5, 5))
    colors = {"uniform":"tab:blue","gp_alpha":"tab:red","gp_loo":"tab:purple","gp_marg":"tab:brown"}
    labels = {"uniform":"uniform","gp_alpha":r"AQKA-GP $|\alpha_i\alpha_j|$",
              "gp_loo":"AQKA-GP LOO","gp_marg":"AQKA-GP marg-lik"}
    for m in methods:
        mu = rmse[m].mean(0); se = rmse[m].std(0) / np.sqrt(len(seeds))
        ax.errorbar(ns, mu, yerr=se, fmt="-o", color=colors[m],
                    lw=2, ms=8, capsize=4, label=labels[m])
    ax.set_xlabel(r"training-set size $n_{tr}$")
    ax.set_ylabel("test RMSE")
    ax.set_title(r"$N$-scaling at $B = 50\,n_{\mathrm{pairs}}$, dense GP-prior, 5 seeds")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=10)
    fig.tight_layout()
    fig.savefig("phase0_gp_nscale.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_nscale.npz", ns=ns, **{m: rmse[m] for m in methods})
    print("saved phase0_gp_nscale.{png,npz}")


if __name__ == "__main__":
    main()
