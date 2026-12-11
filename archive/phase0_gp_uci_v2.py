"""UCI sweep v2: 10 seeds, paired t-test, replace yacht with kin8nm.

Datasets: energy, concrete, kin8nm, california.
Pre-commit a single sensitivity (gp_alpha) as the headline; max-over-variants
is reported as oracle upper bound only.
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml, fetch_california_housing
from scipy import stats

from phase0 import alloc_uniform, alloc_random, rbf_kernel, psd_project
from phase0_gp import (
    acquisition_gp_alpha, acquisition_gp_loo, acquisition_gp_marg_grad,
    alloc_aqka_gp, gp_test_nll, gp_test_rmse, _shot_jitter,
)


def median_heuristic_gamma(X, max_pts=500):
    n = X.shape[0]
    if n > max_pts:
        idx = np.random.default_rng(0).choice(n, max_pts, replace=False)
        X = X[idx]
    d2 = np.sum((X[:, None] - X[None, :]) ** 2, axis=-1)
    d2 = d2[np.triu_indices(len(X), 1)]
    med = float(np.median(d2))
    return 1.0 / max(med, 1e-6)


def load_dataset(name):
    if name == "energy":
        ds = fetch_openml("energy_efficiency", version=1, as_frame=True, parser="auto")
        X = ds.data.to_numpy(dtype=float)
        y = ds.target.to_numpy(dtype=float) if hasattr(ds.target, "to_numpy") \
            else np.asarray(ds.target, dtype=float)
    elif name == "concrete":
        ds = fetch_openml("Concrete_Data", version=1, as_frame=True, parser="auto")
        df = ds.data
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy(dtype=float)
    elif name == "kin8nm":
        ds = fetch_openml("kin8nm", version=1, as_frame=True, parser="auto")
        df = ds.data
        # 8 features + target
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy(dtype=float)
    elif name == "california":
        ds = fetch_california_housing()
        X, y = ds.data, ds.target
    else:
        raise ValueError(name)
    return X, y


def run_one_seed_uci(name, X_all, y_all, budgets, n_train, n_test, seed,
                      sigma_n=0.3):
    rng = np.random.default_rng(seed)
    n_total = X_all.shape[0]
    idx = rng.permutation(n_total)[: n_train + n_test]
    Xtr, Xte = X_all[idx[:n_train]], X_all[idx[n_train:n_train + n_test]]
    ytr, yte = y_all[idx[:n_train]], y_all[idx[n_train:n_train + n_test]]

    sx = StandardScaler().fit(Xtr)
    Xtr, Xte = sx.transform(Xtr), sx.transform(Xte)
    sy = StandardScaler().fit(ytr.reshape(-1, 1))
    ytr = sy.transform(ytr.reshape(-1, 1)).ravel()
    yte = sy.transform(yte.reshape(-1, 1)).ravel()

    gamma = median_heuristic_gamma(np.vstack([Xtr, Xte]))
    K_tr = rbf_kernel(Xtr, Xtr, gamma)
    K_te = rbf_kernel(Xte, Xtr, gamma)

    methods = {
        "uniform": lambda B, rng: alloc_uniform(K_tr, B, rng),
        "random":  lambda B, rng: alloc_random(K_tr, B, rng),
        "gp_alpha": lambda B, rng: alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n),
        "gp_loo": lambda B, rng: alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_loo, sigma_n),
        "gp_marg": lambda B, rng: alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_marg_grad, sigma_n),
    }
    out = {m: {"nll": [], "rmse": []} for m in methods}
    out["gamma"] = gamma
    for B in budgets:
        for m, fn in methods.items():
            rng_m = np.random.default_rng(seed * 1_000_003 + B * 17 + abs(hash(m)) % 991)
            est = fn(B, rng_m)
            K_hat = psd_project(est.Khat())
            jit = _shot_jitter(est, K_tr.shape[0])
            out[m]["nll"].append(gp_test_nll(K_hat, K_te, ytr, yte, sigma_n, jit))
            out[m]["rmse"].append(gp_test_rmse(K_hat, K_te, ytr, yte, sigma_n, jit))
    return out


def main():
    n_train = 200
    n_test = 100
    seeds = list(range(10))
    budgets = [200_000, 1_000_000, 5_000_000, 20_000_000]
    datasets = ["energy", "concrete", "kin8nm", "california"]
    methods = ["uniform", "random", "gp_alpha", "gp_loo", "gp_marg"]
    headline = "gp_alpha"  # pre-committed

    all_data = {}
    for name in datasets:
        t0 = time.time()
        print(f"\n========== loading {name} ==========")
        try:
            X, y = load_dataset(name)
        except Exception as e:
            print(f"  failed to load {name}: {e}")
            continue
        print(f"  loaded: X={X.shape}, y range=[{y.min():.2f}, {y.max():.2f}]")

        per_seed = []
        for s in seeds:
            r = run_one_seed_uci(name, X, y, budgets, n_train, n_test, s)
            per_seed.append(r)
            print(f"[{name} seed {s}] gamma={r['gamma']:.4f}")
        dt = time.time() - t0
        print(f"[{name}] {dt:.1f}s for {len(seeds)} seeds")

        nll = {m: np.array([r[m]["nll"] for r in per_seed]) for m in methods}
        rmse = {m: np.array([r[m]["rmse"] for r in per_seed]) for m in methods}
        all_data[name] = dict(nll=nll, rmse=rmse)

        print(f"\n--- {name} RMSE (10 seeds) ---")
        header = " ".join(f"{m:>14s}" for m in methods)
        print(f"{'B':>10s}  {header}")
        for i, B in enumerate(budgets):
            cells = []
            for m in methods:
                mu = rmse[m][:, i].mean()
                se = rmse[m][:, i].std() / np.sqrt(len(seeds))
                cells.append(f"{mu:.3f}±{se:.3f}")
            print(f"{B:>10d}  " + " ".join(f"{c:>14s}" for c in cells))

        u = rmse["uniform"]
        print(f"\n--- {name} headline ({headline}) vs uniform: paired t-test ---")
        print(f"{'B':>10s}  {'gain%':>8s}  {'95% CI':>20s}  {'p (paired)':>12s}")
        for i, B in enumerate(budgets):
            a = rmse[headline][:, i]
            u_b = u[:, i]
            pct_gain = 100 * (a.mean() - u_b.mean()) / u_b.mean()
            # paired bootstrap CI on % gain
            diffs = a - u_b
            t_stat, p_value = stats.ttest_rel(a, u_b)
            # 95% CI on diff
            se = diffs.std(ddof=1) / np.sqrt(len(seeds))
            ci_lo = diffs.mean() - 1.96 * se
            ci_hi = diffs.mean() + 1.96 * se
            print(f"{B:>10d}  {pct_gain:>+7.1f}%  [{ci_lo:>+7.3f},{ci_hi:>+7.3f}]  {p_value:>12.4f}")

    if not all_data:
        return

    # Save
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    colors = {"uniform":"tab:blue","random":"tab:orange","gp_alpha":"tab:red",
              "gp_loo":"tab:purple","gp_marg":"tab:brown"}
    labels = {"uniform":"uniform","random":"random pair",
              "gp_alpha":r"AQKA-GP $|\alpha_i\alpha_j|$ (headline)",
              "gp_loo":"AQKA-GP LOO","gp_marg":"AQKA-GP marg-lik"}
    names = list(all_data.keys())
    for ax, name in zip(axes.ravel(), names):
        d = all_data[name]
        for m in methods:
            a = d["rmse"][m]
            mu = a.mean(0); se = a.std(0) / np.sqrt(a.shape[0])
            ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                        lw=2, ms=6, capsize=4, label=labels[m])
        ax.set_xscale("log")
        ax.set_xlabel(r"shot budget $B$")
        ax.set_ylabel("test RMSE")
        ax.set_title(f"AQKA-GP on {name} ($n_{{tr}}=200$, 10 seeds)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="best")
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("phase0_gp_uci_v2.png", dpi=120, bbox_inches="tight")
    print("\nsaved phase0_gp_uci_v2.png")

    save_d = {"budgets": budgets, "n_train": n_train, "seeds": seeds,
              "datasets": names}
    for name in all_data:
        d = all_data[name]
        for m in methods:
            save_d[f"{name}_{m}_nll"] = d["nll"][m]
            save_d[f"{name}_{m}_rmse"] = d["rmse"][m]
    np.savez("phase0_gp_uci_v2.npz", **save_d)
    print("saved phase0_gp_uci_v2.npz")


if __name__ == "__main__":
    main()
