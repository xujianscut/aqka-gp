"""Server-side larger sweep: n=200, 10 seeds, planted-sparse GP regression.
Adds an additional homogeneous-GP control. Outputs phase0_gp_server.{png,npz}."""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0_gp import run_one_seed


def main():
    n_train = 200
    n_test = 80
    seeds = list(range(10))
    budgets = [50_000, 200_000, 1_000_000, 5_000_000, 20_000_000]

    settings = [
        ("sparse", dict(sparse=True, n_anchors=15, sigma_n=0.3)),
        ("dense",  dict(sparse=False, sigma_n=0.3)),
    ]

    methods = ["uniform", "random", "gp_alpha", "gp_loo", "gp_marg"]
    all_data = {}

    for setting_name, kw in settings:
        t0 = time.time()
        print(f"\n========== {setting_name} ({kw}) ==========")
        per_seed = []
        for s in seeds:
            r = run_one_seed(s, budgets, n_train=n_train, n_test=n_test, **kw)
            per_seed.append(r)
            print(f"[{setting_name} seed {s}] oracle NLL={r['oracle_nll']:.3f} "
                  f"RMSE={r['oracle_rmse']:.3f}")
        dt = time.time() - t0
        print(f"[{setting_name}] {dt:.1f}s for {len(seeds)} seeds")

        nll = {m: np.array([r[m]["nll"] for r in per_seed]) for m in methods}
        rmse = {m: np.array([r[m]["rmse"] for r in per_seed]) for m in methods}
        oracle_nll = np.mean([r["oracle_nll"] for r in per_seed])
        oracle_rmse = np.mean([r["oracle_rmse"] for r in per_seed])
        all_data[setting_name] = dict(nll=nll, rmse=rmse,
                                       oracle_nll=oracle_nll,
                                       oracle_rmse=oracle_rmse)

        print(f"\n--- {setting_name} RMSE (oracle={oracle_rmse:.3f}) ---")
        header = " ".join(f"{m:>16s}" for m in methods)
        print(f"{'B':>10s}  {header}")
        for i, B in enumerate(budgets):
            cells = []
            for m in methods:
                mu = rmse[m][:, i].mean()
                se = rmse[m][:, i].std() / np.sqrt(len(seeds))
                cells.append(f"{mu:.3f}±{se:.3f}")
            print(f"{B:>10d}  " + " ".join(f"{c:>16s}" for c in cells))

        print(f"\n--- {setting_name} NLL (oracle={oracle_nll:.3f}) ---")
        for i, B in enumerate(budgets):
            cells = []
            for m in methods:
                mu = nll[m][:, i].mean()
                se = nll[m][:, i].std() / np.sqrt(len(seeds))
                cells.append(f"{mu:.2f}±{se:.2f}")
            print(f"{B:>10d}  " + " ".join(f"{c:>16s}" for c in cells))

    # Plot
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    colors = {"uniform": "tab:blue", "random": "tab:orange",
              "gp_alpha": "tab:red", "gp_loo": "tab:purple", "gp_marg": "tab:brown"}
    labels = {"uniform": "uniform", "random": "random pair",
              "gp_alpha": r"AQKA-GP $|\alpha_i\alpha_j|$",
              "gp_loo":   "AQKA-GP LOO",
              "gp_marg":  "AQKA-GP marg-lik"}

    for col, (setting_name, _) in enumerate(settings):
        d = all_data[setting_name]
        for row, (arrs, name, oracle) in enumerate([
            (d["rmse"], "test RMSE", d["oracle_rmse"]),
            (d["nll"],  "test NLL",  d["oracle_nll"]),
        ]):
            ax = axes[row, col]
            ax.axhline(oracle, color="k", ls="--", alpha=0.5,
                       label=f"oracle ({oracle:.2f})")
            for m in methods:
                a = arrs[m]
                mu = a.mean(0); se = a.std(0) / np.sqrt(a.shape[0])
                ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                            lw=2, ms=6, capsize=4, label=labels[m])
            ax.set_xscale("log")
            ax.set_xlabel("total shot budget $B$")
            ax.set_ylabel(name)
            ax.set_title(f"{setting_name} ($n_{{tr}}=${n_train}, 10 seeds) — {name}")
            ax.grid(True, alpha=0.3)
            if row == 0 and col == 0:
                ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig("phase0_gp_server.png", dpi=120, bbox_inches="tight")

    save_d = {"budgets": budgets, "n_train": n_train, "seeds": seeds}
    for setting_name in all_data:
        d = all_data[setting_name]
        save_d[f"{setting_name}_oracle_nll"] = d["oracle_nll"]
        save_d[f"{setting_name}_oracle_rmse"] = d["oracle_rmse"]
        for m in methods:
            save_d[f"{setting_name}_{m}_nll"] = d["nll"][m]
            save_d[f"{setting_name}_{m}_rmse"] = d["rmse"][m]
    np.savez("phase0_gp_server.npz", **save_d)
    print("\nsaved phase0_gp_server.png + .npz")


if __name__ == "__main__":
    main()
