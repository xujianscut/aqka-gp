"""Sparse GP with inducing points + shot-budgeted quantum kernel.

Standard Titsias-2009 SGPR / VFE collapsed posterior:
  A    = K_uu + sigma^-2 K_uf K_fu                  (m x m)
  beta = sigma^-2 A^{-1} K_uf y                     (m, posterior mean coefs)
  mu*  = K_{*,u} beta                               (predictive mean)

Closed-form sensitivity for each kernel entry:
  alpha_q = sigma^-2 (y - K_fu beta)                (n, residual)
  d mu_t / d K_uf[i,j] = (1/sigma^2)(K_{*,u} A^-1)_{tj} (y_i - K_fu[i,:] beta)
  → sens(K_uf[i,j]) ∝ |alpha_q[i] * beta[j]|
  → sens(K_uu[j,k]) ∝ |beta[j] * beta[k]| (rank-1 outer)

This is the inducing-point analogue of the AQKA-GP-|alpha alpha| sensitivity:
the rank-1 structure is preserved.

Compare uniform shot allocation over {K_uu, K_uf} entries (m(m+1)/2 + mn)
against AQKA-VFE that weights by these sensitivities.
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0 import psd_project, rbf_kernel
from phase0_gp import make_data_gp


def make_data_with_inducing(n_train=300, n_test=80, n_induce=40, d=6,
                             gamma=0.1, sigma_n=0.3, seed=0):
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_test
    X = rng.standard_normal((n_tot, d))
    K = rbf_kernel(X, X, gamma)
    Kj = K + 1e-6 * np.eye(n_tot)
    L = np.linalg.cholesky(Kj)
    f = L @ rng.standard_normal(n_tot)
    y = f + sigma_n * rng.standard_normal(n_tot)
    Xtr, Xte = X[:n_train], X[n_train:]
    ytr, yte = y[:n_train], y[n_train:]
    idx = rng.choice(n_train, n_induce, replace=False)
    Z = Xtr[idx]
    K_uu = rbf_kernel(Z, Z, gamma)
    K_fu = rbf_kernel(Xtr, Z, gamma)
    K_te_u = rbf_kernel(Xte, Z, gamma)
    return Xtr, Xte, ytr, yte, Z, K_uu, K_fu, K_te_u


def sgpr_predict(K_te_u, K_uu_hat, K_fu_hat, y, sigma_n, jitter=1e-3):
    """SGPR predictive mean using sparse VFE."""
    m = K_uu_hat.shape[0]
    inv_s2 = 1.0 / sigma_n ** 2
    A = psd_project(K_uu_hat, eps=1e-4) + inv_s2 * (K_fu_hat.T @ K_fu_hat) + jitter * np.eye(m)
    L = np.linalg.cholesky(A)
    Kfu_y = K_fu_hat.T @ y
    beta = inv_s2 * np.linalg.solve(L.T, np.linalg.solve(L, Kfu_y))
    return K_te_u @ beta


def sgpr_test_rmse(K_te_u, K_uu_hat, K_fu_hat, y_tr, y_te, sigma_n, jitter=1e-3):
    mu = sgpr_predict(K_te_u, K_uu_hat, K_fu_hat, y_tr, sigma_n, jitter)
    return float(np.sqrt(np.mean((y_te - mu) ** 2)))


def sgpr_sensitivity(K_uu_hat, K_fu_hat, y, sigma_n, jitter=1e-3):
    """Returns sens_uu (m x m) and sens_fu (n x m)."""
    m = K_uu_hat.shape[0]
    inv_s2 = 1.0 / sigma_n ** 2
    A = psd_project(K_uu_hat, eps=1e-4) + inv_s2 * (K_fu_hat.T @ K_fu_hat) + jitter * np.eye(m)
    L = np.linalg.cholesky(A)
    Kfu_y = K_fu_hat.T @ y
    beta = inv_s2 * np.linalg.solve(L.T, np.linalg.solve(L, Kfu_y))
    alpha_q = inv_s2 * (y - K_fu_hat @ beta)  # residual / sigma^2
    sens_fu = np.abs(np.outer(alpha_q, beta))
    sens_uu = np.abs(np.outer(beta, beta))
    return sens_uu, sens_fu


def sample_entries(K_uu_true, K_fu_true, ds_uu, ds_fu, rng):
    """Bernoulli-sample each entry with the given number of shots."""
    n, m = K_fu_true.shape
    K_uu_hat = np.full((m, m), 0.5)
    K_fu_hat = np.full((n, m), 0.5)
    totals_uu = ds_uu.copy()
    for i in range(m):
        for j in range(i, m):
            s = int(ds_uu[i, j])
            if s <= 0: continue
            obs = rng.binomial(s, float(np.clip(K_uu_true[i, j], 0, 1)))
            K_uu_hat[i, j] = K_uu_hat[j, i] = obs / s
    np.fill_diagonal(K_uu_hat, 1.0)
    for i in range(n):
        for j in range(m):
            s = int(ds_fu[i, j])
            if s <= 0: continue
            obs = rng.binomial(s, float(np.clip(K_fu_true[i, j], 0, 1)))
            K_fu_hat[i, j] = obs / s
    used = int(ds_uu[np.triu_indices(m)].sum() + ds_fu.sum())
    return K_uu_hat, K_fu_hat, used


def alloc_uniform_sparse(K_uu_true, K_fu_true, B, rng):
    n, m = K_fu_true.shape
    n_uu = m * (m + 1) // 2
    n_fu = n * m
    n_total = n_uu + n_fu
    per = B // n_total
    extra = B - per * n_total
    ds_uu = np.full((m, m), per, dtype=int); np.fill_diagonal(ds_uu, per)
    ds_fu = np.full((n, m), per, dtype=int)
    if extra > 0:
        # Spread extra over first 'extra' entries
        ds_fu[0, :min(extra, m)] += 1
    return sample_entries(K_uu_true, K_fu_true, ds_uu, ds_fu, rng)


def alloc_aqka_sparse(K_uu_true, K_fu_true, y, B, rng, sigma_n=0.3, floor_frac=0.5,
                       warm_frac=0.1):
    n, m = K_fu_true.shape
    n_uu = m * (m + 1) // 2
    n_fu = n * m
    n_total = n_uu + n_fu
    # Step 1: warmup + floor uniform
    B_first = int((floor_frac + warm_frac) * B)
    per1 = max(1, B_first // n_total)
    ds_uu = np.full((m, m), per1, dtype=int)
    ds_fu = np.full((n, m), per1, dtype=int)
    K_uu_hat, K_fu_hat, used1 = sample_entries(K_uu_true, K_fu_true, ds_uu, ds_fu, rng)
    B_rem = B - used1
    if B_rem <= 0:
        return K_uu_hat, K_fu_hat, used1

    # Step 2: sensitivity
    sens_uu, sens_fu = sgpr_sensitivity(K_uu_hat, K_fu_hat, y, sigma_n)
    var_uu = np.clip(K_uu_hat * (1 - K_uu_hat), 1e-6, None)
    var_fu = np.clip(K_fu_hat * (1 - K_fu_hat), 1e-6, None)
    w_uu = sens_uu * np.sqrt(var_uu)
    w_fu = sens_fu * np.sqrt(var_fu)

    # Total weight: only upper triangle of uu
    iu = np.triu_indices(m)
    w_arr = np.concatenate([w_uu[iu], w_fu.ravel()])
    if w_arr.sum() < 1e-12:
        w_arr = np.ones_like(w_arr)
    targets = (B_rem / w_arr.sum()) * w_arr
    ds = np.floor(targets).astype(int)
    leftover = B_rem - int(ds.sum())
    if leftover > 0:
        idx = np.argsort(-w_arr)[:leftover]
        ds[idx] += 1

    # Sample additional shots
    ds_uu_add = np.zeros((m, m), dtype=int)
    for k, (i, j) in enumerate(zip(*iu)):
        ds_uu_add[i, j] = ds[k]
        if i != j: ds_uu_add[j, i] = ds[k]
    ds_fu_add = ds[len(iu[0]):].reshape(n, m)
    # Sample each new shot batch and combine with existing
    K_uu_add, K_fu_add, used2 = sample_entries(K_uu_true, K_fu_true,
                                                  ds_uu_add, ds_fu_add, rng)
    # Combine: weighted average by shot counts
    total_uu = ds_uu + ds_uu_add
    new_uu = K_uu_hat * 0
    msk = total_uu > 0
    new_uu[msk] = (K_uu_hat[msk] * ds_uu[msk] + K_uu_add[msk] * ds_uu_add[msk]) / total_uu[msk]
    np.fill_diagonal(new_uu, 1.0)

    total_fu = ds_fu + ds_fu_add
    new_fu = K_fu_hat * 0
    msk = total_fu > 0
    new_fu[msk] = (K_fu_hat[msk] * ds_fu[msk] + K_fu_add[msk] * ds_fu_add[msk]) / total_fu[msk]
    used = used1 + used2
    return new_uu, new_fu, used


def run_one(seed, B, n_train=200, n_induce=30, sigma_n=0.3):
    Xtr, Xte, ytr, yte, Z, K_uu, K_fu, K_te_u = make_data_with_inducing(
        n_train=n_train, n_test=80, n_induce=n_induce,
        sigma_n=sigma_n, seed=seed)

    out = {"oracle": sgpr_test_rmse(K_te_u, K_uu, K_fu, ytr, yte, sigma_n)}
    rng = np.random.default_rng(seed * 1_000_003 + B + 1)
    K_uu_u, K_fu_u, _ = alloc_uniform_sparse(K_uu, K_fu, B, rng)
    out["uniform"] = sgpr_test_rmse(K_te_u, K_uu_u, K_fu_u, ytr, yte, sigma_n)
    rng = np.random.default_rng(seed * 1_000_003 + B + 2)
    K_uu_a, K_fu_a, _ = alloc_aqka_sparse(K_uu, K_fu, ytr, B, rng, sigma_n)
    out["aqka_vfe"] = sgpr_test_rmse(K_te_u, K_uu_a, K_fu_a, ytr, yte, sigma_n)
    return out


def main():
    seeds = list(range(6))
    n_train, n_induce = 200, 30
    n_entries = n_induce * (n_induce + 1) // 2 + n_train * n_induce  # 465 + 6000 = 6465
    budgets = [10 * n_entries, 50 * n_entries, 200 * n_entries, 1000 * n_entries]
    methods = ["uniform", "aqka_vfe"]

    t0 = time.time()
    res = {m: np.zeros((len(seeds), len(budgets))) for m in methods}
    oracle = []
    for si, s in enumerate(seeds):
        for bi, B in enumerate(budgets):
            r = run_one(s, B, n_train=n_train, n_induce=n_induce)
            for m in methods:
                res[m][si, bi] = r[m]
            if bi == 0: oracle.append(r["oracle"])
        print(f"seed {s} done ({time.time()-t0:.0f}s) oracle={oracle[-1]:.3f}")

    oracle_mean = float(np.mean(oracle))
    print(f"\n=== sparse SGPR/VFE RMSE (n={n_train}, m={n_induce}, "
          f"{n_entries} entries, 6 seeds, oracle={oracle_mean:.3f}) ===")
    print(f"{'B':>12s}  shots/entry  " + " ".join(f"{m:>14s}" for m in methods))
    for bi, B in enumerate(budgets):
        cells = [f"{res[m][:,bi].mean():.3f}±{res[m][:,bi].std()/np.sqrt(len(seeds)):.3f}"
                 for m in methods]
        spe = B / n_entries
        print(f"{B:>12d}  {spe:>10.0f}   " + " ".join(f"{c:>14s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"uniform":"tab:blue","aqka_vfe":"tab:red"}
    labels = {"uniform":"uniform","aqka_vfe":"AQKA-VFE"}
    ax.axhline(oracle_mean, color="k", ls="--", alpha=0.5,
               label=f"oracle ({oracle_mean:.3f})")
    for m in methods:
        mu = res[m].mean(0); se = res[m].std(0)/np.sqrt(len(seeds))
        ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                    lw=2, ms=8, capsize=4, label=labels[m])
    ax.set_xscale("log")
    ax.set_xlabel(r"total shot budget $B$")
    ax.set_ylabel("test RMSE")
    ax.set_title(rf"Sparse VFE-GP ($n_{{tr}}={n_train}, m={n_induce}$, 6 seeds)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11, loc="best")
    fig.tight_layout()
    fig.savefig("phase0_gp_sparse_vfe.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_sparse_vfe.npz", budgets=budgets,
             oracle=oracle_mean, **{m: res[m] for m in methods})
    print("saved phase0_gp_sparse_vfe.{png,npz}")


if __name__ == "__main__":
    main()
