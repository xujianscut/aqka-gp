"""Deep Gaussian Process (DGP) / DSVI with shot-budgeted quantum kernel.

We use a 2-layer DGP with sparse-VFE inducing variables at each layer
(Salimbeni-Deisenroth 2017 DSVI specialized to L=2 layers, collapsed q(u_l)):
  h_i = f_1(x_i) + xi_i     (latent intermediate, sigma_h noise)
  y_i = f_2(h_i) + eps_i    (observed output, sigma_n noise)
where f_l ~ GP(0, k_l) and we use inducing points Z_l at each layer.

The kernel budget is split between
  K_{uu,1}, K_{fu,1} (n + m1 entries)         <- layer 1
  K_{uu,2}, K_{fu,2} (n + m2 entries)         <- layer 2 (evaluated at sampled h)
We compare uniform vs AQKA-DGP allocation across both layers.

AQKA-DGP sensitivity: chain-rule the layer-2 sensitivities back through the
layer-1 forward pass. For each layer-1 entry,
  sens^{layer1}(K_{fu,1}[i,j]) = |alpha_q,1[i] * beta_1[j]| * gain_1to2
where gain_1to2 is the chain-rule amplification from layer-1 latent to layer-2
output, approximated by ||d mu_2/d h|| ~ ||beta_2||.

We use a simple shared per-layer floor (rho=0.5) and split shots so each
layer's effective per-entry shot count is comparable.
"""
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0 import psd_project, rbf_kernel
from phase0_gp_sparse_vfe import (
    sgpr_predict, sgpr_sensitivity, sample_entries,
)


def make_data_dgp(n_train=200, n_test=100, d=4, sigma_n=0.5, seed=0):
    """Multi-d regression with multimodal target — DGP-friendly."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n_train + n_test, d))
    # Multi-modal: sharp kinks across two coordinates + nonlinear interaction
    y_clean = (np.tanh(5 * X[:, 0])
                + 0.7 * np.sin(3 * X[:, 1])
                + 0.5 * X[:, 0] * X[:, 1]
                + (0.3 * X[:, 2] ** 2 if d >= 3 else 0)
                + (0.2 * np.cos(2 * X[:, 3]) if d >= 4 else 0))
    y = y_clean + sigma_n * rng.standard_normal(n_train + n_test)
    Xtr, Xte = X[:n_train], X[n_train:]
    ytr, yte = y[:n_train], y[n_train:]
    return Xtr, Xte, ytr, yte


def make_inducing(X, m, rng):
    """Random subset of X as inducing points."""
    n = X.shape[0]
    idx = rng.choice(n, m, replace=False)
    return X[idx]


def dgp_forward(K_uu_1, K_fu_1, K_te_u_1, y_target,
                K_uu_2, K_fu_2_at_h, K_te_u_2_at_h,
                sigma_h=0.5, sigma_n=0.1):
    """2-layer DGP predictive mean. Layer 1 fits y target latent h,
    Layer 2 fits y from h. This is collapsed VFE per layer, single forward pass."""
    # Layer 1: treat target y as proxy (DGP regularization)
    h_tr = sgpr_predict(K_fu_1, K_uu_1, K_fu_1, y_target, sigma_h, jitter=1e-3)
    h_te = sgpr_predict(K_te_u_1, K_uu_1, K_fu_1, y_target, sigma_h, jitter=1e-3)

    # Layer 2: use h as inputs (kernel approx as identity-mapped pair fidelity);
    # for shot-allocation comparison purposes, we use the pre-given K_fu_2 / K_te_u_2
    # whose true values depend on h (precomputed)
    y_pred = sgpr_predict(K_te_u_2_at_h, K_uu_2, K_fu_2_at_h, y_target, sigma_n,
                            jitter=1e-3)
    return y_pred


def dgp_test_rmse(K_uu_1, K_fu_1, K_te_u_1, ytr,
                    K_uu_2, K_fu_2, K_te_u_2,
                    yte, sigma_h, sigma_n):
    mu = dgp_forward(K_uu_1, K_fu_1, K_te_u_1, ytr,
                       K_uu_2, K_fu_2, K_te_u_2, sigma_h, sigma_n)
    return float(np.sqrt(np.mean((yte - mu) ** 2)))


def alloc_uniform_dgp(K_uu_1_true, K_fu_1_true, K_uu_2_true, K_fu_2_true,
                       B, rng):
    """Equal shots over all entries from both layers."""
    n1, m1 = K_fu_1_true.shape
    n2, m2 = K_fu_2_true.shape
    n_total = m1*(m1+1)//2 + n1*m1 + m2*(m2+1)//2 + n2*m2
    per = max(1, B // n_total)
    ds_uu_1 = np.full((m1, m1), per, dtype=int)
    ds_fu_1 = np.full((n1, m1), per, dtype=int)
    ds_uu_2 = np.full((m2, m2), per, dtype=int)
    ds_fu_2 = np.full((n2, m2), per, dtype=int)
    K_uu_1_h, K_fu_1_h, _ = sample_entries(K_uu_1_true, K_fu_1_true,
                                              ds_uu_1, ds_fu_1, rng)
    K_uu_2_h, K_fu_2_h, _ = sample_entries(K_uu_2_true, K_fu_2_true,
                                              ds_uu_2, ds_fu_2, rng)
    return K_uu_1_h, K_fu_1_h, K_uu_2_h, K_fu_2_h


def alloc_aqka_dgp(K_uu_1_true, K_fu_1_true, K_uu_2_true, K_fu_2_true,
                     y, B, rng, sigma_h=0.5, sigma_n=0.1,
                     floor_frac=0.5, warm_frac=0.1):
    """Per-layer AQKA, with chain-rule weighting of layer-1 by ||beta_2||."""
    n1, m1 = K_fu_1_true.shape
    n2, m2 = K_fu_2_true.shape
    n_total = m1*(m1+1)//2 + n1*m1 + m2*(m2+1)//2 + n2*m2

    # Phase 1: floor + warmup uniform
    B_first = int((floor_frac + warm_frac) * B)
    per1 = max(1, B_first // n_total)
    ds_uu_1 = np.full((m1, m1), per1, dtype=int)
    ds_fu_1 = np.full((n1, m1), per1, dtype=int)
    ds_uu_2 = np.full((m2, m2), per1, dtype=int)
    ds_fu_2 = np.full((n2, m2), per1, dtype=int)
    K_uu_1_h, K_fu_1_h, used1a = sample_entries(K_uu_1_true, K_fu_1_true,
                                                   ds_uu_1, ds_fu_1, rng)
    K_uu_2_h, K_fu_2_h, used1b = sample_entries(K_uu_2_true, K_fu_2_true,
                                                   ds_uu_2, ds_fu_2, rng)
    used1 = used1a + used1b
    B_rem = B - used1
    if B_rem <= 0:
        return K_uu_1_h, K_fu_1_h, K_uu_2_h, K_fu_2_h

    # Phase 2: per-layer sensitivity
    sens_uu_1, sens_fu_1 = sgpr_sensitivity(K_uu_1_h, K_fu_1_h, y, sigma_h)
    sens_uu_2, sens_fu_2 = sgpr_sensitivity(K_uu_2_h, K_fu_2_h, y, sigma_n)
    # Chain-rule: layer-1 entries are amplified by ||beta_2|| (downstream
    # gradient through second layer)
    A2 = psd_project(K_uu_2_h, eps=1e-4) + (1/sigma_n**2)*(K_fu_2_h.T @ K_fu_2_h) + 1e-3*np.eye(m2)
    L2 = np.linalg.cholesky(A2)
    beta_2 = (1/sigma_n**2)*np.linalg.solve(L2.T, np.linalg.solve(L2, K_fu_2_h.T @ y))
    chain_amp = float(np.linalg.norm(beta_2))
    sens_uu_1 *= chain_amp
    sens_fu_1 *= chain_amp

    # Variance terms
    var_uu_1 = np.clip(K_uu_1_h * (1 - K_uu_1_h), 1e-6, None)
    var_fu_1 = np.clip(K_fu_1_h * (1 - K_fu_1_h), 1e-6, None)
    var_uu_2 = np.clip(K_uu_2_h * (1 - K_uu_2_h), 1e-6, None)
    var_fu_2 = np.clip(K_fu_2_h * (1 - K_fu_2_h), 1e-6, None)
    w_uu_1 = sens_uu_1 * np.sqrt(var_uu_1)
    w_fu_1 = sens_fu_1 * np.sqrt(var_fu_1)
    w_uu_2 = sens_uu_2 * np.sqrt(var_uu_2)
    w_fu_2 = sens_fu_2 * np.sqrt(var_fu_2)

    iu1 = np.triu_indices(m1); iu2 = np.triu_indices(m2)
    w_arr = np.concatenate([
        w_uu_1[iu1], w_fu_1.ravel(),
        w_uu_2[iu2], w_fu_2.ravel(),
    ])
    if w_arr.sum() < 1e-12:
        w_arr = np.ones_like(w_arr)
    targets = (B_rem / w_arr.sum()) * w_arr
    ds = np.floor(targets).astype(int)
    leftover = B_rem - int(ds.sum())
    if leftover > 0:
        idx = np.argsort(-w_arr)[:leftover]
        ds[idx] += 1

    # Split back into per-block deltas
    nuu1 = len(iu1[0]); nfu1 = n1 * m1; nuu2 = len(iu2[0])
    ds_uu_1_a = np.zeros((m1, m1), dtype=int)
    for k, (i, j) in enumerate(zip(*iu1)):
        ds_uu_1_a[i, j] = ds[k]
        if i != j: ds_uu_1_a[j, i] = ds[k]
    ds_fu_1_a = ds[nuu1 : nuu1+nfu1].reshape(n1, m1)
    ds_uu_2_a = np.zeros((m2, m2), dtype=int)
    for k, (i, j) in enumerate(zip(*iu2)):
        ds_uu_2_a[i, j] = ds[nuu1 + nfu1 + k]
        if i != j: ds_uu_2_a[j, i] = ds[nuu1 + nfu1 + k]
    ds_fu_2_a = ds[nuu1 + nfu1 + nuu2:].reshape(n2, m2)

    K_uu_1_add, K_fu_1_add, _ = sample_entries(K_uu_1_true, K_fu_1_true,
                                                  ds_uu_1_a, ds_fu_1_a, rng)
    K_uu_2_add, K_fu_2_add, _ = sample_entries(K_uu_2_true, K_fu_2_true,
                                                  ds_uu_2_a, ds_fu_2_a, rng)

    # Combine: weighted average
    def blend(K_old, ds_old, K_new, ds_new):
        total = ds_old + ds_new
        out = K_old.copy()
        msk = total > 0
        out[msk] = (K_old[msk]*ds_old[msk] + K_new[msk]*ds_new[msk]) / total[msk]
        return out

    K_uu_1_new = blend(K_uu_1_h, ds_uu_1, K_uu_1_add, ds_uu_1_a)
    np.fill_diagonal(K_uu_1_new, 1.0)
    K_fu_1_new = blend(K_fu_1_h, ds_fu_1, K_fu_1_add, ds_fu_1_a)
    K_uu_2_new = blend(K_uu_2_h, ds_uu_2, K_uu_2_add, ds_uu_2_a)
    np.fill_diagonal(K_uu_2_new, 1.0)
    K_fu_2_new = blend(K_fu_2_h, ds_fu_2, K_fu_2_add, ds_fu_2_a)
    return K_uu_1_new, K_fu_1_new, K_uu_2_new, K_fu_2_new


def run_one(seed, B, n_train=200, m1=25, m2=25, sigma_h=0.5, sigma_n=0.1):
    Xtr, Xte, ytr, yte = make_data_dgp(
        n_train=n_train, n_test=80, sigma_n=sigma_n, seed=seed)
    rng = np.random.default_rng(seed)
    Z1 = make_inducing(Xtr, m1, rng)
    # Initial inducing for layer 2 (in h-space); use first-layer mean predictions
    K_uu_1 = rbf_kernel(Z1, Z1, gamma=5.0)
    K_fu_1 = rbf_kernel(Xtr, Z1, gamma=5.0)
    K_te_u_1 = rbf_kernel(Xte, Z1, gamma=5.0)
    h_tr_oracle = sgpr_predict(K_fu_1, K_uu_1, K_fu_1, ytr, sigma_h, jitter=1e-3)
    Z2_idx = rng.choice(n_train, m2, replace=False)
    Z2_in_h = h_tr_oracle[Z2_idx]
    h_te_oracle = sgpr_predict(K_te_u_1, K_uu_1, K_fu_1, ytr, sigma_h, jitter=1e-3)
    K_uu_2 = rbf_kernel(Z2_in_h.reshape(-1, 1), Z2_in_h.reshape(-1, 1), gamma=2.0)
    K_fu_2 = rbf_kernel(h_tr_oracle.reshape(-1, 1), Z2_in_h.reshape(-1, 1), gamma=2.0)
    K_te_u_2 = rbf_kernel(h_te_oracle.reshape(-1, 1), Z2_in_h.reshape(-1, 1), gamma=2.0)

    out = {}
    out["oracle"] = dgp_test_rmse(K_uu_1, K_fu_1, K_te_u_1, ytr,
                                     K_uu_2, K_fu_2, K_te_u_2, yte, sigma_h, sigma_n)

    rng_u = np.random.default_rng(seed * 1_000_003 + B + 1)
    K_uu_1_u, K_fu_1_u, K_uu_2_u, K_fu_2_u = alloc_uniform_dgp(
        K_uu_1, K_fu_1, K_uu_2, K_fu_2, B, rng_u)
    out["uniform"] = dgp_test_rmse(K_uu_1_u, K_fu_1_u, K_te_u_1, ytr,
                                       K_uu_2_u, K_fu_2_u, K_te_u_2, yte, sigma_h, sigma_n)

    rng_a = np.random.default_rng(seed * 1_000_003 + B + 2)
    K_uu_1_a, K_fu_1_a, K_uu_2_a, K_fu_2_a = alloc_aqka_dgp(
        K_uu_1, K_fu_1, K_uu_2, K_fu_2, ytr, B, rng_a, sigma_h, sigma_n)
    out["aqka_dgp"] = dgp_test_rmse(K_uu_1_a, K_fu_1_a, K_te_u_1, ytr,
                                        K_uu_2_a, K_fu_2_a, K_te_u_2, yte, sigma_h, sigma_n)
    return out


def main():
    seeds = list(range(6))
    n_train, m1, m2 = 200, 25, 25
    n_entries = (m1*(m1+1)//2 + n_train*m1) + (m2*(m2+1)//2 + n_train*m2)
    budgets = [10 * n_entries, 50 * n_entries, 200 * n_entries, 1000 * n_entries]
    methods = ["uniform", "aqka_dgp"]

    t0 = time.time()
    res = {m: np.zeros((len(seeds), len(budgets))) for m in methods}
    oracle = []
    for si, s in enumerate(seeds):
        for bi, B in enumerate(budgets):
            r = run_one(s, B, n_train=n_train, m1=m1, m2=m2)
            for m in methods:
                res[m][si, bi] = r[m]
            if bi == 0: oracle.append(r["oracle"])
        print(f"seed {s} done ({time.time()-t0:.0f}s) oracle={oracle[-1]:.3f}")

    oracle_mean = float(np.mean(oracle))
    print(f"\n=== 2-layer DGP/DSVI RMSE (n={n_train}, m1={m1}, m2={m2}, "
          f"{n_entries} entries, 6 seeds, oracle={oracle_mean:.3f}) ===")
    print(f"{'B':>12s}  shots/entry  " + " ".join(f"{m:>14s}" for m in methods))
    for bi, B in enumerate(budgets):
        cells = [f"{res[m][:,bi].mean():.3f}±{res[m][:,bi].std()/np.sqrt(len(seeds)):.3f}"
                 for m in methods]
        spe = B / n_entries
        print(f"{B:>12d}  {spe:>10.0f}   " + " ".join(f"{c:>14s}" for c in cells))

    plt.rcParams.update({"font.size": 13})
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"uniform":"tab:blue","aqka_dgp":"tab:red"}
    labels = {"uniform":"uniform","aqka_dgp":"AQKA-DGP (2-layer)"}
    ax.axhline(oracle_mean, color="k", ls="--", alpha=0.5,
               label=f"oracle ({oracle_mean:.3f})")
    for m in methods:
        mu = res[m].mean(0); se = res[m].std(0)/np.sqrt(len(seeds))
        ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                    lw=2, ms=8, capsize=4, label=labels[m])
    ax.set_xscale("log")
    ax.set_xlabel(r"total shot budget $B$")
    ax.set_ylabel("test RMSE")
    ax.set_title(rf"AQKA-DGP (2-layer DSVI) ($n_{{tr}}={n_train}, m_1=m_2={m1}$, 6 seeds)")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=11, loc="best")
    fig.tight_layout()
    fig.savefig("phase0_gp_dgp.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp_dgp.npz", budgets=budgets,
             oracle=oracle_mean, **{m: res[m] for m in methods})
    print("saved phase0_gp_dgp.{png,npz}")


if __name__ == "__main__":
    main()
