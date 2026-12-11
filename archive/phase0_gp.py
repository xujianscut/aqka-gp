"""
AQKA extension to Gaussian Process regression.

For GP regression with noisy kernel entries K_ij ~ Bernoulli(K_ij^true)/sample,
we want to allocate shots to minimize either:
  (a) negative log marginal likelihood (hyperparameter learning), or
  (b) predictive NLL on test (held-out predictive quality).

Closed-form gradients:
  alpha = (K + sigma_n^2 I)^{-1} y
  Ainv  = (K + sigma_n^2 I)^{-1}
  dNML/dK_ij = (1/2) Ainv_ij - (1/2) alpha_i alpha_j      (symmetric in i,j)

This is structurally identical to acquisition_krr_grad: rank-1 outer minus inverse.
Plug it into alloc_target_optimal with sensitivity_fn = acquisition_gp_marg_grad.

Metric: test NLL of GP posterior predictive (continuous y).
"""
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase0 import (
    psd_project, all_pairs, KernelEstimator,
    alloc_uniform, alloc_random, alloc_target_optimal,
    rbf_kernel,
)


# ---------- data: continuous-target GP regression ----------

def make_data_gp(n_train=150, n_test=80, d=6, gamma=0.1, sigma_n=0.1, seed=0):
    """Draw a function from a GP(0, K_rbf(gamma)) prior, observe y = f + eps.
    Homogeneous: all training points equally informative."""
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_test
    X = rng.standard_normal((n_tot, d))
    K = rbf_kernel(X, X, gamma)
    K_jit = K + 1e-6 * np.eye(n_tot)
    L = np.linalg.cholesky(K_jit)
    f = L @ rng.standard_normal(n_tot)
    y = f + sigma_n * rng.standard_normal(n_tot)

    Xtr, Xte = X[:n_train], X[n_train:]
    ytr, yte = y[:n_train], y[n_train:]
    K_tr = rbf_kernel(Xtr, Xtr, gamma)
    K_te = rbf_kernel(Xte, Xtr, gamma)
    return Xtr, Xte, ytr, yte, K_tr, K_te


def make_data_gp_sparse(n_train=150, n_test=80, d=6, n_anchors=10,
                         gamma=0.1, sigma_n=0.1, seed=0):
    """Planted-sparse GP regression: y is generated from m_anchor << n random
    anchor points with c_planted ~ N(0,I) at anchors, zero elsewhere.
        f(x) = sum_{i in anchors} c_i K(x, x_i)
        y    = f + sigma_n eps
    True alpha for GP posterior is concentrated near c_planted, so |alpha_i alpha_j|
    is highly heterogeneous and AQKA has structure to exploit. Direct GP
    analogue of make_data_sparse in phase0_sparse.py."""
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_train + n_test, d))
    X = StandardScaler().fit_transform(X)
    Xtr, Xte = X[:n_train], X[n_train:]

    anchor_idx = rng.choice(n_train, size=n_anchors, replace=False)
    c_planted = np.zeros(n_train)
    c_planted[anchor_idx] = rng.standard_normal(n_anchors)

    K_tr = rbf_kernel(Xtr, Xtr, gamma)
    K_te = rbf_kernel(Xte, Xtr, gamma)

    f_tr = K_tr @ c_planted
    f_te = K_te @ c_planted
    ytr = f_tr + sigma_n * rng.standard_normal(n_train)
    yte = f_te + sigma_n * rng.standard_normal(n_test)
    return Xtr, Xte, ytr, yte, K_tr, K_te, anchor_idx, c_planted


# ---------- GP regression utilities ----------

def gp_posterior(K_train, K_test_train, y_train, sigma_n, jitter=1e-3):
    """Return predictive mean and variance on test points.
    `jitter` is a posterior-time noise floor that absorbs shot-noise in K_hat:
    treat K_hat as K_true + epsilon, inflate the diagonal so the Cholesky is
    stable even when K_hat has noisy near-zero eigenvalues.
    """
    n = K_train.shape[0]
    eff = sigma_n ** 2 + jitter
    A = psd_project(K_train, eps=1e-4) + eff * np.eye(n)
    L = np.linalg.cholesky(A)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
    mu = K_test_train @ alpha
    v = np.linalg.solve(L, K_test_train.T)
    var = 1.0 - np.sum(v ** 2, axis=0) + eff  # k(x*,x*) = 1 for RBF
    var = np.clip(var, 1e-4, None)
    return mu, var


def gp_test_nll(K_train, K_test_train, y_train, y_test, sigma_n, jitter=1e-3):
    mu, var = gp_posterior(K_train, K_test_train, y_train, sigma_n, jitter)
    return float(np.mean(0.5 * np.log(2 * np.pi * var) + (y_test - mu) ** 2 / (2 * var)))


def gp_test_rmse(K_train, K_test_train, y_train, y_test, sigma_n, jitter=1e-3):
    mu, _ = gp_posterior(K_train, K_test_train, y_train, sigma_n, jitter)
    return float(np.sqrt(np.mean((y_test - mu) ** 2)))


def _shot_jitter(est, n):
    """Effective noise inflation for posterior inference under noisy K_hat.
    Theory: var(K_hat[i,j]) ~ K(1-K)/s_ij <= 0.25/s_ij.  The eigen-perturbation
    of (K + sigma_n^2 I)^{-1} scales like sqrt(sum var(K[i,j])).  We compute
    per-entry posterior variance and use its diagonal-average as jitter, which
    is roughly sigma_n^2_eff so that Cholesky stays well-conditioned."""
    var = np.clip(est.Khat() * (1.0 - est.Khat()), 1e-8, 0.25) / np.clip(est.total, 1, None)
    var[est.total == 0] = 0.25
    # average shot-noise variance, scaled by sqrt(n) (cumulative spectral inflation)
    avg_var = float(var[np.triu_indices(n)].mean())
    return float(min(np.sqrt(n) * avg_var, 0.5))


# ---------- GP sensitivity (closed form) ----------

def acquisition_gp_alpha(K_hat, y, sigma_n):
    """GP predictive coupling: |alpha_i alpha_j|, alpha = (K + sigma_n^2 I)^{-1} y.
    Direct analogue of AQKA-KRR — measures how much pair (i,j) couples y into
    the predictive mean K_te alpha."""
    n = K_hat.shape[0]
    A = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
    alpha = np.linalg.solve(A, y)
    return np.abs(np.outer(alpha, alpha))


def acquisition_gp_marg_grad(K_hat, y, sigma_n):
    """Negative log marginal likelihood gradient: (1/2)|Ainv - alpha alpha^T|.
    Captures information about kernel hyperparameter learning rather than
    predictive quality."""
    n = K_hat.shape[0]
    A = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
    Ainv = np.linalg.inv(A)
    alpha = Ainv @ y
    return np.abs(0.5 * Ainv - 0.5 * np.outer(alpha, alpha))


def acquisition_gp_loo(K_hat, y, sigma_n):
    """Leave-one-out style sensitivity: residual e_i = alpha_i / Ainv_ii (closed
    form for GP LOO), then sens_ij = |e_i Ainv_ij| + |e_j Ainv_ji| measures how
    much K_ij influences predictive LOO error."""
    n = K_hat.shape[0]
    A = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
    Ainv = np.linalg.inv(A)
    alpha = Ainv @ y
    diag = np.clip(np.diag(Ainv), 1e-6, None)
    e = alpha / diag                             # LOO residuals
    M = np.abs(Ainv) * np.abs(e)[:, None]        # |e_i Ainv_ij|
    return M + M.T


def _gp_sens_wrapper(fn, sigma_n):
    """Adapter so alloc_target_optimal can call sensitivity_fn(K, y, lam)."""
    return lambda K, y, lam: fn(K, y, sigma_n)


# ---------- GP-specific allocator (high uniform floor) ----------

def alloc_aqka_gp(K_true, y, B, rng, sensitivity_fn, sigma_n,
                   floor_frac=0.5, warm_frac=0.1):
    """AQKA allocator tuned for GP regression.
    Reserves `floor_frac * B` for uniform pair coverage (so every pair has
    nonzero shots and K_hat default=0.5 never contaminates predictions), then
    distributes the remaining (1-floor_frac)*B by sensitivity-weighted target
    fill in s*_ij ∝ |sens_ij| * sqrt(K(1-K)).
    """
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)

    # Step 1: warm-up via random pair sampling (cheap K estimate for sensitivity)
    B_warm = int(warm_frac * B)
    est = alloc_random(K_true, B_warm, rng)
    B_remaining = B - est.total_used()
    if B_remaining <= 0:
        return est

    # Step 2: uniform floor — each pair gets floor_frac * B / n_p shots
    B_floor = int(floor_frac * B)
    floor_per_pair = max(1, B_floor // n_p)
    ds_floor = [floor_per_pair] * n_p
    est.add_pair_shots(pairs, ds_floor)
    B_remaining = B - est.total_used()
    if B_remaining <= 0:
        return est

    # Step 3: sensitivity-weighted top-up
    K_hat = est.Khat()
    sens = sensitivity_fn(K_hat, y, sigma_n)
    var = np.clip(K_hat * (1.0 - K_hat), 1e-6, None)
    target_w = np.sqrt((sens ** 2) * var + 1e-12)

    w_arr = np.array([target_w[i, j] for (i, j) in pairs])
    if w_arr.sum() < 1e-12:
        w_arr = np.ones_like(w_arr)
    target_s = (B_remaining / w_arr.sum()) * w_arr
    delta_int = np.floor(target_s).astype(int)
    leftover = B_remaining - int(delta_int.sum())
    if leftover > 0:
        idx = np.argsort(-w_arr)[:leftover]
        delta_int[idx] += 1
    est.add_pair_shots(pairs, delta_int.tolist())
    return est


# ---------- experiment ----------

def run_one_seed(seed, budgets, n_train=150, n_test=80, d=6,
                 gamma=0.1, sigma_n=0.1, sparse=False, n_anchors=10):
    if sparse:
        Xtr, Xte, ytr, yte, K_tr, K_te, _, _ = make_data_gp_sparse(
            n_train=n_train, n_test=n_test, d=d, n_anchors=n_anchors,
            gamma=gamma, sigma_n=sigma_n, seed=seed)
    else:
        Xtr, Xte, ytr, yte, K_tr, K_te = make_data_gp(
            n_train=n_train, n_test=n_test, d=d, gamma=gamma,
            sigma_n=sigma_n, seed=seed)

    nll_oracle = gp_test_nll(K_tr, K_te, ytr, yte, sigma_n)
    rmse_oracle = gp_test_rmse(K_tr, K_te, ytr, yte, sigma_n)

    methods = {
        "uniform":     lambda B, rng: alloc_uniform(K_tr, B, rng),
        "random":      lambda B, rng: alloc_random(K_tr, B, rng),
        "gp_alpha":    lambda B, rng: alloc_aqka_gp(
            K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n),
        "gp_loo":      lambda B, rng: alloc_aqka_gp(
            K_tr, ytr, B, rng, acquisition_gp_loo, sigma_n),
        "gp_marg":     lambda B, rng: alloc_aqka_gp(
            K_tr, ytr, B, rng, acquisition_gp_marg_grad, sigma_n),
    }

    out = {"oracle_nll": nll_oracle, "oracle_rmse": rmse_oracle,
           **{m: {"nll": [], "rmse": []} for m in methods}}
    for B in budgets:
        for m, fn in methods.items():
            rng = np.random.default_rng(seed * 1_000_003 + B * 17 + abs(hash(m)) % 991)
            est = fn(B, rng)
            K_hat = psd_project(est.Khat())
            jit = _shot_jitter(est, K_tr.shape[0])
            out[m]["nll"].append(gp_test_nll(K_hat, K_te, ytr, yte, sigma_n, jit))
            out[m]["rmse"].append(gp_test_rmse(K_hat, K_te, ytr, yte, sigma_n, jit))
    return out


def main():
    n_train = 80
    seeds = list(range(5))
    budgets = [50_000, 200_000, 1_000_000, 5_000_000]

    t0 = time.time()
    all_res = []
    for s in seeds:
        all_res.append(run_one_seed(s, budgets, n_train=n_train, sigma_n=0.3,
                                     sparse=True, n_anchors=10))
        print(f"[seed {s}] done, oracle NLL={all_res[-1]['oracle_nll']:.3f}, "
              f"RMSE={all_res[-1]['oracle_rmse']:.3f}")
    print(f"\ntotal time: {time.time() - t0:.1f}s")

    methods = ["uniform", "random", "gp_alpha", "gp_loo", "gp_marg"]
    nll = {m: np.array([r[m]["nll"] for r in all_res]) for m in methods}
    rmse = {m: np.array([r[m]["rmse"] for r in all_res]) for m in methods}
    oracle_nll = np.mean([r["oracle_nll"] for r in all_res])
    oracle_rmse = np.mean([r["oracle_rmse"] for r in all_res])

    print(f"\n=== test NLL (lower better), oracle={oracle_nll:.3f} ===")
    header = " ".join(f"{m:>17s}" for m in methods)
    print(f"{'B':>9s}  {header}")
    for i, B in enumerate(budgets):
        cells = []
        for m in methods:
            mu = nll[m][:, i].mean()
            se = nll[m][:, i].std() / np.sqrt(nll[m].shape[0])
            cells.append(f"{mu:.3f}±{se:.2f}")
        print(f"{B:>9d}  " + " ".join(f"{c:>17s}" for c in cells))

    print(f"\n=== test RMSE (lower better), oracle={oracle_rmse:.3f} ===")
    print(f"{'B':>9s}  {header}")
    for i, B in enumerate(budgets):
        cells = []
        for m in methods:
            mu = rmse[m][:, i].mean()
            se = rmse[m][:, i].std() / np.sqrt(rmse[m].shape[0])
            cells.append(f"{mu:.3f}±{se:.2f}")
        print(f"{B:>9d}  " + " ".join(f"{c:>17s}" for c in cells))

    # plot: NLL gap to oracle vs budget
    plt.rcParams.update({"font.size": 13})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"uniform": "tab:blue", "random": "tab:orange",
              "gp_alpha": "tab:red", "gp_loo": "tab:purple",
              "gp_marg": "tab:brown"}
    labels = {"uniform": "uniform", "random": "random pair",
              "gp_alpha": "AQKA-GP $|\\alpha_i\\alpha_j|$",
              "gp_loo": "AQKA-GP LOO-residual",
              "gp_marg": "AQKA-GP marg-lik grad"}
    for ax, arrs, name in [(axes[0], nll, "test NLL"),
                            (axes[1], rmse, "test RMSE")]:
        oracle_val = oracle_nll if name == "test NLL" else oracle_rmse
        ax.axhline(oracle_val, color="k", ls="--", alpha=0.5,
                   label=f"oracle ({oracle_val:.3f})")
        for m in methods:
            a = arrs[m]
            mu = a.mean(0); se = a.std(0) / np.sqrt(a.shape[0])
            ax.errorbar(budgets, mu, yerr=se, fmt="-o", color=colors[m],
                        lw=2, ms=6, capsize=4, label=labels[m])
        ax.set_xscale("log")
        ax.set_xlabel("total shot budget $B$")
        ax.set_ylabel(name)
        ax.set_title(f"AQKA-GP, n={n_train}, 5 seeds — {name}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("phase0_gp.png", dpi=120, bbox_inches="tight")
    np.savez("phase0_gp.npz", budgets=budgets,
             oracle_nll=oracle_nll, oracle_rmse=oracle_rmse,
             **{f"{m}_nll": nll[m] for m in methods},
             **{f"{m}_rmse": rmse[m] for m in methods})
    print("\nsaved phase0_gp.png and phase0_gp.npz")


if __name__ == "__main__":
    main()
