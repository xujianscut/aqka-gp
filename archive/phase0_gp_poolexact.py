"""Pool-exact sensitivity (critique #6): does the exact predictive-MSE
Neyman weight with M_hat = (1/m) sum k_t k_t^T (from unlabeled test-input
pool) beat the rank-1 M=yy^T surrogate?

Three sensitivity variants at B=1e6, 10 seeds, 5 settings:
  rank1_label:      |alpha_i alpha_j|                (current headline)
  pool_exact:       exact c_ij with M_hat from pool  (Prop 4 with M!=yy^T)
  marginal_grad:    |[A^-1]_ij - alpha_i alpha_j|    (NLL gradient)

All use the SAME warm-up + floor + top-up pipeline as headline for fair
comparison. Uses noisy warm-up alpha_hat for rank1_label + marginal_grad
(matches headline); uses noisy warm-up A_hat + test-pool M_hat for pool_exact.
"""
import time, warnings, json
warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler

from phase0 import (
    alloc_uniform, all_pairs, KernelEstimator, psd_project, rbf_kernel,
)
from phase0_gp import (
    make_data_gp, acquisition_gp_alpha,
    alloc_aqka_gp, gp_test_rmse, _shot_jitter,
)
from phase0_gp_baselines_v2 import load_uci, median_heuristic_gamma


def acquisition_pool_exact(K_te_over_tr):
    """Return a sens_fn using pool-based M_hat from test-train kernel rows.

    K_te_over_tr : (m, n) test-train kernel (oracle from statevector / kernel
                   function; not shot-noisy since Appendix~B says k_* budget
                   is not counted in B).
    """
    m = K_te_over_tr.shape[0]
    M = (K_te_over_tr.T @ K_te_over_tr) / m  # (n, n)
    def _fn(K_hat, y, sigma_n):
        n = K_hat.shape[0]
        A = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
        alpha = np.linalg.solve(A, y)
        # exact c_ij^2 = alpha_i^2 B_jj + alpha_j^2 B_ii + 2 alpha_i alpha_j B_ij
        B = np.linalg.solve(A, np.linalg.solve(A, M).T).T  # A^-1 M A^-1
        # numerically safer form
        Ainv_M = np.linalg.solve(A, M)
        B = np.linalg.solve(A.T, Ainv_M.T).T
        diag_B = np.diag(B)
        # c_ij for i != j
        c = np.sqrt(np.maximum(
            np.outer(alpha ** 2, diag_B) + np.outer(diag_B, alpha ** 2)
            + 2 * np.outer(alpha, alpha) * B, 1e-12))
        return c
    return _fn


def acquisition_marg_grad(K_hat, y, sigma_n):
    n = K_hat.shape[0]
    A = psd_project(K_hat) + sigma_n ** 2 * np.eye(n)
    A_inv = np.linalg.inv(A)
    alpha = A_inv @ y
    return np.abs(A_inv - np.outer(alpha, alpha))


def run_seed(K_tr, K_te, ytr, yte, B, sigma_n, seed):
    n_train = K_tr.shape[0]
    out = {}
    variants = {
        "rank1_label":   lambda: alloc_aqka_gp(K_tr, ytr, B,
            np.random.default_rng(seed * 1_000_003 + 1), acquisition_gp_alpha, sigma_n),
        "pool_exact":    lambda: alloc_aqka_gp(K_tr, ytr, B,
            np.random.default_rng(seed * 1_000_003 + 2), acquisition_pool_exact(K_te), sigma_n),
        "marginal_grad": lambda: alloc_aqka_gp(K_tr, ytr, B,
            np.random.default_rng(seed * 1_000_003 + 3), acquisition_marg_grad, sigma_n),
    }
    rng_u = np.random.default_rng(seed * 1_000_003)
    est_u = alloc_uniform(K_tr, B, rng_u)
    out["uniform"] = gp_test_rmse(psd_project(est_u.Khat()), K_te, ytr, yte, sigma_n,
                                    _shot_jitter(est_u, n_train))
    for name, fn in variants.items():
        est = fn()
        out[name] = gp_test_rmse(psd_project(est.Khat()), K_te, ytr, yte, sigma_n,
                                  _shot_jitter(est, n_train))
    return out


def run_synth(seed, B, sigma_n=0.3, n_train=200, n_test=80):
    Xtr, Xte, ytr, yte, K_tr, K_te = make_data_gp(
        n_train=n_train, n_test=n_test, d=6, gamma=0.1, sigma_n=sigma_n, seed=seed)
    return run_seed(K_tr, K_te, ytr, yte, B, sigma_n, seed)


def run_uci(name, seed, B, sigma_n=0.3, n_train=200, n_test=100):
    X_all, y_all = load_uci(name)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X_all.shape[0])[: n_train + n_test]
    Xtr, Xte = X_all[idx[:n_train]], X_all[idx[n_train:n_train + n_test]]
    ytr, yte = y_all[idx[:n_train]], y_all[idx[n_train:n_train + n_test]]
    sx = StandardScaler().fit(Xtr); Xtr, Xte = sx.transform(Xtr), sx.transform(Xte)
    sy = StandardScaler().fit(ytr.reshape(-1,1))
    ytr = sy.transform(ytr.reshape(-1,1)).ravel()
    yte = sy.transform(yte.reshape(-1,1)).ravel()
    gamma = median_heuristic_gamma(np.vstack([Xtr, Xte]))
    K_tr = rbf_kernel(Xtr, Xtr, gamma)
    K_te = rbf_kernel(Xte, Xtr, gamma)
    return run_seed(K_tr, K_te, ytr, yte, B, sigma_n, seed)


def main():
    seeds = list(range(10))
    B = 1_000_000
    settings = ["synth_dense", "energy", "concrete", "kin8nm", "california"]
    all_res = {}
    t0 = time.time()
    for setting in settings:
        t1 = time.time()
        print(f"\n===== {setting} =====", flush=True)
        rows = {k: [] for k in ["uniform", "rank1_label", "pool_exact", "marginal_grad"]}
        for s in seeds:
            r = run_synth(s, B) if setting == "synth_dense" else run_uci(setting, s, B)
            for k in rows: rows[k].append(r[k])
        all_res[setting] = {k: list(map(float, v)) for k, v in rows.items()}
        u_arr = np.array(rows["uniform"])
        for k in rows:
            arr = np.array(rows[k])
            _, p = stats.ttest_rel(arr, u_arr)
            print(f"  {k:>14s}: {arr.mean():.3f} +/- {arr.std()/np.sqrt(len(arr)):.3f}  gain={100*(arr.mean()-u_arr.mean())/u_arr.mean():+.1f}%  p={p:.3f}", flush=True)
        print(f"[{setting}] {time.time()-t1:.0f}s")
    with open("phase0_gp_poolexact.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nsaved. total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
