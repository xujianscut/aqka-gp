"""Extra baselines to isolate 'AQKA sensitivity vs any non-uniform allocation'.

For each of dense-synth (Result 1) and 4 UCI datasets (Result 2), at
B=1e6 (sweet-spot budget), compare:
  uniform
  random_pair
  bernoulli_var_only  : s_ij prop sqrt(K(1-K))    (isolates variance term)
  ridge_leverage      : s_ij prop leverage_i+leverage_j (label-free)
  exact_predictive    : s_ij prop sqrt(K(1-K)) * c_ij  (exact rank-1)
  gp_alpha            : AQKA headline
The point is to answer 'does AQKA-alpha beat ANY reasonable non-uniform
allocation, or just uniform / random?'
"""
import time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml, fetch_california_housing

from phase0 import (
    alloc_uniform, alloc_random, all_pairs, KernelEstimator,
    psd_project, rbf_kernel,
)
from phase0_gp import (
    make_data_gp, acquisition_gp_alpha,
    alloc_aqka_gp, gp_test_rmse, _shot_jitter,
)


# ---------- new baselines ----------

def alloc_neyman_general(K_true, y, B, rng, sens_field, sigma_n=0.3,
                          floor_frac=0.5, warm_frac=0.1):
    """Neyman-style allocation given a precomputed sens field (n x n).
    Same 2-stage structure as alloc_aqka_gp for fair comparison."""
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)
    est = KernelEstimator(K_true, rng)

    B_first = int((floor_frac + warm_frac) * B)
    per = max(1, B_first // n_p)
    est.add_pair_shots(pairs, [per] * n_p)
    B_rem = B - est.total_used()
    if B_rem <= 0:
        return est

    var = np.clip(K_true * (1 - K_true), 1e-6, None)  # oracle for tuning
    w = sens_field * np.sqrt(var)
    w_arr = np.array([w[i, j] for (i, j) in pairs])
    if w_arr.sum() < 1e-12:
        w_arr = np.ones_like(w_arr)
    target = (B_rem / w_arr.sum()) * w_arr
    di = np.floor(target).astype(int)
    leftover = B_rem - int(di.sum())
    if leftover > 0:
        idx = np.argsort(-w_arr)[:leftover]
        di[idx] += 1
    est.add_pair_shots(pairs, di.tolist())
    return est


def bernoulli_var_only(K_true, y, B, rng, sigma_n=0.3):
    """s_ij prop sqrt(K(1-K))  (variance-only, no gradient)."""
    n = K_true.shape[0]
    sens = np.ones((n, n))  # sens field = constant; Neyman becomes sqrt(K(1-K))
    return alloc_neyman_general(K_true, y, B, rng, sens, sigma_n)


def ridge_leverage(K_true, y, B, rng, sigma_n=0.3):
    """s_ij prop lev_i + lev_j where lev_i = [K(K+sigma^2 I)^-1]_ii."""
    n = K_true.shape[0]
    A = psd_project(K_true) + sigma_n ** 2 * np.eye(n)
    H = psd_project(K_true) @ np.linalg.inv(A)
    lev = np.clip(np.diag(H), 1e-6, 1.0)
    sens = lev[:, None] + lev[None, :]
    return alloc_neyman_general(K_true, y, B, rng, sens, sigma_n)


def exact_predictive_sensitivity(K_true, y, B, rng, sigma_n=0.3):
    """Exact rank-1 sensitivity c_ij assuming M=yy^T (same as AQKA-alpha up
    to constant, but computed from the noiseless K oracle rather than warm-up).
    This isolates 'AQKA gain from the noise in the sensitivity estimate' vs
    'AQKA gain from the sensitivity formula itself'."""
    n = K_true.shape[0]
    A = psd_project(K_true) + sigma_n ** 2 * np.eye(n)
    alpha = np.linalg.solve(A, y)
    sens = np.abs(np.outer(alpha, alpha))
    return alloc_neyman_general(K_true, y, B, rng, sens, sigma_n)


# ---------- data ----------

def load_uci(name):
    if name == "energy":
        ds = fetch_openml("energy_efficiency", version=1, as_frame=True, parser="auto")
        X = ds.data.to_numpy(dtype=float)
        y = ds.target.to_numpy(dtype=float) if hasattr(ds.target, "to_numpy") else np.asarray(ds.target, dtype=float)
    elif name == "concrete":
        ds = fetch_openml("Concrete_Data", version=1, as_frame=True, parser="auto")
        df = ds.data
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy(dtype=float)
    elif name == "kin8nm":
        ds = fetch_openml("kin8nm", version=1, as_frame=True, parser="auto")
        df = ds.data
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy(dtype=float)
    elif name == "california":
        ds = fetch_california_housing()
        X, y = ds.data, ds.target
    else:
        raise ValueError(name)
    return X, y


def median_heuristic_gamma(X):
    n = min(500, X.shape[0])
    idx = np.random.default_rng(0).choice(X.shape[0], n, replace=False)
    Xs = X[idx]
    d2 = np.sum((Xs[:, None] - Xs[None, :]) ** 2, axis=-1)
    d2 = d2[np.triu_indices(n, 1)]
    return 1.0 / max(float(np.median(d2)), 1e-6)


def run_seed_synth(seed, B, sigma_n=0.3, n_train=200, n_test=80):
    Xtr, Xte, ytr, yte, K_tr, K_te = make_data_gp(
        n_train=n_train, n_test=n_test, d=6, gamma=0.1, sigma_n=sigma_n, seed=seed)
    return _eval_all(K_tr, K_te, ytr, yte, B, sigma_n, seed, n_train)


def run_seed_uci(name, seed, B, sigma_n=0.3, n_train=200, n_test=100):
    X_all, y_all = load_uci(name)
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
    return _eval_all(K_tr, K_te, ytr, yte, B, sigma_n, seed, n_train)


def _eval_all(K_tr, K_te, ytr, yte, B, sigma_n, seed, n_train):
    methods = {
        "uniform":     lambda rng: alloc_uniform(K_tr, B, rng),
        "random":      lambda rng: alloc_random(K_tr, B, rng),
        "bernoulli":   lambda rng: bernoulli_var_only(K_tr, ytr, B, rng, sigma_n),
        "ridge_lev":   lambda rng: ridge_leverage(K_tr, ytr, B, rng, sigma_n),
        "exact_pred":  lambda rng: exact_predictive_sensitivity(K_tr, ytr, B, rng, sigma_n),
        "gp_alpha":    lambda rng: alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n),
    }
    out = {}
    for m, fn in methods.items():
        rng = np.random.default_rng(seed * 1_000_003 + B * 17 + abs(hash(m)) % 991)
        est = fn(rng)
        K_hat = psd_project(est.Khat())
        jit = _shot_jitter(est, n_train)
        out[m] = gp_test_rmse(K_hat, K_te, ytr, yte, sigma_n, jit)
    return out


def main():
    seeds = list(range(10))
    B = 1_000_000
    methods = ["uniform", "random", "bernoulli", "ridge_lev", "exact_pred", "gp_alpha"]

    all_res = {}
    t0 = time.time()

    print(f"===== dense synth (n=200, B={B}, 10 seeds) =====")
    res = {m: [] for m in methods}
    for s in seeds:
        r = run_seed_synth(s, B)
        for m in methods: res[m].append(r[m])
        print(f"  seed {s}: " + "  ".join(f"{m}={r[m]:.3f}" for m in methods), flush=True)
    all_res["synth_dense"] = {m: np.array(res[m]) for m in methods}
    print(f"[synth_dense] {time.time()-t0:.0f}s")

    for name in ["energy", "concrete", "kin8nm", "california"]:
        t1 = time.time()
        print(f"\n===== UCI {name} (n=200, B={B}, 10 seeds) =====")
        res = {m: [] for m in methods}
        for s in seeds:
            r = run_seed_uci(name, s, B)
            for m in methods: res[m].append(r[m])
        all_res[name] = {m: np.array(res[m]) for m in methods}
        print(f"[{name}] {time.time()-t1:.0f}s")

    # Print summary
    print("\n\n===== SUMMARY (paired vs uniform, gp_alpha vs uniform, gp_alpha vs BEST-OF-baselines) =====")
    for name, per_m in all_res.items():
        u = per_m["uniform"]
        a = per_m["gp_alpha"]
        best_baseline_arr = np.min(np.stack([per_m[m] for m in ["random", "bernoulli", "ridge_lev", "exact_pred"]]), axis=0)
        _, p_vs_u = stats.ttest_rel(a, u)
        gain_vs_u = 100*(a.mean()-u.mean())/u.mean()
        _, p_vs_bl = stats.ttest_rel(a, best_baseline_arr)
        gain_vs_bl = 100*(a.mean()-best_baseline_arr.mean())/best_baseline_arr.mean()
        print(f"\n--- {name} ---")
        for m in methods:
            arr = per_m[m]
            print(f"  {m:>10s}: RMSE = {arr.mean():.3f} +/- {arr.std()/np.sqrt(len(arr)):.3f}")
        print(f"  gp_alpha vs uniform       : gain={gain_vs_u:+.1f}% p={p_vs_u:.3f}")
        print(f"  gp_alpha vs best-baseline : gain={gain_vs_bl:+.1f}% p={p_vs_bl:.3f}")

    import json
    with open("phase0_gp_baselines_v2.json", "w") as f:
        json.dump({k: {m: v.tolist() for m, v in per_m.items()} for k, per_m in all_res.items()},
                  f, indent=2)
    print("\nsaved phase0_gp_baselines_v2.json")


if __name__ == "__main__":
    main()
