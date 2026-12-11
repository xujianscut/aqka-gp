"""Two-round multi-round baseline (critique #10): does re-estimating
sensitivity mid-run help?

Protocol at fixed budget B:
  Stage 1: 50% floor (uniform)
  Stage 2: 25% budget by sensitivity computed from Stage-1 K_hat
  Stage 3: recompute sensitivity from updated K_hat
  Stage 4: 25% budget by second sensitivity

Baseline (one-round headline):
  50% floor + 10% random warm-up + 40% top-up (current headline)

Two-round variant (this script):
  50% floor + 25% s1-topup + 25% s2-topup (no warm-up random phase,
  because the s1 stage acts as its own warm-up for the s2 sensitivity)

All at B=1e6, 10 seeds, 5 settings. If two-round consistently beats
headline, active re-estimation is worth the complexity.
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


def alloc_tworound(K_true, y, B, rng, sigma_n, floor_frac=0.5, s1_frac=0.25):
    """Two-round: 50% floor + 25% s1-topup + 25% s2-topup."""
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)
    est = KernelEstimator(K_true, rng)

    # Stage 1: 50% floor uniformly
    B_floor = int(floor_frac * B)
    per = max(1, B_floor // n_p)
    est.add_pair_shots(pairs, [per] * n_p)
    B_rem = B - est.total_used()
    if B_rem <= 0:
        return est

    # Stage 2: 25% by first sensitivity from Stage-1 K_hat
    K_hat1 = est.Khat()
    sens1 = acquisition_gp_alpha(K_hat1, y, sigma_n)
    var1 = np.clip(K_hat1 * (1 - K_hat1), 1e-6, None)
    w1 = np.sqrt((sens1 ** 2) * var1 + 1e-12)
    w1_arr = np.array([w1[i, j] for (i, j) in pairs])
    if w1_arr.sum() < 1e-12:
        w1_arr = np.ones_like(w1_arr)
    B1 = int(s1_frac * B)
    target1 = (B1 / w1_arr.sum()) * w1_arr
    d1 = np.floor(target1).astype(int)
    leftover = B1 - int(d1.sum())
    if leftover > 0:
        idx = np.argsort(-w1_arr)[:leftover]
        d1[idx] += 1
    est.add_pair_shots(pairs, d1.tolist())
    B_rem = B - est.total_used()
    if B_rem <= 0:
        return est

    # Stage 3+4: recompute sensitivity, distribute remainder by second sensitivity
    K_hat2 = est.Khat()
    sens2 = acquisition_gp_alpha(K_hat2, y, sigma_n)
    var2 = np.clip(K_hat2 * (1 - K_hat2), 1e-6, None)
    w2 = np.sqrt((sens2 ** 2) * var2 + 1e-12)
    w2_arr = np.array([w2[i, j] for (i, j) in pairs])
    if w2_arr.sum() < 1e-12:
        w2_arr = np.ones_like(w2_arr)
    target2 = (B_rem / w2_arr.sum()) * w2_arr
    d2 = np.floor(target2).astype(int)
    leftover = B_rem - int(d2.sum())
    if leftover > 0:
        idx = np.argsort(-w2_arr)[:leftover]
        d2[idx] += 1
    est.add_pair_shots(pairs, d2.tolist())
    return est


def run_seed(K_tr, K_te, ytr, yte, B, sigma_n, seed):
    n_train = K_tr.shape[0]
    out = {}
    # baseline: headline (one-round, warm-up + floor + top-up)
    rng = np.random.default_rng(seed * 1_000_003 + 1)
    est = alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n)
    out["headline_oneround"] = gp_test_rmse(psd_project(est.Khat()), K_te, ytr, yte, sigma_n,
                                             _shot_jitter(est, n_train))
    # two-round: 50% floor + 25% s1 + 25% s2
    rng = np.random.default_rng(seed * 1_000_003 + 2)
    est = alloc_tworound(K_tr, ytr, B, rng, sigma_n)
    out["tworound"] = gp_test_rmse(psd_project(est.Khat()), K_te, ytr, yte, sigma_n,
                                    _shot_jitter(est, n_train))
    # uniform reference
    rng = np.random.default_rng(seed * 1_000_003 + 3)
    est_u = alloc_uniform(K_tr, B, rng)
    out["uniform"] = gp_test_rmse(psd_project(est_u.Khat()), K_te, ytr, yte, sigma_n,
                                   _shot_jitter(est_u, n_train))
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
        rows = {k: [] for k in ["uniform", "headline_oneround", "tworound"]}
        for s in seeds:
            r = run_synth(s, B) if setting == "synth_dense" else run_uci(setting, s, B)
            for k in rows: rows[k].append(r[k])
        all_res[setting] = {k: list(map(float, v)) for k, v in rows.items()}
        u_arr = np.array(rows["uniform"])
        h_arr = np.array(rows["headline_oneround"])
        t_arr = np.array(rows["tworound"])
        _, p_hu = stats.ttest_rel(h_arr, u_arr)
        _, p_tu = stats.ttest_rel(t_arr, u_arr)
        _, p_th = stats.ttest_rel(t_arr, h_arr)
        print(f"  uniform           : {u_arr.mean():.3f}", flush=True)
        print(f"  headline_oneround : {h_arr.mean():.3f}  gain vs u={100*(h_arr.mean()-u_arr.mean())/u_arr.mean():+.1f}% p={p_hu:.3f}", flush=True)
        print(f"  tworound          : {t_arr.mean():.3f}  gain vs u={100*(t_arr.mean()-u_arr.mean())/u_arr.mean():+.1f}% p={p_tu:.3f}", flush=True)
        print(f"  tworound vs headline: gain={100*(t_arr.mean()-h_arr.mean())/h_arr.mean():+.1f}% p={p_th:.3f}", flush=True)
        print(f"[{setting}] {time.time()-t1:.0f}s")
    with open("phase0_gp_tworound.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nsaved. total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
