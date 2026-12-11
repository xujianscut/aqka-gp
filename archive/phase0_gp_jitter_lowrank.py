"""Two things (critiques 3 + 4):

(A) Jitter variants: report BOTH j_thy = sqrt(n * K(1-K)/s) and j_code = sqrt(n)*K(1-K)/s
    and no-jitter (baseline) to check that the ranking is robust.

(B) Low-rank / PSD-aware kernel estimator baseline: estimate raw K_hat as before,
    then apply low-rank truncation to top-k eigenvalues (k = 10, 30) INSIDE the
    posterior pipeline (with PSD-aware regularization), as an alternative to
    naive clip/nearest-PSD.

For each of dense-synth + 4 UCI (10 seeds, B=1e6):
  arms x {jitter variants} x {PSD variants} table.
"""
import time, warnings, json
warnings.filterwarnings("ignore")
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler

from phase0 import (
    alloc_uniform, all_pairs, KernelEstimator,
    psd_project, rbf_kernel,
)
from phase0_gp import (
    make_data_gp, acquisition_gp_alpha,
    alloc_aqka_gp, _shot_jitter,
)
from phase0_gp_baselines_v2 import load_uci, median_heuristic_gamma


# ---- jitter variants ----

def jitter_thy(est, n):
    """j_thy = sqrt(n * mean(K(1-K)/s))"""
    K = est.Khat()
    s = np.maximum(est.total, 1)
    var = K * (1 - K) / s
    return float(np.sqrt(n * np.mean(var)))

def jitter_code(est, n):
    """j_code = sqrt(n) * mean(K(1-K)/s)  (current code)"""
    return _shot_jitter(est, n)

def jitter_none(est, n):
    return 0.0


# ---- low-rank PSD-aware projection ----

def project_lowrank(K, rank_k):
    """Symmetrize, then keep top-k eigenvalues (nonneg part only), zero others."""
    K = 0.5 * (K + K.T)
    w, V = np.linalg.eigh(K)  # ascending
    w_pos = np.maximum(w, 0)
    idx = np.argsort(-w_pos)
    keep = idx[:rank_k]
    W = np.zeros_like(w)
    W[keep] = w_pos[keep]
    return V @ np.diag(W) @ V.T


def gp_predict(K_regularized, K_te_train, ytr, sigma_n, jit):
    n = K_regularized.shape[0]
    A = K_regularized + (sigma_n ** 2 + jit) * np.eye(n)
    L = np.linalg.cholesky(A + 1e-8 * np.eye(n))
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, ytr))
    return K_te_train @ alpha


def evaluate(K_raw, K_te, ytr, yte, sigma_n, jit_fn, est, n, psd_mode):
    """psd_mode: 'clip' | 'lowrank10' | 'lowrank30' | 'nearest'"""
    if psd_mode == "clip":
        K = psd_project(K_raw, eps=1e-6)
    elif psd_mode == "nearest":
        K = psd_project(K_raw, eps=0.0)
    elif psd_mode == "lowrank10":
        K = project_lowrank(K_raw, 10)
    elif psd_mode == "lowrank30":
        K = project_lowrank(K_raw, 30)
    else:
        raise ValueError(psd_mode)
    jit = jit_fn(est, n)
    try:
        mu = gp_predict(K, K_te, ytr, sigma_n, jit)
    except np.linalg.LinAlgError:
        return float("nan")
    return float(np.sqrt(np.mean((yte - mu) ** 2)))


def run_seed(K_tr, K_te, ytr, yte, B, sigma_n, seed):
    n = K_tr.shape[0]
    out = {}
    for arm in ["uniform", "gp_alpha"]:
        rng = np.random.default_rng(seed * 1_000_003 + B + hash(arm) % 991)
        if arm == "uniform":
            est = alloc_uniform(K_tr, B, rng)
        else:
            est = alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n)
        K_raw = est.Khat()
        out[arm] = {}
        for jname, jfn in [("thy", jitter_thy), ("code", jitter_code), ("none", jitter_none)]:
            for psd_mode in ["clip", "nearest", "lowrank10", "lowrank30"]:
                out[arm][f"{psd_mode}_{jname}"] = evaluate(
                    K_raw, K_te, ytr, yte, sigma_n, jfn, est, n, psd_mode)
    return out


def run_synth(seed, B, sigma_n=0.3):
    Xtr, Xte, ytr, yte, K_tr, K_te = make_data_gp(
        n_train=200, n_test=80, d=6, gamma=0.1, sigma_n=sigma_n, seed=seed)
    return run_seed(K_tr, K_te, ytr, yte, B, sigma_n, seed)


def run_uci(name, seed, B, sigma_n=0.3):
    X_all, y_all = load_uci(name)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X_all.shape[0])[:300]
    Xtr, Xte = X_all[idx[:200]], X_all[idx[200:300]]
    ytr, yte = y_all[idx[:200]], y_all[idx[200:300]]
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
        per = []
        for s in seeds:
            r = run_synth(s, B) if setting == "synth_dense" else run_uci(setting, s, B)
            per.append(r)
        all_res[setting] = per
        # Print: gp_alpha vs uniform gap under each (psd_mode, jitter) combo
        combos = list(per[0]["uniform"].keys())
        for c in combos:
            u = np.array([p["uniform"][c] for p in per])
            a = np.array([p["gp_alpha"][c] for p in per])
            _, pval = stats.ttest_rel(a, u)
            print(f"  {c:>18s}: uniform={np.nanmean(u):.3f}  aqka={np.nanmean(a):.3f}  gain={100*(np.nanmean(a)-np.nanmean(u))/np.nanmean(u):+.1f}%  p={pval:.3f}", flush=True)
        print(f"[{setting}] {time.time()-t1:.0f}s")
    with open("phase0_gp_jitter_lowrank.json", "w") as f:
        # convert to plain lists
        clean = {}
        for k, per in all_res.items():
            clean[k] = [{arm: {kk: (vv if not (isinstance(vv, float) and np.isnan(vv)) else None) for kk, vv in per_s[arm].items()} for arm in ["uniform","gp_alpha"]} for per_s in per]
        json.dump(clean, f, indent=2)
    print(f"\nsaved. total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
