"""PSD spectrum + effective rank ablation.

For each of dense-synth and 4 UCI (10 seeds, B=1e6):
  Report full eigenvalue spectrum, effective rank
  - r_eff := (sum lambda_i)^2 / sum lambda_i^2  (stable rank; uses ALL eigenvalues,
    handles signed lambdas by squaring)
  - r_eff_pos := same but on positive-eigenvalue mass only
  - fraction of |lambda_i| mass captured by top-k for k in {10, 50}
For raw K_hat (before projection), after clip projection, and after nearest-PSD.
Also compare to K_true's own spectrum as a reference (finite-sample noise inflates
negative tail).

Aims to answer: does projection dramatically change the effective rank / spectrum?
"""
import time, warnings, json
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import StandardScaler

from phase0 import alloc_uniform, psd_project, rbf_kernel
from phase0_gp import (
    make_data_gp, acquisition_gp_alpha,
    alloc_aqka_gp, _shot_jitter,
)
from phase0_gp_baselines_v2 import load_uci, median_heuristic_gamma


def spectrum_stats(K):
    """Return dict of spectral statistics."""
    K = 0.5 * (K + K.T)
    w = np.linalg.eigvalsh(K)
    w = np.sort(w)  # ascending
    n = len(w)
    total_abs = np.sum(np.abs(w))
    total_pos = np.sum(w[w > 0])
    top10 = np.sum(np.abs(w)[-10:])
    top50 = np.sum(np.abs(w)[-50:])
    r_eff_stable = (np.sum(w) ** 2) / max(np.sum(w ** 2), 1e-12)  # signed stable rank
    r_eff_pos = (total_pos ** 2) / max(np.sum(w[w > 0] ** 2), 1e-12)
    return {
        "lambda_min": float(w[0]),
        "lambda_max": float(w[-1]),
        "frac_neg": float(np.mean(w < 0)),
        "sum_abs": float(total_abs),
        "sum_pos": float(total_pos),
        "top10_over_abs": float(top10 / max(total_abs, 1e-12)),
        "top50_over_abs": float(top50 / max(total_abs, 1e-12)),
        "r_eff_stable": float(r_eff_stable),
        "r_eff_pos": float(r_eff_pos),
        # bottom 20 eigenvalues (most negative) for the spectral plot
        "bottom20": w[:20].tolist(),
        "top20": w[-20:].tolist(),
    }


def run_seed(K_tr, ytr, B, sigma_n, seed):
    n = K_tr.shape[0]
    out = {"K_true": spectrum_stats(K_tr)}
    for arm in ["uniform", "gp_alpha"]:
        rng = np.random.default_rng(seed * 1_000_003 + B + (0 if arm == "uniform" else 1))
        if arm == "uniform":
            est = alloc_uniform(K_tr, B, rng)
        else:
            est = alloc_aqka_gp(K_tr, ytr, B, rng, acquisition_gp_alpha, sigma_n)
        K_raw = est.Khat()
        K_clip = psd_project(K_raw, eps=1e-6)
        K_nearest = psd_project(K_raw, eps=0.0)
        out[arm] = {
            "raw": spectrum_stats(K_raw),
            "clip": spectrum_stats(K_clip),
            "nearest": spectrum_stats(K_nearest),
        }
    return out


def main():
    seeds = list(range(10))
    B = 1_000_000
    sigma_n = 0.3
    settings = ["synth_dense", "energy", "concrete", "kin8nm", "california"]

    all_res = {}
    t0 = time.time()
    for setting in settings:
        t1 = time.time()
        print(f"\n===== {setting} =====", flush=True)
        per = []
        for s in seeds:
            if setting == "synth_dense":
                _, _, ytr, _, K_tr, _ = make_data_gp(n_train=200, n_test=80, d=6, gamma=0.1, sigma_n=sigma_n, seed=s)
            else:
                X_all, y_all = load_uci(setting)
                rng = np.random.default_rng(s)
                idx = rng.permutation(X_all.shape[0])[:300]
                Xtr = X_all[idx[:200]]
                ytr_raw = y_all[idx[:200]]
                sx = StandardScaler().fit(Xtr); Xtr = sx.transform(Xtr)
                sy = StandardScaler().fit(ytr_raw.reshape(-1, 1))
                ytr = sy.transform(ytr_raw.reshape(-1, 1)).ravel()
                gamma = median_heuristic_gamma(Xtr)
                K_tr = rbf_kernel(Xtr, Xtr, gamma)
            per.append(run_seed(K_tr, ytr, B, sigma_n, s))
        all_res[setting] = per
        # aggregate print
        for arm in ["uniform", "gp_alpha"]:
            for var in ["raw", "clip", "nearest"]:
                lmins = [p[arm][var]["lambda_min"] for p in per]
                r_pos = [p[arm][var]["r_eff_pos"] for p in per]
                top50 = [p[arm][var]["top50_over_abs"] for p in per]
                print(f"  {arm:>10s} {var:>8s}: lambda_min={np.mean(lmins):+.3f}  r_eff_pos={np.mean(r_pos):.1f}  top50/tot={np.mean(top50)*100:.0f}%", flush=True)
        r_true = np.mean([p["K_true"]["r_eff_pos"] for p in per])
        print(f"  K_true r_eff_pos = {r_true:.1f}", flush=True)
        print(f"[{setting}] {time.time()-t1:.0f}s")

    with open("phase0_gp_spectrum.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nsaved. total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
