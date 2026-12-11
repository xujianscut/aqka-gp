"""Quantum kernel v2: more qubits, more feature maps, real UCI data.

Three complementary studies:
  (i) UCI through quantum kernel: ZZ feature map on energy/concrete/kin8nm
      (use first q features), n_tr=60, n_te=40, q in {4, 6, 8}, 5 seeds.
  (ii) Multiple feature maps: ZZ-linear, ZZ-full, Pauli-ZZ, IQP-like.
       Random data, q=4, n_tr=50, 5 seeds.
  (iii) Larger N scale: synthetic random data, q=4, ZZ reps=2, n_tr in {40,80,120}.

All studies include 5% depolarizing noise. We report uniform vs AQKA-GP-alpha
test RMSE.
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

from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
from qiskit.quantum_info import Statevector

from phase0 import alloc_uniform, psd_project
from phase0_gp import (
    acquisition_gp_alpha, acquisition_gp_marg_grad,
    alloc_aqka_gp, gp_test_rmse, _shot_jitter,
)


# ----------------------------- kernel matrices -----------------------------

def quantum_kernel_matrix(X1, X2, q, fm):
    """K(x_i, x_j) = |<phi(x_i)|phi(x_j)>|^2 via statevector simulation.
    Pads/trims feature vectors to match fm.num_parameters."""
    nparams = fm.num_parameters
    def _bind(x):
        vals = list(x[:nparams]) if len(x) >= nparams else list(x) + [0.0] * (nparams - len(x))
        return fm.assign_parameters(vals)
    n1, n2 = X1.shape[0], X2.shape[0]
    sv1 = [np.asarray(Statevector(_bind(x)).data) for x in X1]
    sv2 = sv1 if X2 is X1 else [np.asarray(Statevector(_bind(x)).data) for x in X2]
    K = np.zeros((n1, n2))
    for i in range(n1):
        for j in range(n2):
            K[i, j] = float(np.abs(np.vdot(sv1[i], sv2[j])) ** 2)
    return np.clip(K, 0.0, 1.0)


def feature_map(name, q, reps=2):
    if name == "zz-full":
        return ZZFeatureMap(feature_dimension=q, reps=reps, entanglement="full")
    if name == "zz-linear":
        return ZZFeatureMap(feature_dimension=q, reps=reps, entanglement="linear")
    if name == "pauli-z":
        return PauliFeatureMap(feature_dimension=q, reps=reps, paulis=["Z", "ZZ"])
    if name == "pauli-y":
        return PauliFeatureMap(feature_dimension=q, reps=reps, paulis=["Y", "YY", "ZZ"])
    raise ValueError(name)


def apply_depolarizing(K, p):
    return (1.0 - p) * K + p * 0.5


# ----------------------------- data loaders --------------------------------

def load_uci(name):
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
        X = df.iloc[:, :-1].to_numpy(dtype=float)
        y = df.iloc[:, -1].to_numpy(dtype=float)
    elif name == "california":
        ds = fetch_california_housing()
        X, y = ds.data, ds.target
    else:
        raise ValueError(name)
    return X, y


def encode_uci_for_quantum(X, y, n_train, n_test, q, seed):
    """Subsample n_train + n_test rows; standardize and rescale features to
    [0, pi] over the first q columns for use with ZZ-feature-map angle encoding."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X.shape[0])[: n_train + n_test]
    Xs = X[idx][:, :q]
    ys = y[idx]
    sx = StandardScaler().fit(Xs)
    Xs = sx.transform(Xs)
    # rescale to [0, pi] via tanh squashing
    Xs = np.pi * (np.tanh(Xs) + 1) / 2
    sy = StandardScaler().fit(ys.reshape(-1, 1))
    ys = sy.transform(ys.reshape(-1, 1)).ravel()
    return Xs[:n_train], Xs[n_train:], ys[:n_train], ys[n_train:]


# ----------------------------- run helpers ---------------------------------

def run_kernel(K_tr_true, K_te_true, ytr, yte, B, sigma_n=0.3, seed=0):
    """Apply uniform / aqka_alpha / aqka_marg shot allocation; return RMSEs."""
    out = {}
    for arm in ["uniform", "aqka_alpha", "aqka_marg"]:
        rng = np.random.default_rng(seed * 1_000_003 + B * 17 + abs(hash(arm)) % 991)
        if arm == "uniform":
            est = alloc_uniform(K_tr_true, B, rng)
        elif arm == "aqka_alpha":
            est = alloc_aqka_gp(K_tr_true, ytr, B, rng, acquisition_gp_alpha, sigma_n)
        else:
            est = alloc_aqka_gp(K_tr_true, ytr, B, rng, acquisition_gp_marg_grad, sigma_n)
        K_hat = psd_project(est.Khat())
        jit = _shot_jitter(est, K_tr_true.shape[0])
        out[arm] = gp_test_rmse(K_hat, K_te_true, ytr, yte, sigma_n, jit)
    return out


# ----------------------------- experiments ---------------------------------

def study_uci_quantum():
    """UCI through ZZ quantum kernel."""
    seeds = list(range(5))
    n_train, n_test = 60, 40
    p_depol = 0.05
    sigma_n = 0.3
    datasets = ["energy", "concrete", "kin8nm"]
    qs = [4, 6, 8]
    budget_mult = 64
    arms = ["uniform", "aqka_alpha", "aqka_marg"]

    print("\n========== Study 1: UCI through ZZ quantum kernel ==========")
    rows = []
    for name in datasets:
        X, y = load_uci(name)
        for q in qs:
            t0 = time.time()
            n_pairs = n_train * (n_train + 1) // 2
            B = budget_mult * n_pairs
            fm = feature_map("zz-full", q, reps=2)
            res = {a: [] for a in arms}
            for s in seeds:
                Xtr, Xte, ytr, yte = encode_uci_for_quantum(X, y, n_train, n_test, q, s)
                K_tr = apply_depolarizing(quantum_kernel_matrix(Xtr, Xtr, q, fm), p_depol)
                K_te = apply_depolarizing(quantum_kernel_matrix(Xte, Xtr, q, fm), p_depol)
                r = run_kernel(K_tr, K_te, ytr, yte, B, sigma_n, s)
                for a in arms: res[a].append(r[a])
            rows.append(dict(study="uci", dataset=name, q=q, B=B,
                              **{a: np.array(res[a]) for a in arms}))
            cells = "  ".join(f"{a}={np.mean(res[a]):.3f}±{np.std(res[a])/np.sqrt(len(seeds)):.3f}"
                              for a in arms)
            print(f"  uci={name:>9s} q={q} B={B:>6d}: {cells} ({time.time()-t0:.0f}s)",
                  flush=True)
    return rows


def study_feature_maps():
    """Different feature maps at fixed q=4."""
    seeds = list(range(5))
    n_train, n_test = 50, 30
    p_depol = 0.05
    sigma_n = 0.3
    q = 4
    fm_names = ["zz-full", "zz-linear", "pauli-z", "pauli-y"]
    arms = ["uniform", "aqka_alpha", "aqka_marg"]
    budget_mults = [50, 200]

    print("\n========== Study 2: feature-map sweep at q=4 ==========")
    rows = []
    for fm_name in fm_names:
        fm = feature_map(fm_name, q, reps=2)
        for mult in budget_mults:
            t0 = time.time()
            n_pairs = n_train * (n_train + 1) // 2
            B = mult * n_pairs
            res = {a: [] for a in arms}
            for s in seeds:
                rng = np.random.default_rng(s)
                X = rng.uniform(0, np.pi, size=(n_train + n_test, q))
                Xtr, Xte = X[:n_train], X[n_train:]
                K_tr = apply_depolarizing(quantum_kernel_matrix(Xtr, Xtr, q, fm), p_depol)
                K_te = apply_depolarizing(quantum_kernel_matrix(Xte, Xtr, q, fm), p_depol)
                anchor_idx = rng.choice(n_train, size=6, replace=False)
                c = np.zeros(n_train); c[anchor_idx] = rng.standard_normal(6)
                ytr = K_tr @ c + sigma_n * rng.standard_normal(n_train)
                yte = K_te @ c + sigma_n * rng.standard_normal(n_test)
                r = run_kernel(K_tr, K_te, ytr, yte, B, sigma_n, s)
                for a in arms: res[a].append(r[a])
            rows.append(dict(study="fm", fm=fm_name, B=B,
                              **{a: np.array(res[a]) for a in arms}))
            cells = "  ".join(f"{a}={np.mean(res[a]):.3f}±{np.std(res[a])/np.sqrt(len(seeds)):.3f}"
                              for a in arms)
            print(f"  fm={fm_name:>10s} mult={mult:>4d} B={B:>6d}: {cells} ({time.time()-t0:.0f}s)",
                  flush=True)
    return rows


def study_scale():
    """Scale: n_train in {40, 80, 120}, q=4, ZZ-full."""
    seeds = list(range(5))
    p_depol = 0.05
    sigma_n = 0.3
    q = 4
    n_trains = [40, 80, 120]
    n_test = 30
    arms = ["uniform", "aqka_alpha", "aqka_marg"]
    budget_mult = 100
    fm = feature_map("zz-full", q, reps=2)

    print("\n========== Study 3: scale sweep (q=4, ZZ-full) ==========")
    rows = []
    for n_train in n_trains:
        t0 = time.time()
        n_pairs = n_train * (n_train + 1) // 2
        B = budget_mult * n_pairs
        res = {a: [] for a in arms}
        for s in seeds:
            rng = np.random.default_rng(s)
            X = rng.uniform(0, np.pi, size=(n_train + n_test, q))
            Xtr, Xte = X[:n_train], X[n_train:]
            K_tr = apply_depolarizing(quantum_kernel_matrix(Xtr, Xtr, q, fm), p_depol)
            K_te = apply_depolarizing(quantum_kernel_matrix(Xte, Xtr, q, fm), p_depol)
            anchor_idx = rng.choice(n_train, size=max(5, n_train // 10), replace=False)
            c = np.zeros(n_train); c[anchor_idx] = rng.standard_normal(len(anchor_idx))
            ytr = K_tr @ c + sigma_n * rng.standard_normal(n_train)
            yte = K_te @ c + sigma_n * rng.standard_normal(n_test)
            r = run_kernel(K_tr, K_te, ytr, yte, B, sigma_n, s)
            for a in arms: res[a].append(r[a])
        rows.append(dict(study="scale", n_train=n_train, B=B,
                          **{a: np.array(res[a]) for a in arms}))
        cells = "  ".join(f"{a}={np.mean(res[a]):.3f}±{np.std(res[a])/np.sqrt(len(seeds)):.3f}"
                          for a in arms)
        print(f"  n_tr={n_train:>4d} B={B:>6d}: {cells} ({time.time()-t0:.0f}s)",
              flush=True)
    return rows


def main():
    rows_uci = study_uci_quantum()
    rows_fm = study_feature_maps()
    rows_scale = study_scale()

    # Compute paired t-tests for each row
    def paired_test(rows, label_key, label_func=None):
        for r in rows:
            u = r["uniform"]
            a = r["aqka_alpha"]
            t_stat, p_value = stats.ttest_rel(a, u)
            r["gain_pct"] = 100 * (a.mean() - u.mean()) / u.mean()
            r["p_value"] = p_value

    paired_test(rows_uci, "dataset")
    paired_test(rows_fm, "fm")
    paired_test(rows_scale, "n_train")

    print("\n=== Study 1: UCI quantum kernel (5 seeds, paired t-test) ===")
    print(f"{'dataset':>10s} {'q':>2s} {'B':>7s} {'gain%':>7s} {'p':>7s}")
    for r in rows_uci:
        print(f"{r['dataset']:>10s} {r['q']:>2d} {r['B']:>7d} "
              f"{r['gain_pct']:>+6.1f}% {r['p_value']:>7.3f}")

    print("\n=== Study 2: feature-map sweep ===")
    print(f"{'feature-map':>14s} {'B':>7s} {'gain%':>7s} {'p':>7s}")
    for r in rows_fm:
        print(f"{r['fm']:>14s} {r['B']:>7d} {r['gain_pct']:>+6.1f}% {r['p_value']:>7.3f}")

    print("\n=== Study 3: scale sweep ===")
    print(f"{'n_tr':>5s} {'B':>7s} {'gain%':>7s} {'p':>7s}")
    for r in rows_scale:
        print(f"{r['n_train']:>5d} {r['B']:>7d} {r['gain_pct']:>+6.1f}% {r['p_value']:>7.3f}")

    # Save raw numbers via JSON since dicts-of-arrays are inhomogeneous
    import json
    def _conv(rows):
        return [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()}
                for r in rows]
    with open("phase0_gp_quantum_v2.json", "w") as f:
        json.dump({"uci": _conv(rows_uci), "fm": _conv(rows_fm), "scale": _conv(rows_scale)},
                   f, indent=2)

    # Plot: 1x3 row
    plt.rcParams.update({"font.size": 12})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Study 1: UCI heatmap
    ax = axes[0]
    datasets_unique = sorted({r["dataset"] for r in rows_uci})
    qs_unique = sorted({r["q"] for r in rows_uci})
    heat = np.zeros((len(datasets_unique), len(qs_unique)))
    pmat = np.zeros_like(heat)
    for r in rows_uci:
        i = datasets_unique.index(r["dataset"])
        j = qs_unique.index(r["q"])
        heat[i, j] = r["gain_pct"]
        pmat[i, j] = r["p_value"]
    im = ax.imshow(heat, cmap="RdBu_r", vmin=-25, vmax=25)
    ax.set_xticks(range(len(qs_unique))); ax.set_xticklabels([f"q={q}" for q in qs_unique])
    ax.set_yticks(range(len(datasets_unique))); ax.set_yticklabels(datasets_unique)
    for i in range(len(datasets_unique)):
        for j in range(len(qs_unique)):
            star = "*" if pmat[i, j] < 0.05 else ""
            ax.text(j, i, f"{heat[i,j]:+.1f}%{star}", ha="center", va="center",
                    color="white" if abs(heat[i,j])>12 else "black", fontsize=10)
    ax.set_title(r"UCI through ZZ quantum kernel (5 seeds)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="gain %")

    # Study 2: feature-map bar chart
    ax = axes[1]
    fm_labels = sorted({r["fm"] for r in rows_fm})
    mults = sorted({r["B"] for r in rows_fm})
    xs = np.arange(len(fm_labels))
    width = 0.35
    for k, B in enumerate(mults):
        gains = [next(r["gain_pct"] for r in rows_fm if r["fm"]==fm and r["B"]==B)
                  for fm in fm_labels]
        ps = [next(r["p_value"] for r in rows_fm if r["fm"]==fm and r["B"]==B)
                  for fm in fm_labels]
        bars = ax.bar(xs + (k-0.5)*width, gains, width,
                       label=f"$B={B/1000:.0f}$k",
                       color="tab:blue" if k==0 else "tab:red")
        for x, g, p in zip(xs + (k-0.5)*width, gains, ps):
            star = "*" if p < 0.05 else ""
            ax.text(x, g + (1 if g>=0 else -1), f"{star}", ha="center", fontsize=14)
    ax.set_xticks(xs); ax.set_xticklabels(fm_labels, rotation=15, ha="right")
    ax.set_ylabel("RMSE gain vs uniform (%, neg=better)")
    ax.set_title(r"Feature-map sweep (q=4, planted-sparse, 5 seeds)")
    ax.axhline(0, ls="-", color="k", lw=0.5)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")

    # Study 3: scale line plot
    ax = axes[2]
    ns = sorted({r["n_train"] for r in rows_scale})
    u_means = []; a_means = []; a_ses = []; u_ses = []
    for n in ns:
        r = next(rr for rr in rows_scale if rr["n_train"] == n)
        u_means.append(r["uniform"].mean())
        u_ses.append(r["uniform"].std() / np.sqrt(len(r["uniform"])))
        a_means.append(r["aqka_alpha"].mean())
        a_ses.append(r["aqka_alpha"].std() / np.sqrt(len(r["aqka_alpha"])))
    ax.errorbar(ns, u_means, yerr=u_ses, fmt="-o", color="tab:blue", lw=2,
                ms=8, capsize=4, label="uniform")
    ax.errorbar(ns, a_means, yerr=a_ses, fmt="-o", color="tab:red", lw=2,
                ms=8, capsize=4, label=r"AQKA-GP $|\alpha\alpha|$")
    ax.set_xlabel(r"training-set size $n_{tr}$")
    ax.set_ylabel("test RMSE")
    ax.set_title("Scale sweep (q=4, ZZ-full, planted-sparse, 5 seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("phase0_gp_quantum_v2.png", dpi=120, bbox_inches="tight")
    print("\nsaved phase0_gp_quantum_v2.{png,npz}")


if __name__ == "__main__":
    main()
