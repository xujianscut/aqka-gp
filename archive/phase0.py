"""
Phase 0: pure-numpy AQKA prototype, no quantum simulation.

K_true = RBF kernel on a synthetic Gaussian-mixture classification dataset.
Shot noise: Khat_ij = Binomial(s_ij, K_ij) / s_ij.
Primary model: KRR (closed-form, smooth gradients enabling proper sensitivity).

Compares 5 allocation strategies under shot budget B:
  - uniform           : equal shots over all pairs
  - random            : iid pair sampling
  - aqka_alpha        : |alpha_i alpha_j| * sigma_ij     (naive, SVM-style)
  - aqka_grad         : KRR train-loss gradient * sigma  (proper KRR sensitivity)
  - aqka_leverage     : (l_i + l_j) * sigma_ij           (label-free, robust)

For each AQKA variant we also add an "exploration" mass to avoid being trapped
by noisy warm-up sensitivity.

Goal: in this clean setting (labels well-defined by ground-truth K_true,
no quantum-circuit slowness), does any AQKA variant beat uniform?
"""
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------- data + ground-truth kernel ----------

def make_data(n_total=300, d=8, seed=0):
    X, y = make_classification(
        n_samples=n_total, n_features=d, n_informative=d - 2,
        n_redundant=0, n_clusters_per_class=2,
        class_sep=1.6, flip_y=0.05, random_state=seed,
    )
    X = StandardScaler().fit_transform(X)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )
    return Xtr, Xte, ytr, yte


def rbf_kernel(X1, X2, gamma):
    sq = (np.sum(X1 ** 2, 1)[:, None]
          + np.sum(X2 ** 2, 1)[None, :]
          - 2 * X1 @ X2.T)
    return np.exp(-gamma * np.clip(sq, 0, None))


# ---------- KRR helpers ----------

def krr_alpha(K, y, lam=0.1):
    n = K.shape[0]
    return np.linalg.solve(K + lam * np.eye(n), y)


def krr_acc(K_test_train, alpha, y_test_pm1):
    pred = np.sign(K_test_train @ alpha)
    pred[pred == 0] = 1
    return float(np.mean(pred == y_test_pm1))


def psd_project(K, eps=1e-6):
    K = 0.5 * (K + K.T)
    w, V = np.linalg.eigh(K)
    w = np.clip(w, eps, None)
    return (V * w) @ V.T


# ---------- shot-noise estimator ----------

class KernelEstimator:
    def __init__(self, K_true, rng):
        self.K_true = K_true
        self.n = K_true.shape[0]
        self.count = np.zeros_like(K_true)
        self.total = np.zeros((self.n, self.n), dtype=int)
        self.rng = rng

    def add_pair_shots(self, pair_list, ds_list):
        for (i, j), ds in zip(pair_list, ds_list):
            ds = int(ds)
            if ds <= 0:
                continue
            if i == j:
                self.count[i, i] += ds
                self.total[i, i] += ds
                continue
            obs = self.rng.binomial(ds, np.clip(self.K_true[i, j], 0.0, 1.0))
            self.count[i, j] += obs
            self.count[j, i] += obs
            self.total[i, j] += ds
            self.total[j, i] += ds

    def Khat(self, default=0.5):
        K = np.full((self.n, self.n), default)
        m = self.total > 0
        K[m] = self.count[m] / self.total[m]
        np.fill_diagonal(K, 1.0)
        return K

    def sigma(self):
        K = self.Khat()
        var = np.clip(K * (1.0 - K), 1e-8, None) / np.clip(self.total, 1, None)
        var[self.total == 0] = 0.25
        return np.sqrt(var)

    def total_used(self):
        return int(self.total[np.triu_indices(self.n)].sum())


# ---------- allocation strategies ----------

def all_pairs(n):
    iu = np.triu_indices(n)
    return list(zip(iu[0].tolist(), iu[1].tolist()))


def alloc_uniform(K_true, B, rng):
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)
    base = B // n_p
    extra = B - base * n_p
    ds = np.full(n_p, base, dtype=int)
    if extra > 0:
        idx = rng.choice(n_p, size=extra, replace=False)
        ds[idx] += 1
    est = KernelEstimator(K_true, rng)
    est.add_pair_shots(pairs, ds.tolist())
    return est


def alloc_random(K_true, B, rng):
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)
    pair_idx = rng.integers(0, n_p, size=B)
    counts = np.bincount(pair_idx, minlength=n_p)
    est = KernelEstimator(K_true, rng)
    est.add_pair_shots(pairs, counts.tolist())
    return est


# ---------- acquisition variants (sensitivity matrices) ----------

def acquisition_alpha(K_hat, y_pm1, lam):
    """Naive SVM-style: |alpha_i alpha_j|."""
    K_psd = psd_project(K_hat)
    alpha = krr_alpha(K_psd, y_pm1, lam)
    return np.outer(np.abs(alpha), np.abs(alpha))


def acquisition_krr_grad(K_hat, y_pm1, lam):
    """KRR train-loss gradient.

    L_train = lam^2 ||alpha||^2,  alpha = (K + lam I)^-1 y.
    dL/dK_ij  = -2 lam^2 (beta_i alpha_j + beta_j alpha_i),  beta = (K + lam I)^-1 alpha.
    Return |dL/dK_ij| as sensitivity.
    """
    n = K_hat.shape[0]
    K_psd = psd_project(K_hat)
    A = np.linalg.inv(K_psd + lam * np.eye(n))
    alpha = A @ y_pm1
    beta = A @ alpha
    return np.abs(np.outer(beta, alpha) + np.outer(alpha, beta))


def acquisition_leverage(K_hat, y_pm1, lam):
    """Label-free ridge leverage: l_i = (K (K+lam I)^-1)_{ii}; sens = l_i + l_j."""
    n = K_hat.shape[0]
    K_psd = psd_project(K_hat)
    H = K_psd @ np.linalg.inv(K_psd + lam * np.eye(n))
    lev = np.clip(np.diag(H), 0, 1)
    return lev[:, None] + lev[None, :]


def alloc_aqka(K_true, y_pm1, B, rng, sensitivity_fn,
               warm_frac=0.2, n_rounds=4, lam=0.1,
               floor_frac=0.05, exploration_frac=0.2,
               oracle_sens_K=None):
    """Generic AQKA: random-pair warm-up, then T rounds of mixed exploit/explore.

    If oracle_sens_K is provided, sensitivity is computed from it (upper-bound
    ablation: simulates 'what if sensitivity were estimated perfectly?').
    """
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)

    B_warm = int(warm_frac * B)
    est = alloc_random(K_true, B_warm, rng)
    B_remaining = B - est.total_used()

    if n_rounds < 1 or B_remaining <= 0:
        return est

    for r in range(n_rounds):
        K_for_sens = oracle_sens_K if oracle_sens_K is not None else est.Khat()
        sens = sensitivity_fn(K_for_sens, y_pm1, lam)
        sigma = est.sigma()
        floor = floor_frac * (np.max(sens) + 1e-12)
        A_task = (sens + floor) * sigma
        A_explore = sigma

        scores_task = np.array([A_task[i, j] for (i, j) in pairs])
        scores_explore = np.array([A_explore[i, j] for (i, j) in pairs])
        if scores_task.sum() < 1e-12:
            scores_task = np.ones_like(scores_task)
        if scores_explore.sum() < 1e-12:
            scores_explore = np.ones_like(scores_explore)

        budget_round = B_remaining // (n_rounds - r)
        if budget_round <= 0:
            break

        budget_explore = int(exploration_frac * budget_round)
        budget_exploit = budget_round - budget_explore

        adds = np.zeros(n_p, dtype=int)
        if budget_exploit > 0:
            adds += rng.multinomial(budget_exploit, scores_task / scores_task.sum())
        if budget_explore > 0:
            adds += rng.multinomial(budget_explore, scores_explore / scores_explore.sum())

        est.add_pair_shots(pairs, adds.tolist())
        B_remaining -= int(adds.sum())

    return est


def alloc_bernoulli_only(K_true, y_pm1, B, rng, warm_frac=0.1, lam=0.1,
                          oracle_sens_K=None):
    """Bernoulli-variance-only allocation: target_w propto sqrt(K(1-K)).

    Isolates the contribution of the sensitivity term in AQKA by allocating
    proportionally to the per-pair shot-noise variance alone (no g_ij). This
    is the natural 'importance sampling on Bernoulli variance only' baseline
    needed to attribute AQKA's gain to sensitivity vs.
    variance-aware allocation.
    """
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)

    B_warm = int(warm_frac * B)
    est = alloc_random(K_true, B_warm, rng)
    B_remaining = B - est.total_used()
    if B_remaining <= 0:
        return est

    K_use = oracle_sens_K if oracle_sens_K is not None else est.Khat()
    var_factor = np.clip(K_use * (1.0 - K_use), 1e-6, None)
    target_w = np.sqrt(var_factor + 1e-12)

    w_arr = np.array([target_w[i, j] for (i, j) in pairs])
    if w_arr.sum() < 1e-12:
        w_arr = np.ones_like(w_arr)
    target_s = (B / w_arr.sum()) * w_arr

    current_s = np.array([est.total[i, j] for (i, j) in pairs], dtype=float)
    delta = np.maximum(0.0, target_s - current_s)
    if delta.sum() > B_remaining:
        delta = delta * (B_remaining / delta.sum())
    delta_int = np.floor(delta).astype(int)
    leftover = B_remaining - int(delta_int.sum())
    if leftover > 0:
        idx = np.argsort(-w_arr)[:leftover]
        delta_int[idx] += 1

    est.add_pair_shots(pairs, delta_int.tolist())
    return est


def alloc_target_optimal(K_true, y_pm1, B, rng, sensitivity_fn,
                         warm_frac=0.1, lam=0.1, oracle_sens_K=None):
    """Target-based allocation directly from KKT optimal:
        s_ij* propto sqrt(|H_ij| * K_ij*(1-K_ij)).
    We use |dL/dK_ij|^2 as Hessian-diagonal proxy (Fisher-info-like).
    """
    n = K_true.shape[0]
    pairs = all_pairs(n)
    n_p = len(pairs)

    B_warm = int(warm_frac * B)
    est = alloc_random(K_true, B_warm, rng)
    B_remaining = B - est.total_used()
    if B_remaining <= 0:
        return est

    K_for_sens = oracle_sens_K if oracle_sens_K is not None else est.Khat()
    sens_grad = sensitivity_fn(K_for_sens, y_pm1, lam)        # |dL/dK_ij|
    H_proxy = sens_grad ** 2                                   # |dL/dK|^2
    K_use = K_for_sens
    var_factor = np.clip(K_use * (1.0 - K_use), 1e-6, None)
    target_w = np.sqrt(H_proxy * var_factor + 1e-12)

    w_arr = np.array([target_w[i, j] for (i, j) in pairs])
    if w_arr.sum() < 1e-12:
        w_arr = np.ones_like(w_arr)
    target_s = (B / w_arr.sum()) * w_arr

    current_s = np.array([est.total[i, j] for (i, j) in pairs], dtype=float)
    delta = np.maximum(0.0, target_s - current_s)
    if delta.sum() > B_remaining:
        delta = delta * (B_remaining / delta.sum())
    delta_int = np.floor(delta).astype(int)
    leftover = B_remaining - int(delta_int.sum())
    if leftover > 0:
        # distribute leftover proportionally to target_w on top pairs
        idx = np.argsort(-w_arr)[:leftover]
        delta_int[idx] += 1

    est.add_pair_shots(pairs, delta_int.tolist())
    return est


# ---------- experiment ----------

def run_one_seed(seed, budgets, n_total=300, d=8, gamma=0.05, lam=0.1, verbose=True):
    Xtr, Xte, ytr, yte = make_data(n_total=n_total, d=d, seed=seed)
    n_train = len(Xtr)
    ytr_pm = (2 * ytr - 1).astype(float)
    yte_pm = (2 * yte - 1).astype(float)

    K_tr = rbf_kernel(Xtr, Xtr, gamma)
    K_te = rbf_kernel(Xte, Xtr, gamma)

    alpha_o = krr_alpha(K_tr, ytr_pm, lam)
    acc_o = krr_acc(K_te, alpha_o, yte_pm)

    # diagnostic: how concentrated is oracle |alpha alpha^T|?
    A_o = np.outer(np.abs(alpha_o), np.abs(alpha_o))
    iu = np.triu_indices(n_train)
    a_vals = np.sort(A_o[iu])[::-1]
    cum = np.cumsum(a_vals) / a_vals.sum()
    p10 = np.searchsorted(cum, 0.5) / len(a_vals)  # frac of pairs holding 50% of |aa|

    if verbose:
        print(f"[seed {seed}] n_train={n_train}, n_test={len(Xte)}, "
              f"n_pairs={n_train * (n_train + 1) // 2}, "
              f"K range=[{K_tr.min():.3f},{K_tr.max():.3f}], "
              f"oracle_acc={acc_o:.3f}, "
              f"50%-mass-frac of |aa|={p10:.2%}")

    methods = {
        "uniform":     lambda B, rng: alloc_uniform(K_tr, B, rng),
        "random":      lambda B, rng: alloc_random(K_tr, B, rng),
        "grad":        lambda B, rng: alloc_aqka(K_tr, ytr_pm, B, rng,
                                                 acquisition_krr_grad, lam=lam),
        "leverage":    lambda B, rng: alloc_aqka(K_tr, ytr_pm, B, rng,
                                                 acquisition_leverage, lam=lam),
        # ablation: oracle sensitivity (uses K_true to compute sens)
        "oracle_grad": lambda B, rng: alloc_aqka(K_tr, ytr_pm, B, rng,
                                                 acquisition_krr_grad, lam=lam,
                                                 oracle_sens_K=K_tr),
        # KKT-target-optimal allocation with oracle sensitivity (theoretical UB)
        "target_oracle": lambda B, rng: alloc_target_optimal(
            K_tr, ytr_pm, B, rng, acquisition_krr_grad, lam=lam, oracle_sens_K=K_tr),
        # KKT-target-optimal with estimated sensitivity (deployable)
        "target_est": lambda B, rng: alloc_target_optimal(
            K_tr, ytr_pm, B, rng, acquisition_krr_grad, lam=lam),
    }

    results = {"oracle": acc_o, **{m: [] for m in methods}}
    for B in budgets:
        line = f"  B={B:>8d}"
        for m, fn in methods.items():
            rng = np.random.default_rng(seed * 1_000_003 + B * 17 + abs(hash(m)) % 991)
            est = fn(B, rng)
            K_hat = est.Khat()
            alpha_hat = krr_alpha(psd_project(K_hat), ytr_pm, lam)
            acc = krr_acc(K_te, alpha_hat, yte_pm)
            results[m].append(acc)
            line += f"  {m}={acc:.3f}"
        if verbose:
            print(line)
    return results


def main():
    n_total = 300
    seeds = list(range(5))
    # n_pairs ~ 225*226/2 = 25425; sweep from "B << n_pairs" to "B >> n_pairs"
    budgets = [3000, 10000, 30000, 100000, 300000, 1_000_000, 3_000_000]

    t0 = time.time()
    all_res = []
    for s in seeds:
        all_res.append(run_one_seed(s, budgets, n_total=n_total))
    print(f"\ntotal time: {time.time() - t0:.1f}s")

    methods = ["uniform", "random", "grad", "leverage",
               "oracle_grad", "target_oracle", "target_est"]
    arrs = {m: np.array([r[m] for r in all_res]) for m in methods}
    oracle = np.mean([r["oracle"] for r in all_res])

    print("\n=== summary (mean +/- std over seeds) ===")
    print(f"oracle = {oracle:.3f}")
    header = " ".join(f"{m:>15s}" for m in methods)
    print(f"{'B':>9s}  {header}")
    for i, B in enumerate(budgets):
        cells = [f"{arrs[m][:, i].mean():.3f}+/-{arrs[m][:, i].std():.3f}" for m in methods]
        print(f"{B:>9d}  " + " ".join(f"{c:>15s}" for c in cells))

    print("\n=== gap to uniform (mean) ===")
    others = [m for m in methods if m != "uniform"]
    print(f"{'B':>9s}  " + " ".join(f"{m:>13s}" for m in others))
    for i, B in enumerate(budgets):
        u = arrs["uniform"][:, i].mean()
        cells = [f"{(arrs[m][:, i].mean() - u):+.3f}" for m in others]
        print(f"{B:>9d}  " + " ".join(f"{c:>13s}" for c in cells))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(oracle, color="k", linestyle="--", label=f"oracle ({oracle:.3f})")
    colors = {"uniform": "tab:blue", "random": "tab:orange",
              "grad": "tab:red", "leverage": "tab:purple",
              "oracle_grad": "tab:green", "target_oracle": "darkgreen",
              "target_est": "tab:brown"}
    labels = {"uniform": "uniform", "random": "random pair",
              "grad": "AQKA KRR-grad (est)", "leverage": "AQKA leverage",
              "oracle_grad": "AQKA grad w/ ORACLE sens (UB)",
              "target_oracle": "KKT-target w/ ORACLE (theoretic UB)",
              "target_est": "KKT-target w/ est"}
    for m in methods:
        a = arrs[m]
        mu, sd = a.mean(0), a.std(0)
        ax.plot(budgets, mu, "-o", color=colors[m], label=labels[m])
        ax.fill_between(budgets, mu - sd, mu + sd, color=colors[m], alpha=0.12)
    ax.set_xscale("log")
    ax.set_xlabel("total shot budget B")
    ax.set_ylabel("test accuracy (KRR)")
    ax.set_title(f"Phase 0 (synthetic RBF, n={n_total}, KRR, {len(seeds)} seeds)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("phase0.png", dpi=140)
    save = {"budgets": budgets, "oracle": oracle, **arrs}
    np.savez("phase0.npz", **save)
    print("\nsaved phase0.png and phase0.npz")


if __name__ == "__main__":
    main()
