"""Kernel + allocation heatmaps for AQKA-GP paper.

Generates a 2x4 panel:
  Row 1: K_true | K_uniform | K_AQKA-alpha | |K_uniform - K_true| (error map)
  Row 2: shots_uniform | shots_AQKA | sensitivity |alpha_i alpha_j| | |K_AQKA - K_true|

Also generates a separate concentration figure showing the CDF / Lorenz curve
of |alpha_i alpha_j| values, demonstrating spectral-amplification heterogeneity.
"""
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from phase0 import alloc_uniform, psd_project, all_pairs, KernelEstimator
from phase0_gp import (
    make_data_gp, make_data_gp_sparse, acquisition_gp_alpha,
    alloc_aqka_gp, gp_test_rmse, _shot_jitter,
)


def build_shot_map(est, n):
    """Return per-pair shot count as nxn symmetric matrix."""
    S = np.zeros((n, n))
    for k, (i, j) in enumerate(all_pairs(n)):
        s = int(est.total[i, j])
        S[i, j] = s
        if i != j: S[j, i] = s
    return S


def main():
    n_train = 60
    sigma_n = 0.3
    seed = 3
    B = 50 * (n_train * (n_train + 1) // 2)

    # planted-sparse data: stronger pair heterogeneity, easier to visualize
    Xtr, Xte, ytr, yte, K_tr, K_te, anchor_idx, c = make_data_gp_sparse(
        n_train=n_train, n_test=80, d=6, n_anchors=8,
        gamma=0.1, sigma_n=sigma_n, seed=seed)

    # uniform shot allocation
    rng_u = np.random.default_rng(seed + 1000)
    est_u = alloc_uniform(K_tr, B, rng_u)
    K_uniform = est_u.Khat()
    shots_uniform = build_shot_map(est_u, n_train)

    # AQKA-GP alpha shot allocation
    rng_a = np.random.default_rng(seed + 2000)
    est_a = alloc_aqka_gp(K_tr, ytr, B, rng_a, acquisition_gp_alpha, sigma_n)
    K_aqka = est_a.Khat()
    shots_aqka = build_shot_map(est_a, n_train)

    # sensitivity field
    sens = acquisition_gp_alpha(K_tr, ytr, sigma_n)

    # error maps
    err_uniform = np.abs(K_uniform - K_tr)
    err_aqka = np.abs(K_aqka - K_tr)

    # Plot 2x4 panel
    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))

    # Row 1: K matrices
    ax = axes[0, 0]
    im = ax.imshow(K_tr, vmin=0, vmax=1, cmap="viridis")
    ax.set_title(r"oracle $K_{\mathrm{true}}$")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[0, 1]
    im = ax.imshow(K_uniform, vmin=0, vmax=1, cmap="viridis")
    ax.set_title(r"$\widehat{K}_{\mathrm{uniform}}$ (per-pair $\sim 50$ shots)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[0, 2]
    im = ax.imshow(K_aqka, vmin=0, vmax=1, cmap="viridis")
    ax.set_title(r"$\widehat{K}_{\mathrm{AQKA}}$ (same $B$, sensitivity-weighted)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[0, 3]
    err_max = max(err_uniform.max(), err_aqka.max())
    im = ax.imshow(err_uniform, vmin=0, vmax=err_max, cmap="magma")
    ax.set_title(r"$|\widehat{K}_{\mathrm{uniform}} - K_{\mathrm{true}}|$")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 2: shots + sensitivity + AQKA error
    ax = axes[1, 0]
    im = ax.imshow(shots_uniform, cmap="cividis")
    ax.set_title("uniform shot allocation")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 1]
    im = ax.imshow(shots_aqka, cmap="cividis")
    ax.set_title("AQKA-GP shot allocation")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 2]
    im = ax.imshow(sens, cmap="YlOrRd")
    ax.set_title(r"sensitivity $|\alpha_i\alpha_j|$")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[1, 3]
    im = ax.imshow(err_aqka, vmin=0, vmax=err_max, cmap="magma")
    ax.set_title(r"$|\widehat{K}_{\mathrm{AQKA}} - K_{\mathrm{true}}|$")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    # Test RMSE under each kernel estimate (the task metric we actually care about):
    K_u_psd = psd_project(K_uniform)
    K_a_psd = psd_project(K_aqka)
    jit_u = _shot_jitter(est_u, n_train)
    jit_a = _shot_jitter(est_a, n_train)
    rmse_oracle = gp_test_rmse(K_tr, K_te, ytr, yte, sigma_n, jitter=0)
    rmse_u = gp_test_rmse(K_u_psd, K_te, ytr, yte, sigma_n, jit_u)
    rmse_a = gp_test_rmse(K_a_psd, K_te, ytr, yte, sigma_n, jit_a)
    fig.tight_layout()
    fig.savefig("fig_kernel_heatmaps.png", dpi=120, bbox_inches="tight")
    print("saved fig_kernel_heatmaps.png")

    # Separate concentration / Lorenz curve figure
    fig2, ax = plt.subplots(figsize=(7.5, 5))
    sens_flat = np.sort(sens.ravel())[::-1]
    sens_cdf = np.cumsum(sens_flat) / sens_flat.sum()
    xs = np.linspace(0, 1, len(sens_flat))
    ax.plot(xs * 100, sens_cdf * 100, color="tab:red", lw=2.5,
            label=r"AQKA sensitivity $|\alpha_i\alpha_j|$ (dense GP)")
    ax.plot([0, 100], [0, 100], "k--", lw=1.5, alpha=0.5,
            label="uniform (no heterogeneity)")
    ax.fill_between(xs * 100, xs * 100, sens_cdf * 100, color="tab:red", alpha=0.15)
    # Annotate Gini-like
    gini = float(2 * np.trapz(sens_cdf - xs, xs))
    ax.text(60, 30, rf"$G\approx {gini:.2f}$" + "\n(0 = uniform, 1 = singleton)",
            fontsize=12, ha="center")
    ax.set_xlabel("fraction of pairs (sorted by sensitivity, %)")
    ax.set_ylabel("cumulative sensitivity mass (%)")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower right", fontsize=11)
    fig2.tight_layout()
    fig2.savefig("fig_sensitivity_concentration.png", dpi=120, bbox_inches="tight")
    print("saved fig_sensitivity_concentration.png")


if __name__ == "__main__":
    main()
