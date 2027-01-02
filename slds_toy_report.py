"""Toy recovery report for CogDiagHMM's ldsmodels.SLDS.

Samples 4 sequences of 500 steps from a switching linear dynamical system with 3 discrete states, a 2-d
continuous state and 10 emission channels; fits ldsmodels.SLDS; and plots the raw emissions, the true and inferred
discrete and continuous states, the predicted emissions and the Laplace-EM objective over iterations.

Run from the root of a CogDiagHMM checkout that has ldsmodels/, with a dynamax that has dynamax.slds.GaussianSLDS:
    python slds_toy_report.py [figure.png]
"""
import os
import sys
import time

import jax.numpy as jnp
import jax.random as jr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.getcwd())
from dynamax.slds import GaussianSLDS  # noqa: E402
from ldsmodels import SLDS  # noqa: E402

K, L, D = 3, 2, 10           # discrete states, continuous state size, emission channels
B, T = 4, 500                 # sequences, steps per sequence
STATE_COLORS = ["#0072B2", "#E69F00", "#CC79A7"]   # Okabe-Ito blue, orange, reddish purple
LATENT_COLORS = ["#222222", "#009E73"]
SHOWN_CHANNELS = (0, 4, 8)


def rotation(theta):
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def true_model(key):
    """Each discrete state spirals the continuous state in to its own fixed point; the states are sticky."""
    angles = 2 * np.pi * np.arange(K) / K
    centers = 2.5 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    A = np.stack([0.9 * rotation(theta) for theta in (0.3, -0.3, 0.6)])
    b = np.stack([(np.eye(L) - A[k]) @ centers[k] for k in range(K)])
    P = np.full((K, K), 0.02 / (K - 1))
    np.fill_diagonal(P, 0.98)
    k_weights, k_biases, k_init = jr.split(key, 3)
    H = 2.0 * np.linalg.qr(np.asarray(jr.normal(k_weights, (D, L))))[0]
    model = GaussianSLDS(K, L, D)
    params, _ = model.initialize(
        k_init,
        initial_params=dict(initial_probs=jnp.ones(K) / K),
        transition_params=dict(transition_matrix=jnp.asarray(P)),
        dynamics_params=dict(initial_mean=jnp.zeros(L), initial_cov=jnp.eye(L), weights=jnp.asarray(A),
                             biases=jnp.asarray(b), covs=jnp.tile(0.02 * jnp.eye(L), (K, 1, 1))),
        emission_params=dict(weights=jnp.asarray(H)[None], biases=jr.normal(k_biases, (1, D)),
                             covs=jnp.full((1, D), 0.1)))
    return model, params


def r2(target, prediction):
    """Fraction of the target's variance (pooled over its columns) that the prediction explains."""
    target, prediction = target.reshape(-1, target.shape[-1]), prediction.reshape(-1, prediction.shape[-1])
    return 1 - np.sum((target - prediction) ** 2) / np.sum((target - target.mean(axis=0)) ** 2)


def run(seed=0):
    key = jr.PRNGKey(seed)
    k_model, k_sample = jr.split(key)
    truth, true_params = true_model(k_model)
    samples = [truth.sample(true_params, k, T) for k in jr.split(k_sample, B)]
    z, x, y = (np.stack([np.asarray(s[i]) for s in samples]) for i in range(3))

    model = SLDS(K, L, D, seed=seed)
    start = time.time()
    model.fit(y)
    fit_seconds = time.time() - start

    # Discrete states: relabel the inferred states to best match the true ones
    z_hat = model.viterbi_state_seq(y)
    confusion = np.zeros((K, K), int)
    np.add.at(confusion, (z.ravel(), z_hat.ravel()), 1)
    rows, cols = linear_sum_assignment(-confusion)
    relabel = np.empty(K, int)
    relabel[cols] = rows
    z_hat = relabel[z_hat]
    confusion = confusion[:, cols]
    # Continuous states: identifiable only up to an affine map, so map the inferred ones onto the true ones
    x_hat = model.get_latents(y)
    design = np.concatenate([x_hat.reshape(-1, L), np.ones((B * T, 1))], axis=1)
    x_mapped = (design @ np.linalg.lstsq(design, x.reshape(-1, L), rcond=None)[0]).reshape(x.shape)
    y_hat = model.predict_soft(y)
    # Laplace-EM maximizes the ELBO plus the log prior of the parameters: score the true parameters the same way
    _, true_elbos = truth.approximate_posterior(true_params, y, num_iters=50)
    true_objective = float(truth.log_prior(true_params)) + float(true_elbos[-1])
    return dict(z=z, x=x, y=y, z_hat=z_hat, x_mapped=x_mapped, y_hat=y_hat, confusion=confusion,
                objective=model.learned_lps / (B * T), true_objective=true_objective / (B * T),
                final_elbo=model.get_data_logprob(y) / (B * T), true_elbo=float(true_elbos[-1]) / (B * T),
                accuracy=np.trace(confusion) / confusion.sum(), latent_r2=r2(x, x_mapped), emission_r2=r2(y, y_hat),
                converged=model.fit_converged, fit_seconds=fit_seconds)


def style():
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight"})


def title_legend(ax, handles, labels):
    """A one-row legend at the right end of the title line."""
    ax.legend(handles, labels, ncols=len(labels), loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.15,
              handlelength=1.4, handletextpad=0.5, columnspacing=1.0)


def make_figure(r):
    style()
    seq = int(np.argmax([(np.diff(zs) != 0).sum() for zs in r["z"]]))   # the sequence with the most switches
    t = np.arange(T)
    fig = plt.figure(figsize=(9, 7.4), layout="constrained")
    grid = fig.add_gridspec(4, 2, width_ratios=(2.3, 1), height_ratios=(1.1, 0.45, 1, 1.2))
    ax_raw = fig.add_subplot(grid[0, 0])
    ax_z = fig.add_subplot(grid[1, 0], sharex=ax_raw)
    ax_x = fig.add_subplot(grid[2, 0], sharex=ax_raw)
    ax_y = fig.add_subplot(grid[3, 0], sharex=ax_raw)
    right = grid[:, 1].subgridspec(2, 1, height_ratios=(1.5, 1))
    ax_obj = fig.add_subplot(right[0])
    ax_cm = fig.add_subplot(right[1])

    # Raw emissions
    image = ax_raw.imshow(r["y"][seq].T, aspect="auto", cmap="viridis", interpolation="nearest",
                          extent=(-0.5, T - 0.5, D + 0.5, 0.5))
    ax_raw.set(ylabel="Channel", yticks=[1, 5, 10], title=f"Raw emissions (sequence {seq + 1} of {B})")
    fig.colorbar(image, ax=ax_raw, pad=0.01, aspect=12, label="Value")
    ax_raw.tick_params(labelbottom=False)

    # Discrete states, true above inferred
    strips = np.stack([r["z"][seq], r["z_hat"][seq]])
    ax_z.imshow(strips, aspect="auto", cmap=ListedColormap(STATE_COLORS), vmin=-0.5, vmax=K - 0.5,
                interpolation="nearest", extent=(-0.5, T - 0.5, 1.5, -0.5))
    ax_z.set(yticks=[0, 1], yticklabels=["True", "Inferred"], title="Discrete states")
    ax_z.tick_params(labelbottom=False, left=False)
    for side in ("left", "bottom"):
        ax_z.spines[side].set_visible(False)
    title_legend(ax_z, [plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE_COLORS], [f"State {k + 1}" for k in range(K)])

    # Continuous states: true as wide pale lines, inferred (affine-mapped) as thin lines on top
    for i, color in enumerate(LATENT_COLORS):
        ax_x.plot(t, r["x"][seq, :, i], color=color, lw=4, alpha=0.3, solid_capstyle="butt")
        ax_x.plot(t, r["x_mapped"][seq, :, i], color=color, lw=1.0)
        ax_x.annotate(f"$x_{i + 1}$", (T - 1, r["x"][seq, -1, i]), xytext=(4, 0), textcoords="offset points",
                      va="center", color=color, fontsize=11)
    ax_x.set(ylabel="Continuous state", title=f"Continuous states: R² = {r['latent_r2']:.3f}")
    title_legend(ax_x, [Line2D([], [], color="#222222", lw=4, alpha=0.3), Line2D([], [], color="#222222", lw=1.0)],
                 ["True", "Inferred, mapped"])
    ax_x.tick_params(labelbottom=False)

    # Three channels, observed and predicted, stacked
    offsets = -6.0 * np.arange(len(SHOWN_CHANNELS))
    for offset, channel in zip(offsets, SHOWN_CHANNELS):
        center = r["y"][seq, :, channel].mean()
        ax_y.plot(t, r["y"][seq, :, channel] - center + offset, color="#9A9A9A", lw=0.8)
        ax_y.plot(t, r["y_hat"][seq, :, channel] - center + offset, color="#0072B2", lw=1.2)
    ax_y.set(xlabel="Time step", yticks=offsets, yticklabels=[f"Ch. {c + 1}" for c in SHOWN_CHANNELS],
             title=f"Predicted emissions: R² = {r['emission_r2']:.3f}", xlim=(-0.5, T - 0.5))
    ax_y.tick_params(axis="y", length=0)
    ax_y.spines["left"].set_visible(False)
    title_legend(ax_y, [Line2D([], [], color="#9A9A9A", lw=0.8), Line2D([], [], color="#0072B2", lw=1.2)],
                 ["Observed", "Predicted"])

    # Laplace-EM objective per step over iterations, against the true parameters' objective
    iters = np.arange(1, len(r["objective"]) + 1)
    ax_obj.plot(iters, r["objective"], color="#0072B2", lw=1.6)
    ax_obj.axhline(r["true_objective"], color="#222222", lw=1.0, ls=(0, (3, 1.5)))
    ax_obj.annotate("Fitted", (iters[-1], r["objective"][-1]), xytext=(0, 5), textcoords="offset points",
                    ha="right", va="bottom", color="#0072B2", fontsize=10)
    ax_obj.annotate("True model", (iters[-1], r["true_objective"]), xytext=(0, -5), textcoords="offset points",
                    ha="right", va="top", color="#222222", fontsize=10)
    gap = r["true_objective"] - r["objective"][-1]
    ax_obj.set(xlabel="Laplace-EM iteration", ylabel="Objective per step (nats)",
               title="Fit scores as well as\nthe true model" if gap <= 0.005 else
               f"Fit ends {gap:.2f} nats/step\nbelow the true model")
    ax_obj.margins(x=0.02, y=0.12)

    # Steps by true and inferred state, over all sequences; shade = share of the true state's steps
    share = r["confusion"] / r["confusion"].sum(axis=1, keepdims=True)
    ax_cm.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(K):
        for j in range(K):
            ax_cm.text(j, i, f"{r['confusion'][i, j]}", ha="center", va="center", fontsize=10,
                       color="white" if share[i, j] > 0.6 else "black")
    ax_cm.set(xticks=range(K), yticks=range(K), xticklabels=range(1, K + 1), yticklabels=range(1, K + 1),
              xlabel="Inferred state", ylabel="True state",
              title=f"{100 * r['accuracy']:.1f}% of steps match\n(steps, all {B} sequences)")
    for side in ("left", "bottom"):
        ax_cm.spines[side].set_visible(False)
    ax_cm.tick_params(length=0)
    return fig


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "slds_toy_recovery.png"
    results = run()
    fig = make_figure(results)
    fig.savefig(out)
    print(f"accuracy {results['accuracy']:.4f}, latent R2 {results['latent_r2']:.4f}, emission R2 "
          f"{results['emission_r2']:.4f}, objective/step {results['objective'][-1]:.4f} vs true "
          f"{results['true_objective']:.4f}, ELBO/step {results['final_elbo']:.4f} vs true {results['true_elbo']:.4f}, "
          f"converged {results['converged']}, fit {results['fit_seconds']:.0f} s -> {out}")
