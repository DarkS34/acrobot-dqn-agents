"""Comparison plots. They all take backend names, so they work for either library."""
import matplotlib.pyplot as plt
import numpy as np

from .experiment import BACKEND_NAMES, BACKENDS, EXPERIMENT, LABELS
from .results import (SEEDS, THRESHOLD, aggregate, load_episodes, load_evaluations, smooth,
                      test_means)

# Colour-blind safe order; a variant keeps its colour in every plot.
COLORS = dict(zip(LABELS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
INK, MUTED = "#191919", "#666666"


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def _curve(ax, x, curves, variant):
    """Mean line with a +/- std band across seeds."""
    mean, std = aggregate(curves)
    x = x[:len(mean)] if x is not None else np.arange(len(mean))
    ax.plot(x, mean, color=COLORS[variant], linewidth=2, label=LABELS[variant])
    ax.fill_between(x, mean - std, mean + std, color=COLORS[variant], alpha=0.12, linewidth=0)


def _threshold(ax):
    ax.axhline(THRESHOLD, color=INK, linewidth=1, linestyle="--",
               label=f"Target ({THRESHOLD})")


def plot_training(backend):
    """Reward and length of the training episodes (moving average over 25 episodes)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for variant in BACKENDS[backend]:
        episodes = [load_episodes(backend, variant, seed) for seed in SEEDS]
        _curve(axes[0], None, [smooth(df["r"]) for df in episodes], variant)
        _curve(axes[1], None, [smooth(df["l"]) for df in episodes], variant)
    _style(axes[0], "Reward per training episode", "Episode", "Reward")
    _style(axes[1], "Steps per training episode (lower is better)", "Episode", "Steps")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"{BACKEND_NAMES[backend]}: mean ± std over {len(SEEDS)} seeds", color=INK)
    return fig


def plot_evaluations(*backends):
    """Greedy evaluation during training, one panel per backend."""
    fig, axes = plt.subplots(1, len(backends), figsize=(6 * len(backends) + 2, 4.4),
                             sharey=True, squeeze=False, layout="constrained")
    for ax, backend in zip(axes[0], backends):
        for variant in BACKENDS[backend]:
            runs = [load_evaluations(backend, variant, seed) for seed in SEEDS]
            _curve(ax, runs[0][0], [rewards for _, rewards in runs], variant)
        _threshold(ax)
        _style(ax, BACKEND_NAMES[backend], "Training steps")
        ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}k")
        ax.legend(frameon=False, loc="lower right")
    axes[0][0].set_ylabel("Mean reward", color=MUTED)
    fig.suptitle(f"Greedy evaluation during training, mean ± std over {len(SEEDS)} seeds",
                 color=INK)
    return fig


def plot_test(*backends):
    """Final test: one dot per seed, with the mean of each variant labelled."""
    fig, axes = plt.subplots(1, len(backends), figsize=(5.5 * len(backends) + 2, 4.4),
                             sharey=True, squeeze=False, layout="constrained",
                             width_ratios=[len(BACKENDS[b]) for b in backends])
    for ax, backend in zip(axes[0], backends):
        variants = BACKENDS[backend]
        for x, variant in enumerate(variants):
            means = test_means(backend, variant)
            ax.scatter(np.full(len(means), x), means, s=55, color=COLORS[variant],
                       edgecolor="white", linewidth=1.5, zorder=3)
            ax.hlines(means.mean(), x - 0.2, x + 0.2, color=INK, linewidth=2, zorder=2)
            ax.annotate(f"{means.mean():.1f}", (x + 0.24, means.mean()), va="center", color=INK)
        _threshold(ax)
        _style(ax, BACKEND_NAMES[backend])
        ax.set_xticks(range(len(variants)),
                      [LABELS[v].replace(" Double", "\nDouble").replace("+ ", "+\n") for v in variants])
        ax.set_xlim(-0.5, len(variants) - 0.3)
    axes[0][0].set_ylabel("Mean test reward", color=MUTED)
    axes[0][0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.04))
    fig.suptitle(f"Final test: each dot is one seed ({EXPERIMENT['test_episodes']} greedy "
                 "episodes), the line is their mean", color=INK)
    return fig
