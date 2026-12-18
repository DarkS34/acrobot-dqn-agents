"""Load the files written by the training workers.

Both backends save the same files in results/<backend>/<variant>/seed_<seed>/, so nothing
here depends on the library that trained the agent:

    episodes.csv       reward (r), length (l) and elapsed seconds (t) of each training episode
    evaluations.npz    greedy evaluation every 5,000 steps (timesteps, results)
    test_rewards.npy   reward of the 100 greedy test episodes of the final policy
"""
import numpy as np
import pandas as pd

from .experiment import BACKENDS, EXPERIMENT, LABELS, run_dir

SEEDS = EXPERIMENT["seeds"]
THRESHOLD = EXPERIMENT["reward_threshold"]


def load_episodes(backend, variant, seed):
    """Training episodes of a run as a DataFrame."""
    return pd.read_csv(run_dir(backend, variant, seed) / "episodes.csv", comment="#")


def load_evaluations(backend, variant, seed):
    """Periodic evaluation of a run: (timesteps, mean reward)."""
    with np.load(run_dir(backend, variant, seed) / "evaluations.npz") as data:
        return data["timesteps"], data["results"].mean(axis=1)


def test_means(backend, variant):
    """Mean test reward of each seed, as a Series indexed by seed."""
    return pd.Series({seed: np.load(run_dir(backend, variant, seed) / "test_rewards.npy").mean()
                      for seed in SEEDS}, name=variant)


def smooth(values, window=25):
    """Moving average."""
    return np.convolve(values, np.ones(window) / window, mode="valid")


def aggregate(curves):
    """Mean and std across seeds, trimming the curves to the shortest one."""
    length = min(map(len, curves))
    stacked = np.stack([curve[:length] for curve in curves])
    return stacked.mean(axis=0), stacked.std(axis=0)


def summary(*backends):
    """Final test results: one row per backend and variant."""
    rows = []
    for backend in backends or BACKENDS:
        for variant in BACKENDS[backend]:
            means = test_means(backend, variant)
            rows.append({
                "Backend": backend,
                "Variant": LABELS[variant],
                "Mean": means.mean(),
                "Std": means.std(ddof=0),
                "Best seed": means.max(),
                "Worst seed": means.min(),
                f"Passes {THRESHOLD}": "yes" if means.mean() >= THRESHOLD else "no",
            })
    return pd.DataFrame(rows).set_index(["Backend", "Variant"]).round(2)


def best_run(backend):
    """(variant, seed, mean test reward) of the best single run of a backend."""
    runs = [(variant, seed, mean) for variant in BACKENDS[backend]
            for seed, mean in test_means(backend, variant).items()]
    return max(runs, key=lambda run: run[2])
