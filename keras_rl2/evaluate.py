"""Test saved Keras-RL2 weights again and refresh their test_rewards.npy.

Usage: evaluate.py [RUN_DIR ...]   (default: every run in results/keras_rl2)
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from agents import EXPERIMENT, ROOT, build_agent, greedy_evaluate, make_env


def main():
    runs = [Path(arg).resolve() for arg in sys.argv[1:]]
    for run in runs or sorted((ROOT / "results" / "keras_rl2").glob("*/seed_*")):
        variant, seed = run.parent.name, int(run.name.split("_")[1])
        env = make_env(seed + 999)
        agent = build_agent(variant, env)
        agent.load_weights(str(run / "weights.h5f"))
        rewards = greedy_evaluate(agent, env, EXPERIMENT["test_episodes"])
        np.save(run / "test_rewards.npy", rewards)
        print(f"{variant:<22} seed={seed:<5} {rewards.mean():8.2f} +/- {rewards.std():.2f}",
              flush=True)


if __name__ == "__main__":
    main()
