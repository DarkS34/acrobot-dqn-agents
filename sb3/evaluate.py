"""Test saved SB3 models again and refresh their test_rewards.npy.

Usage: evaluate.py [RUN_DIR ...]   (default: every run in results/sb3)
"""
import sys
from pathlib import Path

import numpy as np
from stable_baselines3.common.evaluation import evaluate_policy

from agents import EXPERIMENT, ROOT, load_agent, make_env


def main():
    runs = [Path(arg).resolve() for arg in sys.argv[1:]]
    for run in runs or sorted((ROOT / "results" / "sb3").glob("*/seed_*")):
        variant, seed = run.parent.name, int(run.name.split("_")[1])
        agent = load_agent(variant, run / "model.zip")
        rewards, _ = evaluate_policy(agent, make_env(seed + 999),
                                     n_eval_episodes=EXPERIMENT["test_episodes"],
                                     return_episode_rewards=True)
        np.save(run / "test_rewards.npy", rewards)
        print(f"{variant:<22} seed={seed:<5} {np.mean(rewards):8.2f} +/- {np.std(rewards):.2f}",
              flush=True)


if __name__ == "__main__":
    main()
