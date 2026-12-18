"""Train ONE run (variant, seed) with Stable-Baselines3 and test the final policy.

`uv run acrobot-train sb3` launches every run in parallel; this is its worker.
"""
import argparse
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.utils import set_random_seed

from agents import EXPERIMENT, VARIANTS, build_agent, make_env


class ProgressWriter(BaseCallback):
    """Write "<step>/<total>" to progress.txt so the launcher can draw a progress bar."""

    def __init__(self, path, total, every=500):
        super().__init__()
        self.path, self.total, self.every = Path(path), total, every

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            # Write and replace: the launcher must never read a half-written file.
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(f"{self.num_timesteps}/{self.total}\n")
            try:
                tmp.replace(self.path)
            except PermissionError:
                pass  # Windows: the launcher is reading it right now; the next write will do
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=EXPERIMENT["total_steps"])
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    th.set_num_threads(args.threads)
    set_random_seed(args.seed)

    env = make_env(args.seed, monitor_file=str(out / "episodes"))
    eval_env = make_env(args.seed + 100)
    agent = build_agent(args.variant, env, args.seed, args.steps, verbose=1)

    agent.learn(total_timesteps=args.steps, log_interval=10, callback=[
        EvalCallback(eval_env, log_path=str(out), eval_freq=EXPERIMENT["eval_every"],
                     n_eval_episodes=EXPERIMENT["eval_episodes"], verbose=0),
        ProgressWriter(out / "progress.txt", args.steps),
    ])
    agent.save(out / "model.zip")
    env.close()
    (out / "episodes.monitor.csv").replace(out / "episodes.csv")  # Monitor forces its suffix

    rewards, _ = evaluate_policy(agent, make_env(args.seed + 999),
                                 n_eval_episodes=EXPERIMENT["test_episodes"],
                                 return_episode_rewards=True)
    np.save(out / "test_rewards.npy", rewards)
    print(f"{args.variant} seed={args.seed}: test {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")


if __name__ == "__main__":
    main()
