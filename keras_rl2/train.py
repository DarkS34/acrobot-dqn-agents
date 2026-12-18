"""Train ONE run (variant, seed) with Keras-RL2 and test the final policy.

`uv run acrobot-train keras_rl2` launches every run in parallel; this is its worker.
"""
import argparse
import csv
import os
import random
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from rl.callbacks import Callback

from agents import EXPERIMENT, VARIANTS, build_agent, greedy_evaluate, make_env

# Mid-training checkpoints, used to film how the policy improves.
CHECKPOINT_VARIANT = "P3_Dueling_Double_DQN"
CHECKPOINT_STEPS = (50_000, 150_000)


class ProgressWriter(Callback):
    """Write "<step>/<total>" to progress.txt so the launcher can draw a progress bar."""

    def __init__(self, path, total, every=500):
        super().__init__()
        self.path, self.total, self.every = Path(path), total, every
        self.steps = 0

    def _dump(self, step):
        # Write and replace: the launcher must never read a half-written file.
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(f"{step}/{self.total}\n")
        try:
            tmp.replace(self.path)
        except PermissionError:
            pass  # Windows: the launcher is reading it right now; the next write will do

    def on_step_end(self, step, logs=None):
        self.steps += 1
        if self.steps % self.every == 0:
            self._dump(self.steps)


class EpisodeLogger(Callback):
    """Log the reward, length and elapsed seconds of every episode to a CSV."""

    def __init__(self, path):
        super().__init__()
        self.path = path

    def on_train_begin(self, logs=None):
        self.start = time.time()
        self.file = open(self.path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["r", "l", "t"])

    def on_episode_end(self, episode, logs=None):
        self.writer.writerow([logs["episode_reward"], logs["nb_episode_steps"],
                              round(time.time() - self.start, 6)])
        self.file.flush()

    def on_train_end(self, logs=None):
        self.file.close()


class PeriodicEvaluation(Callback):
    """Run greedy episodes in a separate environment every `every` steps."""

    def __init__(self, env, path, every, n_episodes):
        super().__init__()
        self.env, self.path, self.every, self.n_episodes = env, path, every, n_episodes
        self.steps, self.timesteps, self.results = 0, [], []

    def on_step_end(self, step, logs=None):
        self.steps += 1
        if self.steps % self.every == 0:
            self.timesteps.append(self.steps)
            self.results.append(greedy_evaluate(self.model, self.env, self.n_episodes))

    def on_train_end(self, logs=None):
        np.savez(self.path, timesteps=np.array(self.timesteps), results=np.array(self.results))


class WeightCheckpoints(Callback):
    """Save the weights at the given steps."""

    def __init__(self, output_dir, at_steps):
        super().__init__()
        self.output_dir, self.at_steps, self.steps = output_dir, set(at_steps), 0

    def on_step_end(self, step, logs=None):
        self.steps += 1
        if self.steps in self.at_steps:
            self.model.save_weights(str(self.output_dir / f"weights_step{self.steps}.h5f"),
                                    overwrite=True)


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

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    tf.config.threading.set_inter_op_parallelism_threads(args.threads)
    random.seed(args.seed)  # Keras-RL2 samples its replay memory with `random`
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    env = make_env(args.seed)
    eval_env = make_env(args.seed + 100)
    agent = build_agent(args.variant, env)

    callbacks = [
        ProgressWriter(out / "progress.txt", args.steps),
        EpisodeLogger(out / "episodes.csv"),
        PeriodicEvaluation(eval_env, out / "evaluations.npz",
                           EXPERIMENT["eval_every"], EXPERIMENT["eval_episodes"]),
    ]
    if args.variant == CHECKPOINT_VARIANT:
        callbacks.append(WeightCheckpoints(out, CHECKPOINT_STEPS))
    agent.fit(env, nb_steps=args.steps, visualize=False, verbose=0, callbacks=callbacks)
    agent.save_weights(str(out / "weights.h5f"), overwrite=True)

    rewards = greedy_evaluate(agent, make_env(args.seed + 999), EXPERIMENT["test_episodes"])
    np.save(out / "test_rewards.npy", rewards)
    print(f"{args.variant} seed={args.seed}: test {rewards.mean():.2f} +/- {rewards.std():.2f}")


if __name__ == "__main__":
    main()
