"""Render one greedy episode and save its raw frames.

Only the rendering needs this environment; `uv run acrobot-video` calls this script and
then draws the overlay and encodes the result.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # headless rendering

import numpy as np

from agents import VARIANTS, build_agent, make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--episode-seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    env = make_env(args.episode_seed, render_mode="rgb_array")
    agent = build_agent(args.variant, env)
    agent.load_weights(args.weights)
    agent.training = False

    # frames[i] is the state BEFORE actions[i]; the extra last frame is the terminal
    # state, where the tip crosses the target line.
    frames, actions, done, info = [], [], False, {}
    state = env.reset(seed=args.episode_seed)
    while not done:
        frames.append(env.render()[-1])
        actions.append(int(agent.forward(state)))
        state, _, done, info = env.step(actions[-1])
    frames.append(env.render()[-1])

    np.savez_compressed(args.output, frames=np.stack(frames).astype(np.uint8), actions=actions,
                        reached=not info.get("TimeLimit.truncated", False))


if __name__ == "__main__":
    main()
