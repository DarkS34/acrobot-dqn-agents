"""Keras-RL2 agents: DQN, Double DQN and Dueling Double DQN.

Run this file directly to print the Q-network of every variant.
"""
import json
from pathlib import Path

import gym
import numpy as np
from rl.agents import DQNAgent
from rl.memory import SequentialMemory
from rl.policy import EpsGreedyQPolicy, LinearAnnealedPolicy
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers.legacy import Adam

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = json.loads((ROOT / "experiment.json").read_text(encoding="utf-8"))
HP = EXPERIMENT["hyperparameters"]

# Keras-RL2 ships both techniques, so each variant is just a pair of flags.
VARIANTS = {
    "P1_DQN_base": dict(enable_double_dqn=False, enable_dueling_network=False),
    "P2_Double_DQN": dict(enable_double_dqn=True, enable_dueling_network=False),
    "P3_Dueling_Double_DQN": dict(enable_double_dqn=True, enable_dueling_network=True),
}


def make_env(seed, **kwargs):
    """Create a seeded Acrobot-v1 environment (classic gym).

    Native reward (-1/step), no clipping and no frame stacking: the 6-value state is
    already Markovian.
    """
    env = gym.make(EXPERIMENT["env_id"], **kwargs)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def build_model(env):
    """MLP approximating Q(s, .): 6 -> 128 -> 128 -> 64 -> 3.

    In the dueling variant Keras-RL2 replaces the last layer with the value and
    advantage heads.
    """
    return Sequential([
        Flatten(input_shape=(1,) + env.observation_space.shape),
        Dense(128, activation="relu"),
        Dense(128, activation="relu"),
        Dense(64, activation="relu"),
        Dense(env.action_space.n, activation="linear"),
    ])


def build_agent(variant, env):
    """Build the compiled agent of a variant; only the two technique flags differ."""
    agent = DQNAgent(
        model=build_model(env),
        nb_actions=env.action_space.n,
        memory=SequentialMemory(limit=HP["buffer_size"], window_length=1),
        # Exploration while training; tests use Keras-RL2's default greedy policy, so
        # value_test (a required argument) never comes into play.
        policy=LinearAnnealedPolicy(
            EpsGreedyQPolicy(), attr="eps",
            value_max=HP["epsilon_start"], value_min=HP["epsilon_end"], value_test=0.0,
            nb_steps=HP["epsilon_decay_steps"],
        ),
        batch_size=HP["batch_size"],
        gamma=HP["gamma"],
        nb_steps_warmup=HP["warmup_steps"],
        target_model_update=HP["target_tau"],  # < 1 means a soft update at every step
        **VARIANTS[variant],
    )
    agent.compile(Adam(learning_rate=HP["learning_rate"]), metrics=["mae"])
    return agent


def greedy_evaluate(agent, env, n_episodes):
    """Return the total reward of `n_episodes` greedy episodes.

    The agent runs in test mode, so its replay memory is left untouched.
    """
    was_training, agent.training = agent.training, False
    rewards = []
    for _ in range(n_episodes):
        state, done, total = env.reset(), False, 0.0
        agent.reset_states()
        while not done:
            state, reward, done, _ = env.step(agent.forward(state))
            total += reward
        rewards.append(total)
    agent.training = was_training
    return np.array(rewards, dtype=np.float64)


if __name__ == "__main__":
    for name in VARIANTS:
        print(f"\n{name}")
        build_agent(name, make_env(seed=0)).model.summary()
