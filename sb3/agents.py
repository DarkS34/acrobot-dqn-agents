"""Stable-Baselines3 agents: DQN, Double DQN, Dueling Double DQN and PER.

SB3 only ships plain DQN; the other techniques are implemented here on top of it. Run this
file directly to print the Q-network of every variant.
"""
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = json.loads((ROOT / "experiment.json").read_text(encoding="utf-8"))
HP = EXPERIMENT["hyperparameters"]


def make_env(seed, monitor_file=None):
    """Create a seeded Acrobot-v1 environment wrapped in Monitor.

    Native reward (-1/step), no clipping and no frame stacking: the 6-value state is
    already Markovian. Monitor logs the reward and length of every episode.
    """
    env = Monitor(gym.make(EXPERIMENT["env_id"]), filename=monitor_file)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


# --- Double DQN -----------------------------------------------------------------------


def double_dqn_target(model, batch):
    """TD target where the online network picks the next action and the target network
    evaluates it. Decoupling the two reduces the overestimation of the max operator."""
    with th.no_grad():
        next_actions = model.q_net(batch.next_observations).argmax(dim=1, keepdim=True)
        next_q = model.q_net_target(batch.next_observations).gather(1, next_actions)
        return batch.rewards + (1 - batch.dones) * model.gamma * next_q


class DoubleDQN(DQN):
    """DQN with the Double DQN target. Everything else is SB3's training loop."""

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            target_q = double_dqn_target(self, batch)
            current_q = self.q_net(batch.observations).gather(1, batch.actions.long())
            loss = self.compute_loss(batch, current_q, target_q)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))

    def compute_loss(self, batch, current_q, target_q):
        return F.smooth_l1_loss(current_q, target_q)  # Huber loss, SB3's default


# --- Dueling network ------------------------------------------------------------------


class DuelingQNetwork(QNetwork):
    """Q-network with a shared trunk and two heads, V(s) and A(s, a), recombined as

        Q(s, a) = V(s) + A(s, a) - mean_a A(s, a)

    Subtracting the mean advantage removes the ambiguity between V and A.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layers, in_dim = [], self.features_dim
        for hidden in self.net_arch:
            layers += [nn.Linear(in_dim, hidden), self.activation_fn()]
            in_dim = hidden
        self.shared = nn.Sequential(*layers)
        self.value_head = nn.Linear(in_dim, 1)
        self.advantage_head = nn.Linear(in_dim, int(self.action_space.n))
        self.q_net = nn.Identity()  # drop the parent's single head

    def forward(self, obs):
        hidden = self.shared(self.extract_features(obs, self.features_extractor))
        advantage = self.advantage_head(hidden)
        return self.value_head(hidden) + (advantage - advantage.mean(dim=1, keepdim=True))


class DuelingDQNPolicy(DQNPolicy):
    """DQN policy that uses a DuelingQNetwork."""

    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


# --- Prioritized experience replay ----------------------------------------------------


class PrioritizedSamples:
    """A prioritized batch: the usual transitions plus their weights and buffer indices."""

    def __init__(self, observations, actions, next_observations, dones, rewards,
                 weights, indices):
        self.observations = observations
        self.actions = actions
        self.next_observations = next_observations
        self.dones = dones
        self.rewards = rewards
        self.weights = weights
        self.indices = indices


class PrioritizedReplayBuffer(ReplayBuffer):
    """Replay buffer that samples transitions proportionally to their TD error, so the
    "surprising" ones are replayed more often."""

    def __init__(self, *args, alpha=0.6, beta0=0.4, beta_steps=100_000, eps=1e-6, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_envs == 1 and not self.optimize_memory_usage
        self.alpha = alpha  # how much priorities matter (0 = uniform sampling)
        self.beta0 = beta0  # initial importance sampling correction
        self.beta_steps = beta_steps
        self.eps = eps  # keeps every priority above 0
        self.priorities = np.zeros(self.buffer_size, dtype=np.float32)
        self.max_priority = 1.0
        self._sample_step = 0

    def add(self, *args, **kwargs):
        # New transitions enter with the maximum priority, so each is likely seen once.
        self.priorities[self.pos] = self.max_priority
        super().add(*args, **kwargs)

    def sample(self, batch_size, env=None):
        n_stored = self.size()
        scaled = self.priorities[:n_stored] ** self.alpha
        probs = scaled / scaled.sum()
        indices = np.random.choice(n_stored, size=batch_size, p=probs)

        # Importance sampling weights; beta grows linearly from beta0 to 1.
        self._sample_step += 1
        beta = min(1.0, self.beta0 + (1.0 - self.beta0) * self._sample_step / self.beta_steps)
        weights = (n_stored * probs[indices]) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)

        # Only one environment, so its column is always 0. Truncated episodes do not count
        # as terminal states.
        dones = self.dones[indices, 0] * (1 - self.timeouts[indices, 0])
        rewards = self.rewards[indices, 0].reshape(-1, 1)
        return PrioritizedSamples(
            observations=self.to_torch(self._normalize_obs(self.observations[indices, 0], env)),
            actions=self.to_torch(self.actions[indices, 0]),
            next_observations=self.to_torch(
                self._normalize_obs(self.next_observations[indices, 0], env)),
            dones=self.to_torch(dones.reshape(-1, 1)),
            rewards=self.to_torch(self._normalize_reward(rewards, env)),
            weights=self.to_torch(weights.reshape(-1, 1)),
            indices=indices,
        )

    def update_priorities(self, indices, td_errors):
        priorities = (np.abs(td_errors).reshape(-1) + self.eps).astype(np.float32)
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, float(priorities.max()))


class PERDQN(DoubleDQN):
    """Double DQN on prioritized replay: weights the loss and refreshes the priorities."""

    def compute_loss(self, batch, current_q, target_q):
        td_errors = (current_q - target_q).detach().cpu().numpy()
        self.replay_buffer.update_priorities(batch.indices, td_errors)
        loss = F.smooth_l1_loss(current_q, target_q, reduction="none")
        return (batch.weights * loss).mean()


# --- Variants -------------------------------------------------------------------------

# variant -> (agent class, policy, replay buffer class; None means SB3's default)
VARIANTS = {
    "P1_DQN_base": (DQN, DQNPolicy, None),
    "P2_Double_DQN": (DoubleDQN, DQNPolicy, None),
    "P3_Dueling_Double_DQN": (DoubleDQN, DuelingDQNPolicy, None),
    "P4_PER_Dueling_Double": (PERDQN, DuelingDQNPolicy, PrioritizedReplayBuffer),
}


def build_agent(variant, env, seed, total_steps=EXPERIMENT["total_steps"], verbose=0):
    """Build a fresh agent of a variant, ready to train."""
    agent_class, policy, buffer_class = VARIANTS[variant]
    buffer_kwargs = dict(beta_steps=total_steps) if buffer_class else None
    return agent_class(
        policy, env,
        learning_rate=HP["learning_rate"],
        buffer_size=HP["buffer_size"],
        learning_starts=HP["warmup_steps"],
        batch_size=HP["batch_size"],
        # tau with an update interval of 1 means a soft update at every step.
        tau=HP["target_tau"],
        target_update_interval=1,
        gamma=HP["gamma"],
        train_freq=1,
        gradient_steps=1,
        exploration_fraction=min(1.0, HP["epsilon_decay_steps"] / total_steps),
        exploration_initial_eps=HP["epsilon_start"],
        exploration_final_eps=HP["epsilon_end"],
        max_grad_norm=10.0,
        policy_kwargs=dict(net_arch=[128, 128]),
        replay_buffer_class=buffer_class,
        replay_buffer_kwargs=buffer_kwargs,
        seed=seed,
        device="cpu",  # a tiny MLP trains faster on CPU than on GPU
        verbose=verbose,
    )


def load_agent(variant, path, env=None):
    """Load a saved agent.

    The custom classes are passed explicitly because SB3 pickles them by module path, so
    the saved models would otherwise depend on the name of this file.
    """
    agent_class, policy, buffer_class = VARIANTS[variant]
    classes = dict(policy_class=policy, replay_buffer_class=buffer_class)
    return agent_class.load(path, env=env, device="cpu", custom_objects=classes)


if __name__ == "__main__":
    for name in VARIANTS:
        net = build_agent(name, gym.make(EXPERIMENT["env_id"]), seed=0).q_net
        n_params = sum(p.numel() for p in net.parameters())
        print(f"\n{name}: {n_params:,} parameters\n{net}")
