import os

import numpy as np
import gymnasium as gym
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.monitor import Monitor


# Hyperparameters shared by all proposals (single source of truth).
# `device` and `seed` are specific to each run, so build_agent() adds them below.
# target_update_interval=1 together with tau=0.01 gives a soft (Polyak) update at
# every step. DQN's default loss is Huber (smooth_l1).
COMMON = dict(
    learning_rate=5e-4,
    buffer_size=50_000,
    learning_starts=10_000,
    batch_size=32,
    tau=0.01,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    target_update_interval=1,
    exploration_fraction=0.5,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.05,
    max_grad_norm=10.0,
    policy_kwargs=dict(net_arch=[128, 128]),
    verbose=1,  # dumps SB3's progress to stdout.txt
)


def make_env(env_name="Acrobot-v1", seed=None, monitor_dir=None, tag="env"):
    """Create an Acrobot-v1 environment wrapped in Monitor.

    Native reward (-1/step): no reward clipping or frame stacking (the 6-value
    state is already Markovian). Monitor logs the reward and length of each
    episode.
    """
    env = gym.make(env_name)
    monitor_file = None
    if monitor_dir is not None:
        os.makedirs(monitor_dir, exist_ok=True)
        monitor_file = os.path.join(monitor_dir, tag)
    env = Monitor(env, filename=monitor_file)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env


# TD helpers shared by the Double DQN based variants (P2, P3, P4).
def double_dqn_target(model, replay_data):
    """Double DQN target: the online network picks the next action and the target
    network evaluates it. This decoupling reduces the overestimation of the max operator."""
    with th.no_grad():
        next_actions = model.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
        next_q = model.q_net_target(replay_data.next_observations).gather(1, next_actions)
        target_q = replay_data.rewards + (1 - replay_data.dones) * model.gamma * next_q
    return target_q


def current_q_values(model, replay_data):
    """Q(s, a) of the online network for the actions actually taken."""
    return model.q_net(replay_data.observations).gather(1, replay_data.actions.long())


# P1 - DQN base: SB3's DQN with MlpPolicy, no custom code (see build_agent). It is
# the baseline the other proposals are compared against.


# P2 - Double DQN (only train() changes with respect to SB3's DQN).
class DoubleDQN(DQN):
    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            target_q = double_dqn_target(self, replay_data)
            current_q = current_q_values(self, replay_data)
            loss = F.smooth_l1_loss(current_q, target_q)  # Huber loss (delta=1)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))


# P3 - Dueling Double DQN. Dueling network: Q(s,a) = V(s) + [A(s,a) - mean_a A(s,a)].
class DuelingQNetwork(QNetwork):
    """SB3 QNetwork with a dueling head.

    A shared MLP trunk feeds two linear heads:
      - value_head:      V(s)      -> shape [batch, 1]
      - advantage_head:  A(s, a)   -> shape [batch, n_actions]
    They are recombined as Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a)). Subtracting the
    mean advantage removes the identifiability ambiguity between V and A.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_actions = int(self.action_space.n)
        hidden_sizes = list(self.net_arch) if self.net_arch else [64, 64]

        # Shared trunk: features -> hidden layers with activation.
        layers = []
        in_dim = self.features_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(self.activation_fn())
            in_dim = hidden
        self.shared = nn.Sequential(*layers)

        # Two heads on top of the trunk.
        self.value_head = nn.Linear(in_dim, 1)
        self.advantage_head = nn.Linear(in_dim, n_actions)

        # Disable the parent's default linear head; we return Q in forward().
        self.q_net = nn.Identity()

    def forward(self, obs):
        features = self.extract_features(obs, self.features_extractor)  # only flattens
        hidden = self.shared(features)
        value = self.value_head(hidden)
        advantage = self.advantage_head(hidden)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class DuelingDQNPolicy(DQNPolicy):
    """DQN policy that builds its Q-network as a DuelingQNetwork."""

    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


# P3 reuses DoubleDQN's train(): below it is DoubleDQN(DuelingDQNPolicy, ...).


# P4 - PER + Dueling + Double DQN.
class PrioritizedSamples:
    """A batch sampled from PER. Kept as a regular class (not a NamedTuple) so that it
    stays cloudpickle-safe if a saved model references this
    buffer."""

    def __init__(self, observations, actions, next_observations, dones, rewards,
                 weights, indices):
        self.observations = observations
        self.actions = actions
        self.next_observations = next_observations
        self.dones = dones
        self.rewards = rewards
        self.weights = weights    # importance sampling weights
        self.indices = indices    # sampled indices, used to update priorities


class PrioritizedReplayBuffer(ReplayBuffer):
    """Buffer that samples transitions proportionally to their TD error, so that
    "surprising" transitions are replayed more often."""

    def __init__(self, *args, alpha=0.6, beta0=0.4, beta_steps=100_000, eps=1e-6, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_envs == 1
        assert not self.optimize_memory_usage
        self.alpha = alpha        # how much the priority matters (0 = uniform)
        self.beta0 = beta0        # initial importance sampling correction
        self.beta_steps = beta_steps
        self.eps = eps            # keeps every priority > 0
        self.priorities = np.zeros((self.buffer_size,), dtype=np.float32)
        self.max_priority = 1.0
        self._sample_step = 0

    def add(self, *args, **kwargs):
        idx = self.pos
        super().add(*args, **kwargs)
        self.priorities[idx] = self.max_priority  # new ones enter with max priority

    def _current_beta(self):
        # beta grows linearly from beta0 to 1.0 over beta_steps samplings.
        progress = self._sample_step / self.beta_steps
        return min(1.0, self.beta0 + (1.0 - self.beta0) * progress)

    def sample(self, batch_size, env=None):
        n_stored = self.buffer_size if self.full else self.pos

        # P(i) proportional to priority ** alpha.
        scaled = self.priorities[:n_stored] ** self.alpha
        probs = scaled / scaled.sum()
        indices = np.random.choice(n_stored, size=batch_size, p=probs)

        # Importance sampling weights, with beta approaching 1.0.
        self._sample_step += 1
        beta = self._current_beta()
        weights = (n_stored * probs[indices]) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)

        # Gather the transition (n_envs == 1, so the env column is 0).
        e = np.zeros(batch_size, dtype=np.int64)
        dones = self.dones[indices, e] * (1 - self.timeouts[indices, e])
        obs = self.to_torch(self._normalize_obs(self.observations[indices, e, :], env))
        next_obs = self.to_torch(self._normalize_obs(self.next_observations[indices, e, :], env))
        actions = self.to_torch(self.actions[indices, e, :])
        dones = self.to_torch(dones.reshape(-1, 1))
        rewards = self.to_torch(self._normalize_reward(self.rewards[indices, e].reshape(-1, 1), env))
        weights = self.to_torch(weights.reshape(-1, 1))
        return PrioritizedSamples(obs, actions, next_obs, dones, rewards, weights, indices)

    def update_priorities(self, indices, td_errors):
        new_priorities = (np.abs(td_errors).reshape(-1) + self.eps).astype(np.float32)
        self.priorities[indices] = new_priorities
        self.max_priority = max(self.max_priority, float(new_priorities.max()))


class PERDQN(DQN):
    """Double DQN on top of a prioritized replay: the Huber loss is weighted by the
    importance sampling weights and, after each step, the sampled priorities are
    refreshed with the new TD error."""

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            target_q = double_dqn_target(self, replay_data)
            current_q = current_q_values(self, replay_data)
            td_errors = current_q - target_q

            # Per-sample Huber loss, weighted by the importance sampling weights.
            per_sample_loss = F.smooth_l1_loss(current_q, target_q, reduction="none")
            loss = (replay_data.weights * per_sample_loss).mean()
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

            self.replay_buffer.update_priorities(replay_data.indices,
                                                 td_errors.detach().cpu().numpy())

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))


# Agent factory: build for TRAINING, reload for TESTING.
def build_agent(name, env, device="cpu", seed=123, total_steps=60_000):
    """Return a freshly built agent for a proposal (for TRAINING)."""
    common = dict(COMMON, device=device, seed=seed)  # add the per-run values
    if name == "P1_DQN_base":
        return DQN("MlpPolicy", env, **common)
    if name == "P2_Double_DQN":
        return DoubleDQN("MlpPolicy", env, **common)
    if name == "P3_Dueling_Double_DQN":
        return DoubleDQN(DuelingDQNPolicy, env, **common)
    if name == "P4_PER_Dueling_Double":
        return PERDQN(
            DuelingDQNPolicy, env,
            replay_buffer_class=PrioritizedReplayBuffer,
            replay_buffer_kwargs=dict(alpha=0.6, beta0=0.4, beta_steps=total_steps),
            **common)
    raise ValueError(f"Unknown proposal: {name}")


# Class used to RELOAD each saved model (test/plot/video cells).
AGENT_CLASSES = {
    "P1_DQN_base": DQN,
    "P2_Double_DQN": DoubleDQN,
    "P3_Dueling_Double_DQN": DoubleDQN,
    "P4_PER_Dueling_Double": PERDQN,
}


def agent_class(name):
    """Return the class that reloads the saved model `name` (or None if unknown)."""
    return AGENT_CLASSES.get(name)
