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


# Hiperparámetros compartidos por todas las propuestas (única fuente de verdad).
# `device` y `seed` son propios de cada run, así que build_agent() los añade abajo.
# target_update_interval=1 junto con tau=0.01 da un soft update (Polyak) en cada
# paso. La pérdida por defecto de DQN es Huber (smooth_l1).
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
    verbose=1,  # vuelca el progreso de SB3 a stdout.txt
)


def make_env(env_name="Acrobot-v1", seed=None, monitor_dir=None, tag="env"):
    """Crea un entorno Acrobot-v1 envuelto en Monitor.

    Recompensa nativa (-1/paso): sin reward clipping ni apilado de frames (el
    estado de 6 valores ya es de Markov). Monitor registra recompensa y longitud
    por episodio.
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


# Helpers de TD compartidos por las variantes basadas en Double DQN (P2, P3, P4).
def double_dqn_target(model, replay_data):
    """Target de Double DQN: la red online elige la acción siguiente y la red target
    la evalúa. Ese desacoplo reduce la sobreestimación del operador max."""
    with th.no_grad():
        next_actions = model.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
        next_q = model.q_net_target(replay_data.next_observations).gather(1, next_actions)
        target_q = replay_data.rewards + (1 - replay_data.dones) * model.gamma * next_q
    return target_q


def current_q_values(model, replay_data):
    """Q(s, a) de la red online para las acciones realmente tomadas."""
    return model.q_net(replay_data.observations).gather(1, replay_data.actions.long())


# P1 - DQN base: DQN de SB3 con MlpPolicy, sin código propio (ver build_agent). Es
# la referencia con la que se comparan el resto de propuestas.


# P2 - Double DQN (solo cambia train() respecto a DQN de SB3).
class DoubleDQN(DQN):
    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            target_q = double_dqn_target(self, replay_data)
            current_q = current_q_values(self, replay_data)
            loss = F.smooth_l1_loss(current_q, target_q)  # pérdida de Huber (delta=1)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", float(np.mean(losses)))


# P3 - Dueling Double DQN. Red dueling: Q(s,a) = V(s) + [A(s,a) - mean_a A(s,a)].
class DuelingQNetwork(QNetwork):
    """QNetwork de SB3 con cabeza dueling.

    Un tronco MLP compartido alimenta dos cabezas lineales:
      - value_head:      V(s)      -> shape [batch, 1]
      - advantage_head:  A(s, a)   -> shape [batch, n_actions]
    Se recombinan como Q(s,a) = V(s) + (A(s,a) - mean_a A(s,a)). Restar la ventaja
    media elimina la ambigüedad de identificabilidad entre V y A.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        n_actions = int(self.action_space.n)
        hidden_sizes = list(self.net_arch) if self.net_arch else [64, 64]

        # Tronco compartido: features -> capas ocultas con activación.
        layers = []
        in_dim = self.features_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(self.activation_fn())
            in_dim = hidden
        self.shared = nn.Sequential(*layers)

        # Dos cabezas sobre el tronco.
        self.value_head = nn.Linear(in_dim, 1)
        self.advantage_head = nn.Linear(in_dim, n_actions)

        # Anulamos la cabeza lineal por defecto del padre; devolvemos Q en forward().
        self.q_net = nn.Identity()

    def forward(self, obs):
        features = self.extract_features(obs, self.features_extractor)  # solo aplana
        hidden = self.shared(features)
        value = self.value_head(hidden)
        advantage = self.advantage_head(hidden)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class DuelingDQNPolicy(DQNPolicy):
    """Política DQN que construye su red Q como una DuelingQNetwork."""

    def make_q_net(self):
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return DuelingQNetwork(**net_args).to(self.device)


# P3 reutiliza el train() de DoubleDQN: abajo es DoubleDQN(DuelingDQNPolicy, ...).


# P4 - PER + Dueling + Double DQN.
class PrioritizedSamples:
    """Un batch muestreado de PER. Se deja como clase normal (no NamedTuple) para
    que siga siendo seguro con cloudpickle si un modelo guardado referencia este
    buffer."""

    def __init__(self, observations, actions, next_observations, dones, rewards,
                 weights, indices):
        self.observations = observations
        self.actions = actions
        self.next_observations = next_observations
        self.dones = dones
        self.rewards = rewards
        self.weights = weights    # pesos de importance sampling
        self.indices = indices    # índices muestreados, para actualizar prioridades


class PrioritizedReplayBuffer(ReplayBuffer):
    """Buffer que muestrea las transiciones en proporción a su error TD, de modo que
    las transiciones "sorprendentes" se repiten más a menudo."""

    def __init__(self, *args, alpha=0.6, beta0=0.4, beta_steps=100_000, eps=1e-6, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.n_envs == 1
        assert not self.optimize_memory_usage
        self.alpha = alpha        # cuánto pesa la prioridad (0 = uniforme)
        self.beta0 = beta0        # corrección de importance sampling inicial
        self.beta_steps = beta_steps
        self.eps = eps            # mantiene toda prioridad > 0
        self.priorities = np.zeros((self.buffer_size,), dtype=np.float32)
        self.max_priority = 1.0
        self._sample_step = 0

    def add(self, *args, **kwargs):
        idx = self.pos
        super().add(*args, **kwargs)
        self.priorities[idx] = self.max_priority  # las nuevas entran con prioridad máx.

    def _current_beta(self):
        # beta crece linealmente de beta0 a 1.0 en beta_steps muestreos.
        progress = self._sample_step / self.beta_steps
        return min(1.0, self.beta0 + (1.0 - self.beta0) * progress)

    def sample(self, batch_size, env=None):
        n_stored = self.buffer_size if self.full else self.pos

        # P(i) proporcional a priority ** alpha.
        scaled = self.priorities[:n_stored] ** self.alpha
        probs = scaled / scaled.sum()
        indices = np.random.choice(n_stored, size=batch_size, p=probs)

        # Pesos de importance sampling, con beta acercándose a 1.0.
        self._sample_step += 1
        beta = self._current_beta()
        weights = (n_stored * probs[indices]) ** (-beta)
        weights = (weights / weights.max()).astype(np.float32)

        # Recogemos la transición (n_envs == 1, así que la columna del env es 0).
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
    """Double DQN sobre un replay priorizado: la pérdida de Huber se pondera con los
    pesos de importance sampling y, tras cada paso, se refrescan las prioridades
    muestreadas con el nuevo error TD."""

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)

            target_q = double_dqn_target(self, replay_data)
            current_q = current_q_values(self, replay_data)
            td_errors = current_q - target_q

            # Pérdida de Huber por muestra, ponderada por los pesos de importance sampling.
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


# Fábrica de agentes: construir para ENTRENAR, recargar para TEST.
def build_agent(name, env, device="cpu", seed=123, total_steps=60_000):
    """Devuelve un agente recién construido para una propuesta (para ENTRENAR)."""
    common = dict(COMMON, device=device, seed=seed)  # añade los valores por run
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


# Clase con la que se RECARGA cada modelo guardado (celdas de test/gráficas/vídeo).
AGENT_CLASSES = {
    "P1_DQN_base": DQN,
    "P2_Double_DQN": DoubleDQN,
    "P3_Dueling_Double_DQN": DoubleDQN,
    "P4_PER_Dueling_Double": PERDQN,
}


def agent_class(name):
    """Devuelve la clase que recarga el modelo guardado `name` (o None si no existe)."""
    return AGENT_CLASSES.get(name)
