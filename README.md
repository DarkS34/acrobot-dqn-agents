# DQN agents for Acrobot-v1

Four variants of Deep Q-Networks that learn to swing up a two-link pendulum, implemented with two libraries, **Keras-RL2** and **Stable-Baselines3**, and compared under the same hyperparameters and seeds.

<p align="center">
  <img src="videos/best_agent.gif" width="400" alt="The Acrobot swings back and forth until its tip crosses the target line">
  <br>
  <em>The best agent reaches the goal in 62 steps. The motor only acts on the joint between the two links.</em>
</p>

## Results

The goal in [Acrobot-v1](https://gymnasium.farama.org/environments/classic_control/acrobot/) is to lift the tip above the line as fast as possible. The reward is −1 per step, and the target is a mean reward of at least **−100** over 100 test episodes. Every variant beats it:

| Variant | Keras-RL2 | Stable-Baselines3 |
|---|---|---|
| DQN | −66.2 ± 5.9 | −80.1 ± 3.5 |
| Double DQN | −67.3 ± 2.8 | −81.3 ± 7.1 |
| Dueling Double DQN | **−64.5 ± 1.7** | −77.0 ± 2.1 |
| PER + Dueling Double DQN | not implemented | **−73.6 ± 3.4** |

*Mean ± std over 6 seeds, 200,000 training steps each.*

- Dueling networks give the most stable results across seeds, and prioritized replay the best mean in SB3. Double DQN alone does not help in an environment this small.
- The library matters more than the variant: with the main hyperparameters matched, Keras-RL2 ends up 12 to 16 points ahead. The [comparison notebook](notebooks/03_comparison.ipynb) discusses why.

## Project structure

The two libraries need incompatible versions of NumPy and Gym, so each one is an independent project with its own environment. Both read the same configuration and write the same result files, which is all the analysis needs to know about them.

```
├── experiment.json      Hyperparameters, seeds and variants shared by both libraries
├── keras_rl2/           Keras-RL2 project (TensorFlow 2.12)
│   ├── agents.py          network and agents
│   ├── train.py           trains one run
│   ├── evaluate.py        tests the saved weights again
│   └── record.py          renders an episode
├── sb3/                 Stable-Baselines3 project (PyTorch)
│   ├── agents.py          Double DQN, dueling network and prioritized replay
│   ├── train.py           trains one run
│   └── evaluate.py        tests the saved models again
├── analysis/            Parallel launcher, result loading, plots and videos
├── notebooks/
│   ├── 01_keras_rl2.ipynb    the environment and the Keras-RL2 agents
│   ├── 02_sb3.ipynb          the Stable-Baselines3 agents
│   └── 03_comparison.ipynb   results, discussion and conclusions
├── results/             results/<library>/<variant>/seed_<n>/ (trained weights included)
└── videos/
```

## Getting started

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs the right Python version and every dependency.

```
git clone https://github.com/DarkS34/acrobot-dqn-agents
cd acrobot-dqn-agents
uv sync
```

Then open the notebooks with the `.venv` kernel. They use the trained runs in `results/`, so nothing has to be trained first.

### Training

```
uv run acrobot-train sb3 --output my_results
uv run acrobot-train keras_rl2 --output my_results
```

This trains every variant and seed in parallel, one process per CPU core. The environment of each library is created the first time it is used. Use `--variants`, `--seeds`, `--steps` and `--jobs` to train less; `--output` keeps the runs in this repository from being mixed with yours.

SB3 runs are reproducible given the seed. Keras-RL2 runs are not exactly: it updates the online and target networks in no fixed order, so results vary slightly even with the same seed.

### Testing the saved agents

```
uv run --directory sb3 evaluate.py
uv run --directory keras_rl2 evaluate.py
```

### Recording the videos

```
uv run acrobot-video
```

## Authors

Developed by Oleksandr Yatsentyuk, David Bouzas i Morales, Marcos Quintas Perez and Domingo Jimenez Liebana as the final project of the Reinforcement Learning course of a master's degree at Universidad Internacional de Valencia (VIU).
