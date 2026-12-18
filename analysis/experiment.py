"""Shared experiment definition: configuration, paths and backend interpreters."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VIDEOS = ROOT / "videos"

EXPERIMENT = json.loads((ROOT / "experiment.json").read_text(encoding="utf-8"))
BACKENDS = EXPERIMENT["backends"]  # backend -> its variants
LABELS = EXPERIMENT["variants"]  # variant -> readable name
BACKEND_NAMES = {"keras_rl2": "Keras-RL2", "sb3": "Stable-Baselines3"}


def run_dir(backend, variant, seed, results=RESULTS):
    """Folder with every file of a run."""
    return Path(results) / backend / variant / f"seed_{seed}"


def backend_python(backend):
    """Install the backend's environment if needed and return its Python interpreter."""
    project = ROOT / backend
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    subprocess.run(["uv", "sync", "--frozen", "--quiet"], cwd=project, env=env, check=True)
    return project / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
