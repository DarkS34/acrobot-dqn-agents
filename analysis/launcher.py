"""Train every run of a backend in parallel, one subprocess per (variant, seed).

    uv run acrobot-train sb3
    uv run acrobot-train keras_rl2 --jobs 4 --output my_results
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from tqdm import tqdm

from .experiment import BACKENDS, EXPERIMENT, RESULTS, ROOT, backend_python, run_dir


def read_progress(out):
    """Last step reported by a worker (0 if it has not started yet)."""
    try:
        return int((out / "progress.txt").read_text().split("/")[0])
    except (OSError, ValueError):
        return 0


def train(backend, variants, seeds, steps, jobs, results):
    """Run the workers, at most `jobs` at a time, and return the runs that failed."""
    runs = {(v, s): run_dir(backend, v, s, results).resolve() for v in variants for s in seeds}
    existing = [out for out in runs.values() if out.exists()]
    if existing:
        sys.exit(f"{len(existing)} of these runs already exist (e.g. {existing[0]}).\n"
                 "Delete them or choose another folder with --output.")

    python = backend_python(backend)
    cores = os.cpu_count() or 1
    jobs = min(jobs or cores, len(runs))
    threads = max(1, cores // jobs)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               PYTHONUNBUFFERED="1")
    print(f"{len(runs)} runs of {steps:,} steps, {jobs} at a time, {threads} thread(s) each")

    pending, running, failed = list(runs), {}, []
    bars = {key: tqdm(total=steps, position=i, desc=f"{key[0]:<22} seed={key[1]}", unit="step")
            for i, key in enumerate(runs)}
    try:
        while pending or running:
            while pending and len(running) < jobs:
                key = pending.pop(0)
                out = runs[key]
                out.mkdir(parents=True)
                with open(out / "train.log", "w") as log:
                    running[key] = subprocess.Popen(
                        [python, ROOT / backend / "train.py", "--variant", key[0],
                         "--seed", str(key[1]), "--output-dir", out,
                         "--steps", str(steps), "--threads", str(threads)],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
            for key, process in list(running.items()):
                code = process.poll()
                done = steps if code == 0 else read_progress(runs[key])
                bars[key].update(max(0, done - bars[key].n))
                if code is not None:
                    del running[key]
                    bars[key].set_postfix_str("done" if code == 0 else "FAILED")
                    if code != 0:
                        failed.append(runs[key])
            time.sleep(0.5)
    finally:
        for process in running.values():
            process.terminate()
        for bar in bars.values():
            bar.close()
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("--variants", nargs="+", help="default: all of them")
    parser.add_argument("--seeds", nargs="+", type=int, default=EXPERIMENT["seeds"])
    parser.add_argument("--steps", type=int, default=EXPERIMENT["total_steps"])
    parser.add_argument("--jobs", type=int, help="parallel runs (default: CPU cores)")
    parser.add_argument("--output", type=Path, default=RESULTS, help="default: results/")
    args = parser.parse_args()
    variants = args.variants or BACKENDS[args.backend]
    if unknown := set(variants) - set(BACKENDS[args.backend]):
        parser.error(f"{args.backend} has no variant {', '.join(sorted(unknown))}; "
                     f"choose from {', '.join(BACKENDS[args.backend])}")

    failed = train(args.backend, variants, args.seeds, args.steps, args.jobs, args.output)
    if failed:
        sys.exit("Failed runs, check their logs:\n" +
                 "\n".join(f"  {out / 'train.log'}" for out in failed))


if __name__ == "__main__":
    main()
