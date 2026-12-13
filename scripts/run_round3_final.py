"""Reproduce frozen final training, safely resuming complete matching folds."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--component")
    parser.add_argument("--no-aggregate", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.n_jobs < 1:
        parser.error("workers and n-jobs must be positive")
    out = ROOT / "outputs/round3"
    recipe_path = out / "final_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    recipe_hash = digest(recipe_path)
    for name, expected in recipe["data_sha256"].items():
        if digest(ROOT / "data" / name) != expected:
            raise ValueError("Competition data fingerprint changed: " + name)
    selected = [spec for spec in recipe["components"] if args.component is None or args.component == spec["name"]]
    if not selected:
        parser.error("Unknown component")
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    jobs = [(spec["name"], str(fold)) for spec in selected for fold in [*range(recipe["folds"]), "full"]]

    def run(job):
        component, fold = job
        directory = out / "cv" / component / ("full" if fold == "full" else "fold_" + fold)
        if (directory / "metrics.json").is_file():
            record = json.loads((directory / "metrics.json").read_text())
            assert record["recipe_sha256"] == recipe_hash
            assert (directory / "test_predictions.csv").is_file()
            print("Reuse complete", component, fold, flush=True)
            return
        command = [sys.executable, str(ROOT / "scripts/cross_validate_round3.py"), "--component", component,
                   "--fold", fold, "--n-jobs", str(args.n_jobs)]
        with (logs / f"cv_{component}_{fold}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print("Finished", component, fold, flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))
    if not args.no_aggregate:
        subprocess.run([sys.executable, str(ROOT / "scripts/aggregate_round3.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
