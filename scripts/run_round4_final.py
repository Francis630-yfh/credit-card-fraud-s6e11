"""Run the frozen round-4 folds/full fit, resuming only matching completed jobs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--component")
    args = parser.parse_args()
    if args.workers < 1 or args.n_jobs < 1:
        parser.error("workers and n-jobs must be positive")
    out = ROOT / "outputs/round4"
    path = out / "final_recipe.json"
    recipe_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    recipe = json.loads(path.read_text())
    selected = [s for s in recipe["components"] if s["kind"] != "reference" and (args.component is None or s["name"] == args.component)]
    if not selected:
        parser.error("No matching trainable component")
    (out / "logs").mkdir(exist_ok=True)
    jobs = [(s["name"], str(f)) for s in selected for f in [*range(recipe["folds"]), "full"]]

    def run(job):
        component, fold = job
        directory = out / "cv" / component / ("full" if fold == "full" else "fold_" + fold)
        if (directory / "metrics.json").exists():
            record = json.loads((directory / "metrics.json").read_text())
            assert record["recipe_sha256"] == recipe_hash
            assert (directory / "test_predictions.csv").is_file()
            assert (directory / "model.joblib").is_file()
            if fold != "full":
                assert (directory / "validation_predictions.csv").is_file()
            print("Reuse completed", component, fold, flush=True)
            return
        command = [sys.executable, str(ROOT / "scripts/cross_validate_round4.py"), "--component", component, "--fold", fold, "--n-jobs", str(args.n_jobs)]
        with (out / "logs" / f"cv_{component}_{fold}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        print("Completed", component, fold, flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, jobs))


if __name__ == "__main__":
    main()
