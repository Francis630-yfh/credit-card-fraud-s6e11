"""Fit one frozen component on one fold, using the recipe chosen on development."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import score_predictions

    recipe_path = ROOT / "outputs/round3/final_recipe.json"
    recipe_bytes = recipe_path.read_bytes()
    recipe_hash = hashlib.sha256(recipe_bytes).hexdigest()
    recipe = json.loads(recipe_bytes)
    for name, expected in recipe["data_sha256"].items():
        digest = hashlib.sha256()
        with (ROOT / "data" / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError("Competition data fingerprint changed: " + name)
    spec = next(item for item in recipe["components"] if item["name"] == args.component)
    output = ROOT / "outputs/round3/cv" / args.component / ("full" if args.fold == "full" else "fold_" + args.fold)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").is_file():
        raise FileExistsError("Finished fold exists; backup it to retrain")
    start = time.perf_counter()
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    y = train.is_fraud.to_numpy(dtype=np.int8)
    if args.fold == "full":
        fit, val = np.arange(len(y)), None
    else:
        fit, val = list(StratifiedKFold(recipe["folds"], shuffle=True, random_state=recipe["seed"]).split(train, y))[int(args.fold)]
    print("FROZEN ROUND3", args.component, args.fold, "fit", len(fit), flush=True)
    with threadpool_limits(limits=args.n_jobs):
        if spec["kind"] == "digit_glm":
            from fraud_digit import DigitGLM
            model = DigitGLM(**{**spec["params"], "n_jobs": args.n_jobs}).fit(train.iloc[fit], y[fit])
        elif spec["kind"] == "digit_boost":
            from fraud_digit_boost import fit_digit_boost
            model = fit_digit_boost(train.iloc[fit], y[fit], spec["base_params"], spec.get("boost_params"), spec["iterations"], args.n_jobs)
        else:
            raise ValueError("Unsupported frozen component: " + spec["kind"])
        cv_metrics = None
        if val is not None:
            prediction = model.predict_proba(train.iloc[val])[:, 1]
            cv_metrics = score_predictions(y[val], prediction)
            pd.DataFrame({"id": train.iloc[val].id, "y_true": y[val], "y_pred": prediction}).to_csv(output / "validation_predictions.csv", index=False)
        test_prediction = model.predict_proba(test)[:, 1]
    assert np.isfinite(test_prediction).all() and ((0 <= test_prediction) & (test_prediction <= 1)).all()
    sample.is_fraud = sample.id.map(pd.Series(test_prediction, index=test.id))
    assert sample.notna().all().all()
    sample.to_csv(output / "test_predictions.csv", index=False)
    base = model.base if spec["kind"] == "digit_boost" else model
    fit_info = {**base.fit_info_, "rows": len(fit), "feature_count": len(base.training_features_.columns),
                "glm_iterations": np.asarray(base.logistic_.n_iter_).tolist(),
                "boosting_iterations": spec.get("iterations")}
    for name in ["training_features_", "training_logits_"]:
        if hasattr(base, name):
            delattr(base, name)
    joblib.dump(model, output / "model.joblib", compress=3)
    if hashlib.sha256(recipe_path.read_bytes()).hexdigest() != recipe_hash:
        raise RuntimeError("Frozen recipe changed during this training job")
    record = {"component": args.component, "fold": args.fold, "cv_metrics": cv_metrics,
              "spec": spec, "fit_info": fit_info,
              "recipe_sha256": recipe_hash,
              "total_seconds": time.perf_counter() - start}
    (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
