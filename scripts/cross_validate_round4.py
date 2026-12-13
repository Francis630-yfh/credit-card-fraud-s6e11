"""Fit one component of the development-selected, frozen round-4 recipe."""
from __future__ import annotations
import argparse
import hashlib
import importlib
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
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import score_predictions

    recipe_path = ROOT / "outputs/round4/final_recipe.json"
    recipe_hash = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
    recipe = json.loads(recipe_path.read_text())
    for name, expected in recipe["input_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen input/source changed: " + name)
    spec = next(item for item in recipe["components"] if item["name"] == args.component)
    if spec["kind"] == "reference":
        raise ValueError("A fixed reference is reused, not refitted")
    if spec["base_class"] not in ("fraud_digit.DigitGLM", "fraud_encoding_v4.EncodingV4GLM"):
        raise ValueError("Unrecognized base class")
    module, cls = spec["base_class"].rsplit(".", 1)
    base_type = getattr(importlib.import_module(module), cls)
    out = ROOT / "outputs/round4/cv" / spec["name"] / ("full" if args.fold == "full" else "fold_" + args.fold)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(out)
    start = time.perf_counter()
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    y = train.is_fraud.to_numpy(dtype="int8")
    if args.fold == "full":
        fit, val = np.arange(len(y)), None
    else:
        fit, val = list(StratifiedKFold(recipe["folds"], shuffle=True, random_state=recipe["seed"]).split(train, y))[int(args.fold)]
    print("FROZEN ROUND4", args.component, args.fold, len(fit), flush=True)
    with threadpool_limits(limits=args.n_jobs):
        base = base_type(**{**spec["base_params"], "n_jobs": args.n_jobs}).fit(train.iloc[fit], y[fit])
        if spec["kind"] == "digit_boost":
            from fraud_digit_boost import fit_digit_boost
            model = fit_digit_boost(train.iloc[fit], y[fit], {}, spec.get("boost_params", {}), spec["iterations"], args.n_jobs, base=base)
        elif spec["kind"] in ("offset_catboost", "offset_xgboost"):
            from fraud_offset_v4 import fit_offset_v4
            model = fit_offset_v4(train.iloc[fit], y[fit], base, spec["kind"].removeprefix("offset_"), spec.get("boost_params", {}), spec["iterations"], args.n_jobs)
        elif spec["kind"] == "glm":
            model = base
        else:
            raise ValueError("Unsupported component kind")
        cv_metrics = None
        if val is not None:
            prediction = model.predict_proba(train.iloc[val])[:, 1]
            cv_metrics = score_predictions(y[val], prediction)
            pd.DataFrame({"id": train.iloc[val].id, "y_true": y[val], "y_pred": prediction}).to_csv(out / "validation_predictions.csv", index=False)
        prediction = model.predict_proba(test)[:, 1]
    assert np.isfinite(prediction).all() and ((prediction >= 0) & (prediction <= 1)).all()
    assert np.array_equal(sample.id, test.id)
    sample.is_fraud = prediction
    sample.to_csv(out / "test_predictions.csv", index=False)
    info = {**base.fit_info_, "rows": len(fit), "feature_count": len(base.training_features_.columns)}
    for key in ("training_features_", "training_logits_"):
        if hasattr(base, key):
            delattr(base, key)
    joblib.dump(model, out / "model.joblib", compress=3)
    if hashlib.sha256(recipe_path.read_bytes()).hexdigest() != recipe_hash:
        raise RuntimeError("Recipe changed during fit")
    record = {"component": args.component, "fold": args.fold, "cv_metrics": cv_metrics,
              "spec": spec, "fit_info": info, "recipe_sha256": recipe_hash,
              "total_seconds": time.perf_counter() - start}
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
