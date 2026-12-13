"""Fit fixed residual-tree budgets on the reused development selection split."""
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
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--rounds", default="400,800,1200,1800,2400")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/round3/experiments")
    parser.add_argument("--boost-params", type=json.loads, default={})
    args = parser.parse_args()
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import score_predictions
    from fraud_digit_boost import fit_digit_boost

    output = args.output_root / args.candidate
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").is_file():
        raise FileExistsError(output)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    y = train.is_fraud.to_numpy(dtype=np.int8)
    dev, _ = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    fit, selection = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=43)
    baseline_metrics = json.loads(args.base_model.with_name("metrics.json").read_text())
    selection_hash = baseline_metrics.get("selection_id_hash", baseline_metrics.get("selection_id_sha256"))
    assert selection_hash == hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest()
    base = joblib.load(args.base_model)
    assert len(base.training_features_) == len(fit)
    rounds = sorted({int(value) for value in args.rounds.split(",")})
    start = time.perf_counter()
    print("RESIDUAL real fit", args.candidate, len(fit), rounds, flush=True)
    with threadpool_limits(limits=args.n_jobs):
        model = fit_digit_boost(train.iloc[fit], y[fit], {}, args.boost_params,
                                max(rounds), args.n_jobs, base=base)
        validation_features = base.transform_features(train.iloc[selection])
        validation_offset = base.decision_function(train.iloc[selection])
        curve = []
        for count in [0, *rounds]:
            prediction = expit(validation_offset + (0 if count == 0 else model.booster.predict(validation_features, num_iteration=count, raw_score=True)))
            curve.append({"iterations": count, **score_predictions(y[selection], prediction)})
        # This is model selection on reused development data, not early stopping
        # on an independently reported test or OOF fold.
        best = max(curve, key=lambda item: item["roc_auc"])
        if best["iterations"] == 0:
            chosen = base
        else:
            model.used_iterations = best["iterations"]
            chosen = model
        prediction = chosen.predict_proba(train.iloc[selection])[:, 1]
        test_prediction = chosen.predict_proba(test)[:, 1]
    pd.DataFrame({"id": train.iloc[selection].id, "y_true": y[selection], "y_pred": prediction}).to_csv(output / "selection_predictions.csv", index=False)
    sample.is_fraud = sample.id.map(pd.Series(test_prediction, index=test.id))
    sample.to_csv(output / "test_predictions.csv", index=False)
    record = {"candidate": args.candidate, "kind": "digit_boost", "selection_metrics": score_predictions(y[selection], prediction),
              "base_params": baseline_metrics["params"], "boost_params": args.boost_params,
              "base_class": type(base).__module__ + "." + type(base).__name__,
              "used_iterations": best["iterations"], "selection_curve": curve,
              "holdout_metrics": None, "training_rows": len(fit),
              "selection_id_hash": selection_hash,
              "seconds": time.perf_counter() - start,
              "scope": "Fixed boosting budgets selected on reused development; no outer or CV fold labels used"}
    # Training matrices are useful for the development residual fit, but are
    # unnecessary in the saved inference model.
    for attribute in ["training_features_", "training_logits_"]:
        if hasattr(base, attribute):
            delattr(base, attribute)
    joblib.dump(chosen, output / "model.joblib", compress=3)
    (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
