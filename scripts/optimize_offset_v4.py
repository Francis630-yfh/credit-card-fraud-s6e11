"""Compare predeclared offset-boosting budgets on the reused development split."""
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
    parser.add_argument("--kind", choices=["xgboost", "catboost"], required=True)
    parser.add_argument("--rounds", default="300,600,1000,1600")
    parser.add_argument("--params", type=json.loads, default={})
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[name] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import score_predictions
    from fraud_offset_v4 import fit_offset_v4

    out = ROOT / "outputs/round4/experiments" / args.candidate
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(out)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    labels = train.is_fraud.to_numpy(dtype="int8")
    dev, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=labels, random_state=42)
    fit, selection = train_test_split(dev, test_size=.2, stratify=labels[dev], random_state=43)
    base = joblib.load(args.base_model)
    base_record = json.loads(args.base_model.with_name("metrics.json").read_text())
    selection_hash = hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest()
    assert base_record.get("selection_id_hash", base_record.get("selection_id_sha256")) == selection_hash
    if not hasattr(base, "training_features_"):
        base.restore_training_cache(train.iloc[fit], labels[fit])
    assert len(base.training_features_) == len(fit)
    start = time.perf_counter()
    budgets = sorted({int(value) for value in args.rounds.split(",")})
    print("REAL OFFSET V4", args.candidate, args.kind, len(fit), budgets, flush=True)
    with threadpool_limits(limits=args.n_jobs):
        model = fit_offset_v4(train.iloc[fit], labels[fit], base, args.kind, args.params, max(budgets), args.n_jobs)
        curve = [{"iterations": 0, **score_predictions(labels[selection], base.predict_proba(train.iloc[selection])[:, 1])}]
        for budget in budgets:
            model.used_iterations = budget
            prediction = model.predict_proba(train.iloc[selection])[:, 1]
            curve.append({"iterations": budget, **score_predictions(labels[selection], prediction)})
        best = max(curve, key=lambda record: record["roc_auc"])
        model.used_iterations = best["iterations"]
        chosen = base if best["iterations"] == 0 else model
        validation = chosen.predict_proba(train.iloc[selection])[:, 1]
        testing = chosen.predict_proba(test)[:, 1]
    pd.DataFrame({"id": train.iloc[selection].id, "y_true": labels[selection], "y_pred": validation}).to_csv(out / "selection_predictions.csv", index=False)
    sample.is_fraud = sample.id.map(pd.Series(testing, index=test.id))
    assert sample.notna().all().all()
    sample.to_csv(out / "test_predictions.csv", index=False)
    for name in ["training_features_", "training_logits_"]:
        if hasattr(base, name):
            delattr(base, name)
    joblib.dump(chosen, out / "model.joblib", compress=3)
    record = {"candidate": args.candidate, "kind": "offset_" + args.kind,
              "base_params": base_record["params"], "params": args.params,
              "used_iterations": best["iterations"], "selection_metrics": score_predictions(labels[selection], validation),
              "selection_curve": curve, "fit_rows": len(fit), "holdout_metrics": None,
              "selection_id_hash": selection_hash, "seconds": time.perf_counter() - start,
              "evaluation_note": "Repeated development-only model/budget selection. No old outer or new OOF labels used."}
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
