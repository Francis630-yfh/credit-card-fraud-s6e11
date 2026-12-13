"""Compare a fold-safe digit GLM on the existing fixed development split."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from fraud_digit import DigitGLM
from fraud_pipeline import score_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    params = json.loads(args.params)
    output = ROOT / "outputs" / "round3" / "experiments" / args.candidate
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        print((output / "metrics.json").read_text(), flush=True)
        return
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    labels = train.is_fraud.astype("int8").to_numpy()
    development, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=labels, random_state=42)
    fit_idx, selection_idx = train_test_split(development, test_size=.2, stratify=labels[development], random_state=43)
    start = time.monotonic()
    print(json.dumps({"candidate": args.candidate, "fit_rows": len(fit_idx), "selection_rows": len(selection_idx), "params": params}), flush=True)
    model = DigitGLM(n_jobs=args.n_jobs, **params).fit(train.iloc[fit_idx], labels[fit_idx])
    selection = model.predict_proba(train.iloc[selection_idx])[:, 1]
    testing = model.predict_proba(test)[:, 1]
    pd.DataFrame({"id": train.id.iloc[selection_idx].to_numpy(), "y_true": labels[selection_idx], "y_pred": selection}).to_csv(output / "selection_predictions.csv", index=False)
    pd.DataFrame({"id": test.id.to_numpy(), "is_fraud": testing}).to_csv(output / "test_predictions.csv", index=False)
    # Keep the cross-fitted cache for a subsequent GLM-offset residual booster.
    joblib.dump(model, output / "model.joblib", compress=3)
    result = {"candidate": args.candidate, "model_kind": "digit_glm", "params": params, "n_jobs": args.n_jobs, "fit_rows": len(fit_idx), "selection_rows": len(selection_idx), "selection_metrics": score_predictions(labels[selection_idx], selection), "fit_info": model.fit_info_, "training_cache_preserved": True, "seconds": time.monotonic() - start, "selection_id_hash": hashlib.sha256(train.id.iloc[selection_idx].to_numpy(dtype="int64").tobytes()).hexdigest(), "validation_note": "Reused development selection diagnostic; no old outer labels or external data used in fit. Target encoding training features use internal five-fold cross-fitting."}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
