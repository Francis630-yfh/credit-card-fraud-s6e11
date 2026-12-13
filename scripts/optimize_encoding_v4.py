"""Train one predeclared encoding candidate on the existing development split."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from fraud_encoding_v4 import EncodingV4GLM
from fraud_pipeline import score_predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    if not args.candidate.startswith("enc_"):
        raise ValueError("Candidate names must start enc_")
    params = json.loads(args.params)
    output = ROOT / "outputs" / "round4" / "experiments" / args.candidate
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
    model = EncodingV4GLM(n_jobs=args.n_jobs, **params).fit(train.iloc[fit_idx], labels[fit_idx])
    selection = model.predict_proba(train.iloc[selection_idx])[:, 1]
    testing = model.predict_proba(test)[:, 1]
    if not np.isfinite(selection).all() or not np.isfinite(testing).all():
        raise ValueError("Non-finite predictions")
    pd.DataFrame({"id": train.id.iloc[selection_idx].to_numpy(), "y_true": labels[selection_idx], "y_pred": selection}).to_csv(output / "selection_predictions.csv", index=False)
    pd.DataFrame({"id": test.id.to_numpy(), "is_fraud": testing}).to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(model, output / "model.joblib", compress=3)
    result = {"candidate": args.candidate, "model_kind": "encoding_v4_glm", "params": params, "resolved_params": model.get_params(deep=False), "n_jobs": args.n_jobs, "fit_rows": len(fit_idx), "selection_rows": len(selection_idx), "selection_metrics": score_predictions(labels[selection_idx], selection), "fit_info": model.fit_info_, "training_cache_preserved": True, "seconds": time.monotonic() - start, "selection_id_hash": hashlib.sha256(train.id.iloc[selection_idx].to_numpy(dtype="int64").tobytes()).hexdigest(), "validation_note": f"Reused development selection diagnostic. {model.te_cv}-fold internal cross-fitted target encoding; all vocabulary, quantiles and frequencies fit on fit rows only. No old outer labels or external data used. Interaction definitions fixed before scoring."}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
