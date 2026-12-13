"""Train one repeated-cross-fit target encoding candidate on fixed development."""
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
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--params", type=json.loads, default={})
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    if not args.candidate.startswith("tebag_"):
        raise ValueError("Candidate names must start tebag_")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.n_jobs)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from fraud_bagged_v5 import BaggedDigitGLM
    from fraud_pipeline import score_predictions

    out = ROOT / "outputs/round5/experiments" / args.candidate
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(out)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    labels = train.is_fraud.to_numpy(dtype="int8")
    dev, _ = train_test_split(np.arange(len(train)), test_size=.2,
                              stratify=labels, random_state=42)
    fit, val = train_test_split(dev, test_size=.2,
                               stratify=labels[dev], random_state=43)
    start = time.perf_counter()
    print(json.dumps({"candidate": args.candidate, "params": args.params,
                      "fit_rows": len(fit), "selection_rows": len(val)}), flush=True)
    model = BaggedDigitGLM(**{**args.params, "n_jobs": args.n_jobs}).fit(train.iloc[fit], labels[fit])
    selection = model.predict_proba(train.iloc[val])[:, 1]
    testing = model.predict_proba(test)[:, 1]
    assert np.isfinite(selection).all() and np.isfinite(testing).all()
    pd.DataFrame({"id": train.id.iloc[val].to_numpy(), "y_true": labels[val],
                  "y_pred": selection}).to_csv(out / "selection_predictions.csv", index=False)
    pd.DataFrame({"id": test.id.to_numpy(), "is_fraud": testing}).to_csv(out / "test_predictions.csv", index=False)
    joblib.dump(model, out / "model.joblib", compress=3)
    result = {"candidate": args.candidate, "model_kind": "bagged_digit_glm",
              "params": args.params, "resolved_params": model.get_params(deep=False),
              "fit_rows": len(fit), "selection_rows": len(val),
              "selection_metrics": score_predictions(labels[val], selection),
              "fit_info": model.fit_info_, "training_cache_preserved": True,
              "seconds": time.perf_counter() - start,
              "selection_id_hash": hashlib.sha256(train.id.iloc[val].to_numpy(dtype="int64").tobytes()).hexdigest(),
              "fit_id_hash": hashlib.sha256(train.id.iloc[fit].to_numpy(dtype="int64").tobytes()).hexdigest(),
              "n_jobs": args.n_jobs,
              "validation_note": "Reused development diagnostic only. No old outer or new OOF inspected. Each bag averages internally cross-fitted training rates; inference uses the mathematically equal average of bag-specific full-fit posterior tables. Exactly one final GLM. Vocabulary/counts/quantiles fit rows only. No external data/predictions."}
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
