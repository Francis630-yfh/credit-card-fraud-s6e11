"""Compare a raw-character model using strict inner stopping, then fixed refit."""
from __future__ import annotations
import argparse
from dataclasses import asdict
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
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.n_jobs)
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import train_test_split
    from fraud_char_v5 import read_character_frame, CharacterConfig, fit_character_model
    from fraud_pipeline import score_predictions

    out = ROOT / "outputs/round5/experiments" / args.candidate
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(out)
    if not torch.cuda.is_available():
        raise RuntimeError("Use an authorized GPU-visible training command")
    train = read_character_frame(ROOT / "data/train.csv")
    test = read_character_frame(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    y = train.is_fraud.to_numpy(dtype="int8")
    dev, _ = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    fit, selection = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=43)
    base, base_params = None, None
    if args.base_model:
        base = joblib.load(args.base_model)
        record = json.loads(args.base_model.with_name("metrics.json").read_text())
        assert record["selection_id_hash"] == hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest()
        assert base.fit_info_["rows"] == len(fit)
        base_params = record["params"]
    start = time.perf_counter()
    config = CharacterConfig(max_epochs=args.max_epochs, batch_size=args.batch_size, n_jobs=args.n_jobs)
    print("REAL RAW-CHAR GPU", args.candidate, torch.cuda.get_device_name(0), len(fit), flush=True)
    model = fit_character_model(train.iloc[fit], y[fit], config, base=base, base_params=base_params)
    validation = model.predict_proba(train.iloc[selection])[:, 1]
    testing = model.predict_proba(test)[:, 1]
    pd.DataFrame({"id":train.iloc[selection].id,"y_true":y[selection],"y_pred":validation}).to_csv(out/"selection_predictions.csv",index=False)
    assert np.array_equal(test.id, sample.id) and np.isfinite(testing).all()
    sample.is_fraud = testing
    sample.to_csv(out/"test_predictions.csv", index=False)
    if model.base is not None:
        for name in ("training_features_", "training_logits_"):
            if hasattr(model.base, name):
                delattr(model.base, name)
    joblib.dump(model, out/"model.joblib", compress=3)
    record = {"candidate":args.candidate,"kind":"raw_character_network","params":asdict(config),
              "base_params":base_params,"fit_info":model.fit_info_,"selection_metrics":score_predictions(y[selection],validation),
              "selection_id_hash":hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest(),
              "seconds":time.perf_counter()-start,"holdout_metrics":None,
              "validation_note":"Reused development diagnostic. Vocabulary/scaling and optional GLM fitted separately inside inner stop split. Epoch/EMA chosen only internally, followed by fixed full-fit refit. No OOF/old-outer selection."}
    (out/"metrics.json").write_text(json.dumps(record,indent=2,allow_nan=False))
    print(json.dumps(record,indent=2),flush=True)


if __name__ == "__main__":
    main()
