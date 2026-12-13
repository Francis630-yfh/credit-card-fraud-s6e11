"""Compare small digit-GLM neural residuals on the reused development split."""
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
    parser.add_argument("--candidates", default="mlp,lowrank")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = str(args.n_jobs)
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_digit import DigitGLM
    from fraud_neural_v4 import (NeuralV4Config, fit_digit_neural, fit_official_realmlp,
                                 prediction_arrays, training_arrays)
    from fraud_pipeline import score_predictions

    out_root = ROOT / "outputs/round4/experiments"
    cache = out_root / "nn_cache"
    cache.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    y = train.is_fraud.to_numpy(dtype=np.int8)
    dev, _ = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    fit, selection = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=43)
    fit_frame, fit_y = train.iloc[fit], y[fit]
    fingerprint = hashlib.sha256(fit_frame.id.to_numpy().tobytes() + fit_y.tobytes()).hexdigest()
    base = joblib.load(ROOT / "outputs/round3/experiments/digit_glm_m20/model.joblib")
    assert base.fit_info_["rows"] == len(fit)
    # The original GLM's metrics bind its exact development selection IDs.
    base_metrics = json.loads((ROOT / "outputs/round3/experiments/digit_glm_m20/metrics.json").read_text())
    selection_hash = hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest()
    assert selection_hash == base_metrics["selection_id_hash"]
    with threadpool_limits(limits=args.n_jobs):
        if (cache / "prepared.joblib").is_file():
            prepared = joblib.load(cache / "prepared.joblib")
            assert prepared["fingerprint"] == fingerprint
            inner_prepared = prepared["inner"]
        else:
            inner_fit, inner_stop = train_test_split(np.arange(len(fit)), test_size=.15,
                                                    stratify=fit_y, random_state=59)
            print("Preparing strictly separate inner GLM", len(inner_fit), len(inner_stop), flush=True)
            inner = DigitGLM(smooths=[20.], splines=8, C=.01, n_jobs=args.n_jobs).fit(
                fit_frame.iloc[inner_fit], fit_y[inner_fit])
            inner_prepared = (training_arrays(inner, fit_frame.iloc[inner_fit], fit_y[inner_fit]),
                              fit_y[inner_fit], prediction_arrays(inner, fit_frame.iloc[inner_stop]),
                              fit_y[inner_stop])
            joblib.dump({"fingerprint": fingerprint, "inner": inner_prepared},
                        cache / "prepared.joblib", compress=0)
        full_arrays = training_arrays(base, fit_frame, fit_y)
        for name in args.candidates.split(","):
            output = out_root / ("nn_digit_" + name)
            if (output / "metrics.json").is_file():
                print("Skipping finished", name, flush=True)
                continue
            output.mkdir(parents=True, exist_ok=True)
            config = NeuralV4Config(architecture=name, n_jobs=args.n_jobs)
            if name == "rank_mlp":
                config = NeuralV4Config(architecture="mlp", objective="bce_ranking",
                    hidden=32, dropout=.3, residual_penalty=.01,
                    learning_rate=.0003, n_jobs=args.n_jobs, max_epochs=25)
            started = time.perf_counter()
            print("Training", name, flush=True)
            if name.startswith("realmlp"):
                model = fit_official_realmlp(fit_frame, fit_y, base=base,
                    inner_prepared=inner_prepared, full_prepared=full_arrays,
                    n_jobs=args.n_jobs, early_stopping=name != "realmlp_fullschedule")
                parameters = model.config
            else:
                model = fit_digit_neural(fit_frame, fit_y, config, base=base,
                                         inner_prepared=inner_prepared, full_prepared=full_arrays)
                parameters = asdict(config)
            prediction = model.predict_proba(train.iloc[selection])[:, 1]
            test_prediction = model.predict_proba(test)[:, 1]
            pd.DataFrame({"id": train.iloc[selection].id, "y_true": y[selection],
                          "y_pred": prediction}).to_csv(output / "selection_predictions.csv", index=False)
            assert np.array_equal(sample.id, test.id)
            sample.is_fraud = test_prediction
            sample.to_csv(output / "test_predictions.csv", index=False)
            # Keep cached full-fit preprocessing available for the next candidate.
            model.base = __import__("copy").deepcopy(base)
            for attribute in ["training_features_", "training_logits_"]:
                if hasattr(model.base, attribute):
                    delattr(model.base, attribute)
            joblib.dump(model, output / "model.joblib", compress=3)
            record = {"candidate": output.name, "kind": "realmlp_v4" if name.startswith("realmlp") else "digit_neural_v4",
                      "params": parameters, "base_params": base.get_params(),
                      "fit_info": model.fit_info,
                      "selection_metrics": score_predictions(y[selection], prediction),
                      "selection_id_hash": selection_hash, "training_rows": len(fit),
                      "seconds": time.perf_counter() - started,
                      "validation_note": "Reused development diagnostic. Inner stop GLM/TE fit only inner training; full-fit residual learns cross-fitted training TE; selection labels never fit models."}
            (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
            print(json.dumps({"candidate": output.name, "metrics": record["selection_metrics"],
                              "epochs": model.fit_info.get("selected_epochs", model.fit_info.get("early_stopping", {}).get("selected_epochs"))}), flush=True)


if __name__ == "__main__":
    main()
