"""Benchmark or fit representative embedded-value official RealMLP candidates."""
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
    parser.add_argument("--mode", choices=["benchmark", "train"], default="benchmark")
    parser.add_argument("--candidate", default="nn5_realmlp_emb")
    parser.add_argument("--feature-mode", choices=["raw", "glm", "te20_glm"], default="raw")
    parser.add_argument("--algorithm", choices=["realmlp", "tabm"], default="realmlp")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--ensemble-sizes", default="1,4,8")
    parser.add_argument("--n-ens", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=288)
    parser.add_argument("--hidden-width", type=int)
    parser.add_argument("--learning-rate", type=float, default=.073)
    parser.add_argument("--weight-decay", type=float, default=.038)
    parser.add_argument("--dropout", type=float, default=.05)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tabm-max-epochs", type=int, default=25)
    args = parser.parse_args()
    for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[name] = str(args.n_jobs)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/fraud-mpl")
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_neural_v5 import (NeuralV5Config, TabMV5Config, DigitEmbeddingInput,
                                 native_fit, fit_realmlp_v5, fit_tabm_v5)
    from fraud_pipeline import score_predictions
    train = pd.read_csv(ROOT / "data/train.csv")
    print("HARDWARE", {"device": args.device, "cuda_available": torch.cuda.is_available(),
                       "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                       "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}, flush=True)
    y = train.is_fraud.to_numpy(dtype="int8")
    dev, _ = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    fit, selection = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=43)
    output = ROOT / "outputs/round5/experiments" / args.candidate
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "train" and (output / "metrics.json").exists():
        raise FileExistsError(output)
    config = NeuralV5Config(feature_mode=args.feature_mode, hidden_width=args.hidden_width,
        n_ens=args.n_ens, n_epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, p_drop=args.dropout,
        weight_decay=args.weight_decay, n_jobs=args.n_jobs, device=args.device)
    with threadpool_limits(limits=args.n_jobs):
        if args.mode == "benchmark":
            subset, _ = train_test_split(fit, train_size=args.samples, stratify=y[fit], random_state=71)
            inn, stop = train_test_split(subset, test_size=.2, stratify=y[subset], random_state=72)
            print("TIMING BENCHMARK ONLY: these scores do not select models", flush=True)
            prep = DigitEmbeddingInput("raw", args.n_jobs).fit(train.iloc[inn], y[inn])
            train_arrays, stop_arrays = prep.transform(train.iloc[inn]), prep.transform(train.iloc[stop])
            results = []
            for count in [int(n) for n in args.ensemble_sizes.split(",")]:
                config.n_ens, config.n_epochs = count, 2
                print("BENCHMARK", asdict(config), flush=True)
                _, info = native_fit(config, train_arrays, y[inn], stop_arrays, y[stop])
                steady = info["history"][-1]["epoch_seconds_including_initial_preprocessing"]
                estimate = steady * (447974 + 380777) / len(inn) * args.epochs
                record = {"n_ens": count, "benchmark_train_rows": len(inn),
                    "benchmark_stop_rows": len(stop), "total_seconds": info["seconds"],
                    "steady_epoch_seconds": steady,
                    "estimated_full_dev_inner_plus_refit_seconds": estimate,
                    "estimated_full_dev_epochs_each_stage": args.epochs,
                    "timing_note": "Linear row extrapolation; full training vocabulary and validation/prediction overhead may increase cost.",
                    "native_info": info}
                results.append(record)
                (output / "benchmark.json").write_text(json.dumps(results, indent=2, allow_nan=False))
                print("BENCHMARK RESULT", json.dumps(record), flush=True)
            return
        started = time.perf_counter()
        base = None
        if args.feature_mode != "raw":
            base_path = ROOT / "outputs/round4/experiments/enc_scalecv3/model.joblib"
            base_metrics = json.loads(base_path.with_name("metrics.json").read_text())
            assert base_metrics["selection_id_hash"] == hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest()
            base = joblib.load(base_path)
        if args.algorithm == "tabm":
            config = TabMV5Config(feature_mode=args.feature_mode, n_jobs=args.n_jobs,
                                   device=args.device, max_epochs=args.tabm_max_epochs)
            model = fit_tabm_v5(train.iloc[fit], y[fit], config, full_base=base)
        else:
            model = fit_realmlp_v5(train.iloc[fit], y[fit], config, full_base=base)
        prediction = model.predict_proba(train.iloc[selection])[:, 1]
        test = pd.read_csv(ROOT / "data/test.csv")
        sample = pd.read_csv(ROOT / "data/sample_submission.csv")
        test_prediction = model.predict_proba(test)[:, 1]
        assert np.array_equal(test.id, sample.id)
        pd.DataFrame({"id": train.iloc[selection].id, "y_true": y[selection],
                      "y_pred": prediction}).to_csv(output / "selection_predictions.csv", index=False)
        sample.is_fraud = test_prediction
        sample.to_csv(output / "test_predictions.csv", index=False)
        if args.algorithm == "realmlp":
            model.algorithm.to("cpu")
        else:
            model._network = None
        joblib.dump(model, output / "model.joblib", compress=3)
        record = {"candidate": args.candidate, "kind": "tabm_v5" if args.algorithm == "tabm" else "realmlp_emb_v5",
            "params": asdict(config), "fit_rows": len(fit), "selection_rows": len(selection),
            "fit_info": model.fit_info, "seconds": time.perf_counter() - started,
            "selection_id_hash": hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest(),
            "selection_metrics": score_predictions(y[selection], prediction),
            "validation_note": "Reused development diagnostic. Inner validation fits its own category vocabularies and, where used, its own GLM with cross-fitted TE. Selection is never used for stopping or training; full-fit uses the internally selected epoch."}
        (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
