"""One fixed-budget EBM residual candidate on the reused development split."""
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
    parser.add_argument("--candidate", default="ebm_offset_scale")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import interpret
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from fraud_digit import RAW, _frame
    from fraud_ebm_offset_v5 import fit_ebm_offset
    from fraud_pipeline import score_predictions

    out = ROOT / "outputs/round5/experiments" / args.candidate
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        raise FileExistsError(out)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    labels = train.is_fraud.to_numpy(dtype="int8")
    dev, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=labels, random_state=42)
    fit, val = train_test_split(dev, test_size=.2, stratify=labels[dev], random_state=43)
    baseline = json.loads(args.base_model.with_name("metrics.json").read_text())
    selection_hash = hashlib.sha256(train.id.iloc[val].to_numpy(dtype="int64").tobytes()).hexdigest()
    if selection_hash != baseline["selection_id_hash"]:
        raise ValueError("Base development rows differ")
    base = joblib.load(args.base_model)
    if len(base.training_features_) != len(fit):
        raise ValueError("Base cache has a different fit size")
    raw = _frame(train.iloc[fit])
    for column in RAW:
        if not np.array_equal(raw[column].to_numpy(), base.training_features_[column].to_numpy()):
            raise ValueError("Base cache row order differs from fit data: " + column)
    initial_score_hash = hashlib.sha256(base.training_logits_.tobytes()).hexdigest()
    start = time.perf_counter()
    print(json.dumps({"candidate": args.candidate, "fit_rows": len(fit),
                      "fixed_rounds": 1000, "validation_size": 0,
                      "early_stopping_rounds": 0, "outer_bags": 1,
                      "feature_design": "13 raw numeric + 6 flags + m20 TE"}), flush=True)
    model = fit_ebm_offset(base, labels[fit], n_jobs=args.n_jobs)
    assert len(model.columns) == 115
    assert hashlib.sha256(base.training_logits_.tobytes()).hexdigest() == initial_score_hash
    selection = model.predict_proba(train.iloc[val])[:, 1]
    testing = model.predict_proba(test)[:, 1]
    assert np.isfinite(selection).all() and np.isfinite(testing).all()
    assert ((selection >= 0) & (selection <= 1)).all() and ((testing >= 0) & (testing <= 1)).all()
    assert np.array_equal(test.id, sample.id)
    pd.DataFrame({"id": train.id.iloc[val].to_numpy(), "y_true": labels[val], "y_pred": selection}).to_csv(out / "selection_predictions.csv", index=False)
    sample.is_fraud = testing
    sample.to_csv(out / "test_predictions.csv", index=False)
    import inspect
    import interpret.glassbox._ebm._bin as bin_module
    sources = [ROOT / "src/fraud_ebm_offset_v5.py", Path(__file__), ROOT / "src/fraud_digit.py",
               ROOT / "src/fraud_encoding_v4.py", Path(inspect.getsourcefile(type(model.estimator))),
               Path(inspect.getsourcefile(bin_module))]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    info = {"rows": len(fit), "feature_count": len(model.columns), "columns": list(model.columns),
            "max_rounds": model.estimator.max_rounds,
            "actual_breakpoint_iterations": np.asarray(model.estimator.best_iteration_).tolist(),
            "validation_size": 0, "early_stopping_rounds": 0,
            "init_score_training_hash": initial_score_hash,
            "offset_applied_once": True, "binary_link": model.estimator.link_,
            "base_cache_rows_and_order_verified_against_raw_fit": True,
            "margin_note": "GLM fitted training margins on internally cross-fitted TE features; not independent OOF logits."}
    for attribute in ("training_features_", "training_logits_"):
        if hasattr(base, attribute):
            delattr(base, attribute)
    joblib.dump(model, out / "model.joblib", compress=3)
    result = {"candidate": args.candidate, "kind": "offset_ebm", "model_kind": "offset_ebm",
              "base_class": type(base).__module__ + "." + type(base).__name__,
              "base_params": baseline["params"], "params": model.estimator.get_params(deep=False),
              "base_model_sha256": hashlib.sha256(args.base_model.read_bytes()).hexdigest(),
              "interpret_core_version": interpret.__version__, "source_sha256": hashes,
              "selection_metrics": score_predictions(labels[val], selection),
              "base_selection_metrics": baseline["selection_metrics"], "fit_info": info,
              "fit_rows": len(fit), "selection_rows": len(val),
              "selection_id_hash": selection_hash,
              "fit_id_hash": hashlib.sha256(train.id.iloc[fit].to_numpy(dtype="int64").tobytes()).hexdigest(),
              "holdout_metrics": None, "seconds": time.perf_counter() - start,
              "evaluation_note": "One predeclared fixed EBM budget; zero internal validation and early stopping. Reused development diagnostic only; no old outer or new OOF read, no hyperparameter sweep. Init-score receives GLM logit once; no external data/predictions."}
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
