"""Fit the public two-component calibrator and verify its agreement reference.

This reproduces areebbb v34's component calibration with public OOF inputs.
It does not provide matched OOF for the complete public frontier. Final
inference can use the serialized thresholds and two test probability arrays
without reading any training examples or OOF predictions.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from fraud_public_v6 import align_csv_predictions
from fraud_calibration_v11 import predict_component_meta, agreement_rank_prediction

INPUTS = {
    "train": ("data/train.csv", "87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5"),
    "sample": ("data/sample_submission.csv", "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"),
    "lm_pack": ("outputs/round11/public_inputs/monya1_stack/monya1_34m_lm_stack.npz", "8f9b2dae123f8059a6d7b69c1cf16f85a6d438b362db271702f40bdf7ac2bcc3"),
    "xgb_oof": ("outputs/round11/public_inputs/cartoonistbeard_v9/oof.npy", "ee346aede3ecf007a04d85b614a79f3f48c14f222099030eb84bc9bf0eb48e2e"),
    "xgb_test": ("outputs/round11/public_inputs/cartoonistbeard_v9/preds.npy", "3d96b67c011f5c9fbc6a199c63d58a7c613e5f79235d236a4e63949abdeecfc5"),
    "reference98": ("outputs/round10/public_inputs/areebbb_v34/n32_exact.csv", "0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7"),
    "old94": ("outputs/round10/public_inputs/areebbb_v34/n30_lm20.csv", "a932bed25f58a7f39c769f57a922ee56e3bdee30d4bf190bae7528ea46492cbd"),
    "agreement_reference": ("outputs/round11/public_inputs/areebbb_v34/n34_agree_middle.csv", "c3be293ccc7e6ba894c4be62b7b023978655d08b251e049b198a43d2428cc013"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def u(score):
    return (rankdata(score, method="average")-.5)/len(score)


def replay_calibration(model, xgb_test, lm_test):
    """Train-free JSON inference, honoring the public source's input dtypes."""
    # These casts intentionally differ. XGB source kept np.load float32, so
    # its additive jitter multiplication occurred in float32 before addition.
    inputs = {"xgb": np.asarray(xgb_test, dtype=np.float32),
              "lm34": np.asarray(lm_test, dtype=np.float64)}
    result = np.zeros(len(xgb_test), dtype=np.float64)
    for fold in model["folds"]:
        calibrated = {}
        for name, values in inputs.items():
            curve = fold["calibrators"][name]
            calibrated[name] = np.interp(values, curve["x_thresholds"], curve["y_thresholds"]) + model["jitter"]*values
        alpha = fold["selected_lm_weight"]
        result += ((1-alpha)*calibrated["xgb"]+alpha*calibrated["lm34"])/model["n_splits"]
    return result


def agreement_prediction(anchor, old94, meta_test, extra=.19):
    """Original v34 formula using only test numerical inputs."""
    frozen = anchor <= .105
    active = ~frozen
    active_rank = u(anchor[active])
    active_logit = logit(active_rank)
    gap = active_logit-logit(u(old94[active]))
    cap = np.quantile(np.abs(gap), .985)
    clipped = np.clip(gap, -cap, cap)
    middle = np.interp(anchor[active], [.105,.30,.78,.96,1.], [0.,.4,1.,.3,0.])
    move = u(meta_test[active])-active_rank
    agreement = move*clipped < 0
    scale = np.quantile(np.abs(move), .70)
    confidence = np.clip(np.abs(move)/scale, 0, 1)*agreement
    score = active_logit-(.16+extra*confidence)*middle*clipped
    result = anchor.copy()
    result[active] = (rankdata(score)-.5+int(frozen.sum()))/len(anchor)
    return result, {"frozen_rows": int(frozen.sum()), "active_rows": int(active.sum()),
        "gap_clip_cap": float(cap), "confidence_scale": float(scale),
        "agreement_rows": int(agreement.sum()), "nonzero_confidence_rows": int(np.count_nonzero(confidence))}


def main():
    paths = {key: ROOT/relative for key,(relative,_) in INPUTS.items()}
    for key,(_,expected) in INPUTS.items():
        if sha(paths[key]) != expected:
            raise ValueError(f"Pinned input differs: {key}")
    train = pd.read_csv(paths["train"], usecols=["id","is_fraud"])
    sample = pd.read_csv(paths["sample"])
    label = train.is_fraud.to_numpy()
    with np.load(paths["lm_pack"], allow_pickle=False) as bank:
        if not np.array_equal(bank["train_id"], train.id) or not np.array_equal(bank["test_id"], sample.id):
            raise ValueError("Published LM pack train/test ID order differs")
        lm_oof = expit(bank["oof_logit"].astype(np.float64))
        lm_test = bank["test_prob"].astype(np.float64)
    xgb_oof = np.load(paths["xgb_oof"], allow_pickle=False).astype(np.float64)
    xgb_test = np.load(paths["xgb_test"], allow_pickle=False)
    if xgb_test.dtype != np.float32:
        raise ValueError("Expected source XGB test dtype float32")
    if any(a.shape != label.shape for a in (xgb_oof,lm_oof)):
        raise ValueError("OOF shape differs")
    if any(a.shape != (len(sample),) for a in (xgb_test,lm_test)):
        raise ValueError("Test probability shape differs")
    if any(not np.isfinite(a).all() or not ((a>=0)&(a<=1)).all() for a in (xgb_oof,lm_oof,xgb_test,lm_test)):
        raise ValueError("Probability input invalid")
    model = {
        "format": "two_component_isotonic_thresholds_v1", "n_splits": 5,
        "seed": 42, "stratified": True, "shuffle": True,
        "jitter": 1e-4, "alpha_grid_lm_weight": [.35,.50,.65,.80],
        "source": "areebbb Notebook v34, calibration in public v30 section",
        "source_notebook": "https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375927806",
        "input_sha256": {relative:digest for relative,digest in INPUTS.values()},
        "fit_recipe": {
            "splitter": "StratifiedKFold(n_splits=5,shuffle=True,random_state=42)",
            "components": ["XGB public OOF float64", "expit(LM34 oof_logit.astype(float64))"],
            "regressor": "IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1)",
            "alpha_selection": "max([.35,.50,.65,.80], key=AUC on fold training partition of calibrated blend); first item wins ties",
            "test_inference": "mean across five fold-trained calibrator mixtures",
            "jitter": "Each calibrated component adds 1e-4 times original component probability; preserve source float32 XGB test multiplication",
            "complete_frontier_has_no_matched_oof": True,
        },
        "input_probability_semantics": {"xgb_test": "preserve float32 including jitter multiplication",
            "lm34_test": "test_prob.astype(float64); do not recompute from test_logit",
            "oof_both": "float64; LM oof=expit(oof_logit.astype(float64))"},
        "folds": [], "new_public_score": None, "complete_pipeline_cv_score": None,
    }
    meta_oof = np.full(len(train), np.nan)
    meta_test = np.zeros(len(sample))
    component_fold_diagnostics = []
    for fold,(fit,held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(train,label)):
        curves = [IsotonicRegression(out_of_bounds="clip",y_min=0,y_max=1).fit(a[fit],label[fit]) for a in (xgb_oof,lm_oof)]
        cal_fit = [g.predict(a[fit])+1e-4*a[fit] for g,a in zip(curves,(xgb_oof,lm_oof))]
        cal_held = [g.predict(a[held])+1e-4*a[held] for g,a in zip(curves,(xgb_oof,lm_oof))]
        cal_test = [g.predict(a)+1e-4*a for g,a in zip(curves,(xgb_test,lm_test))]
        alpha = max([.35,.50,.65,.80], key=lambda w: roc_auc_score(label[fit],(1-w)*cal_fit[0]+w*cal_fit[1]))
        meta_oof[held] = (1-alpha)*cal_held[0]+alpha*cal_held[1]
        meta_test += ((1-alpha)*cal_test[0]+alpha*cal_test[1])/5
        model["folds"].append({"fold": fold, "selected_lm_weight": alpha,
            "calibrators": {name: {"x_thresholds": curve.X_thresholds_.tolist(),
                                   "y_thresholds": curve.y_thresholds_.tolist(),
                                   "out_of_bounds": "clip"}
                            for name,curve in zip(("xgb","lm34"),curves)}})
        component_fold_diagnostics.append({"fold": fold, "selected_lm_weight": alpha,
            "xgb_oof_auc": float(roc_auc_score(label[held],xgb_oof[held])),
            "lm34_oof_auc": float(roc_auc_score(label[held],lm_oof[held])),
            "calibrated_component_blend_oof_auc": float(roc_auc_score(label[held],meta_oof[held]))})
        print(json.dumps(component_fold_diagnostics[-1]),flush=True)
    if not np.isfinite(meta_oof).all():
        raise ValueError("Unfilled calibrated component OOF")

    out = ROOT/"outputs/round11/calibration"
    out.mkdir(parents=True,exist_ok=True)
    model_path = out/"isotonic_models.json"
    model_path.write_text(json.dumps(model,indent=2,allow_nan=False)+"\n")
    # Read the actual on-disk JSON to test portable inference, not live objects.
    replay = predict_component_meta(json.loads(model_path.read_text()),xgb_test,lm_test)
    np.save(out/"test_meta.npy",meta_test,allow_pickle=False)
    np.save(out/"test_meta_json_replay.npy",replay,allow_pickle=False)
    np.save(out/"lm_test_prob.npy",lm_test,allow_pickle=False)
    rank_mismatch = int(np.count_nonzero(rankdata(meta_test)!=rankdata(replay)))
    max_error = float(np.abs(meta_test-replay).max())
    if rank_mismatch or max_error > 2e-15:
        raise ValueError(f"JSON inference differs: rank mismatch={rank_mismatch}; maxerror={max_error}")
    anchor,old94,reference = [align_csv_predictions(paths[key],sample.id) for key in ("reference98","old94","agreement_reference")]
    fitted_prediction, fitted_gate = agreement_rank_prediction(anchor,old94,meta_test)
    replay_prediction,replay_gate = agreement_rank_prediction(anchor,old94,replay)
    fitted_mismatch = int(np.count_nonzero(rankdata(fitted_prediction)!=rankdata(reference)))
    replay_mismatch = int(np.count_nonzero(rankdata(replay_prediction)!=rankdata(reference)))
    if fitted_mismatch or replay_mismatch:
        raise ValueError(f"Public agreement reference mismatch: fitted={fitted_mismatch};JSON={replay_mismatch}")
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "exact_public_two_component_calibration_and_agreement_replay",
        "input_sha256": {relative:digest for relative,digest in INPUTS.values()},
        "code_sha256": sha(Path(__file__)),
        "inference_helper_sha256": sha(ROOT/"src/fraud_calibration_v11.py"),
        "train_test_ids_exact": True,
        "component_oof_diagnostics_only": {
            "xgb_raw_oof_auc": float(roc_auc_score(label,xgb_oof)),
            "lm34_raw_oof_auc": float(roc_auc_score(label,lm_oof)),
            "calibrated_component_blend_oof_auc": float(roc_auc_score(label,meta_oof)),
            "folds": component_fold_diagnostics,
            "scope": "Only these two OOF components; not matched CV for the complete public frontier or agreement-gated submission.",
        },
        "json_inference": {"max_abs_error": max_error,
            "bit_exact": bool(np.array_equal(meta_test,replay)),
            "rank_and_tie_mismatch_rows": rank_mismatch,
            "source_xgb_float32_jitter_preserved": True},
        "agreement_reference_checks": {
            "fitted_calibration_rank_mismatch_rows": fitted_mismatch,
            "json_calibration_rank_mismatch_rows": replay_mismatch,
            "fitted_gate": fitted_gate, "json_gate": replay_gate,
            "source_reference_sha256": INPUTS["agreement_reference"][1],
            "new_public_score": None,
        },
        "inference_artifacts": {path.relative_to(ROOT).as_posix():sha(path) for path in
            (model_path,out/"test_meta.npy",out/"test_meta_json_replay.npy",out/"lm_test_prob.npy",paths["xgb_test"])},
        "new_public_score": None, "new_cv_score": None,
        "matched_complete_pipeline_oof_available": False,
        "new_base_models_trained": False,
        "automatic_submission": False, "csv_exported": False,
    }
    report = out/"calibration_audit.json"
    report.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"passed":True,"report":str(report),"json_inference":result["json_inference"],
        "reference_checks":result["agreement_reference_checks"],"inference_artifacts":result["inference_artifacts"]},indent=2),flush=True)


if __name__ == "__main__":
    main()
