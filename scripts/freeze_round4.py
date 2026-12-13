"""Freeze a bounded development-only subset ensemble before new CV starts.

Each of seven combinations retains half the old anchor and splits the other
half equally over a nonempty subset of scale LGB, shared-token LGB, and CatBoost.
This is further reused-development selection, not an independent validation.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]


def main():
    import numpy as np
    import pandas as pd
    from scipy.special import expit, logit
    from fraud_pipeline import score_predictions

    out = ROOT / "outputs/round4"
    recipe_path = out / "final_recipe.json"
    if recipe_path.exists():
        raise FileExistsError("Do not overwrite the frozen recipe")
    reference = pd.read_csv(ROOT / "outputs/round3/experiments/digit_boost_m20/selection_predictions.csv")
    ids, labels = reference.id.to_numpy(), reference.y_true.to_numpy()
    def prediction(path):
        frame = pd.read_csv(path)
        assert np.array_equal(frame.id, ids) and np.array_equal(frame.y_true, labels)
        assert np.isfinite(frame.y_pred).all() and frame.y_pred.between(0, 1).all()
        return frame.y_pred.to_numpy()
    def logits(p):
        return logit(np.clip(p, 1e-7, 1-1e-7))
    anchor_logit = .5 * logits(reference.y_pred.to_numpy()) + .5 * logits(prediction(ROOT / "outputs/round3/experiments/digit_boost_multismooth/selection_predictions.csv"))
    anchor_metrics = score_predictions(labels, expit(anchor_logit))
    assert abs(anchor_metrics["roc_auc"] - .9464421633017676) < 1e-12
    cat_names = ["cat_offset_d3", "cat_offset_d2_long"]
    cat_records = [json.loads((out / "experiments" / n / "metrics.json").read_text()) for n in cat_names]
    cat = max(cat_records, key=lambda r: r["selection_metrics"]["roc_auc"])["candidate"]
    names = ["lgb_enc_scalecv3", "lgb_enc_shared_tokens", cat]
    records = {n: json.loads((out / "experiments" / n / "metrics.json").read_text()) for n in names}
    margins = {n: logits(prediction(out / "experiments" / n / "selection_predictions.csv")) for n in names}
    cases = []
    for size in range(1, 4):
        for subset in combinations(names, size):
            p = expit(.5 * anchor_logit + .5 * np.mean([margins[n] for n in subset], axis=0))
            cases.append({"names": list(subset), "anchor_weight": .5, "each_candidate_weight": .5/size, **score_predictions(labels, p)})
    selected = max(cases, key=lambda r: r["roc_auc"])
    selection_record = {"anchor_metrics": anchor_metrics, "cases": cases, "selected": selected,
                        "catboost_candidates": cat_records,
                        "selection_note": "Seven additional subset blends on reused development. No new OOF or outer labels read. Nomination follows prior candidate screening; no significance claimed."}
    (out / "ensemble_selection.json").write_text(json.dumps(selection_record, indent=2, allow_nan=False))
    components = [{"name": "round3_anchor", "kind": "reference", "weight": .5,
                   "oof_path": "outputs/round3/oof_round3.csv", "submission_path": "outputs/round3/submission_round3.csv",
                   "recipe_path": "outputs/round3/final_recipe.json"}]
    for name in selected["names"]:
        record = records[name]
        count = record["used_iterations"]
        spec = {"name": name, "weight": selected["each_candidate_weight"],
                "base_class": record.get("base_class", "fraud_digit.DigitGLM"),
                "base_params": record["base_params"], "iterations": count,
                "kind": record["kind"] if count else "glm",
                "boost_params": record.get("boost_params", record.get("params", {}))}
        components.append(spec)
    inputs = ["data/train.csv", "data/test.csv", "data/sample_submission.csv",
              "src/fraud_pipeline.py", "src/fraud_digit.py", "src/fraud_digit_boost.py",
              "src/fraud_encoding_v4.py", "src/fraud_offset_v4.py",
              "scripts/cross_validate_round4.py", "scripts/aggregate_round4.py", "scripts/freeze_round4.py",
              "outputs/round3/oof_round3.csv", "outputs/round3/submission_round3.csv",
              "outputs/round3/final_recipe.json", "outputs/round4/references/gpt2_tokenizer/tokenizer.json"]
    recipe = {"frozen_at_utc": datetime.now(timezone.utc).isoformat(), "target_public": .956,
              "baseline_public": .95131, "public_source": "User report; new submission unscored",
              "folds": 5, "seed": 42, "components": components,
              "aggregation_space": "logit", "test_aggregation": {"cv_mean": .5, "full_fit": .5},
              "selection": selected, "additional_subset_blends_evaluated": len(cases),
              "input_sha256": {n: hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in inputs},
              "source_references": [
                  {"author": "kabartay", "url": "https://github.com/kabartay/playground-series-s6e11", "commit": "7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b", "license_path": "outputs/round3/references/kabartay_s6e11/LICENSE"},
                  {"author": "Rafael Augusto Belo Silva", "url": "https://github.com/rafaelbsdev/kaggle-slayer", "commit": "4fe70b24866500b40b3633aaa23abbb3d621d49e", "license_path": "outputs/round4/references/slayer_source/LICENSE"},
                  {"author": "OpenAI", "url": "https://huggingface.co/openai-community/gpt2", "license_path": "outputs/round4/references/gpt2_tokenizer/LICENSE", "use": "Tokenizer vocabulary only"}],
              "validation_note": "Fixed same five folds as round 3; post-selection OOF diagnostic. Do not tune blend weights using new OOF. Reference predictions reconstructed independently to 1.11e-16."}
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps({"selected": selected, "components": components, "recipe": str(recipe_path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
