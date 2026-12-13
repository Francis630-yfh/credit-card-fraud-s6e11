"""Bounded development-selection blend diagnostics, never an independent test."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


CAVEAT = ("These predictions and labels have already been inspected for candidate/model selection. "
          "All scores below, including cross-fitted meta scores, are reused development diagnostics, "
          "not independent CV/generalization estimates or Kaggle scores. Meta cross-fitting only "
          "withholds each row from fitting its meta learner; it does not undo prior selection reuse. "
          "No old outer predictions or external submissions are read and no submission is generated.")


def metrics(y, p):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
        raise ValueError("Non-finite or non-probability predictions")
    return {"roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7))), "rows": len(y)}


def family_of(record, name):
    value = str(record.get("family") or record.get("kind") or record.get("model") or name).lower()
    for token, family in (("lightgbm", "lightgbm"), ("catboost", "catboost"), ("xgboost", "xgboost"),
                          ("ebm", "ebm"), ("spline", "spline_additive"), ("pytorch", "neural"), ("mlp", "neural")):
        if token in value:
            return family
    return value


def analyze(output, baseline):
    anchor = pd.read_csv(baseline)
    if set(anchor.columns) != {"id", "y_true", "y_pred"} or anchor.id.isna().any() or not anchor.id.is_unique:
        raise ValueError("Invalid baseline selection schema or identifiers")
    if anchor.y_true.isna().any() or set(anchor.y_true.unique()) != {0, 1}:
        raise ValueError("Selection must have both binary target classes")
    ids, y = anchor.id, anchor.y_true.to_numpy(dtype=int)
    predictions, singles, skipped = {}, [], []
    paths = [baseline.parent / "metrics.json", *sorted((output / "experiments").glob("*/metrics.json"))]
    for path in paths:
        pred_path = path.parent / "selection_predictions.csv"
        if not pred_path.is_file():
            skipped.append({"path": str(path), "reason": "Selection file not yet present"})
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("holdout_metrics") is not None or record.get("config", {}).get("evaluate_holdout") is True:
            raise ValueError(f"Refusing an outer-evaluated candidate: {path}")
        frame = pd.read_csv(pred_path)
        if set(frame.columns) != {"id", "y_true", "y_pred"} or frame.id.isna().any() or not frame.id.is_unique:
            raise ValueError(f"Invalid selection file: {pred_path}")
        if len(frame) != len(ids) or set(frame.id) != set(ids):
            raise ValueError(f"Selection row IDs differ: {pred_path}")
        frame = frame.set_index("id").loc[ids]
        if not np.array_equal(frame.y_true.to_numpy(), y):
            raise ValueError(f"Selection labels differ: {pred_path}")
        name = "baseline_lightgbm_shallow_raw" if path == paths[0] else path.parent.name
        if name in predictions:
            raise ValueError(f"Duplicate candidate name: {name}")
        p = frame.y_pred.to_numpy(dtype=float)
        measured = metrics(y, p)
        reported = record.get("selection_metrics") or {}
        for key in ("roc_auc", "average_precision", "log_loss"):
            if key in reported and abs(measured[key] - float(reported[key])) > 1e-8:
                raise ValueError(f"Persisted predictions disagree with {key}: {path}")
        predictions[name] = p
        singles.append({"name": name, "type": "single", "family": family_of(record, name),
                        "components": [{"candidate": name, "weight": 1.0}], "formula": f"p = p[{name}]",
                        "metrics": measured, "source": str(path)})
    singles.sort(key=lambda r: (-r["metrics"]["roc_auc"], r["name"]))
    representatives = {}
    for row in singles:
        representatives.setdefault(row["family"], row["name"])
    families = list(representatives.values())
    main = families[:4]  # Six fixed pairs at most, not an unconstrained weight search.
    logits = {name: logit(np.clip(predictions[name], 1e-7, 1 - 1e-7)) for name in families}
    rows = singles.copy()

    def blend(names, weights, space, suffix):
        values = [logits[n] if space == "logit" else predictions[n] for n in names]
        mixed = sum(w * p for w, p in zip(weights, values))
        probability = expit(mixed) if space == "logit" else mixed
        terms = " + ".join(f"{w:.6g} * {'logit(p[' if space == 'logit' else 'p['}{n}]{')' if space == 'logit' else ''}" for n, w in zip(names, weights))
        rows.append({"name": f"{space}_{suffix}", "type": "fixed_blend", "space": space,
                     "components": [{"candidate": n, "weight": w} for n, w in zip(names, weights)],
                     "formula": f"p = expit({terms})" if space == "logit" else f"p = {terms}",
                     "metrics": metrics(y, probability)})

    for a, b in itertools.combinations(main, 2):
        for weight in (.25, .5, .75, 1.):
            for space in ("probability", "logit"):
                blend([a, b], [weight, 1 - weight], space, f"{a}__{b}__{weight:g}")
    if len(main) >= 3:
        for space in ("probability", "logit"):
            blend(main[:3], [1 / 3] * 3, space, "top3_uniform")
    meta_names = families[:5]
    for strength in (.01, .1):
        x = np.column_stack([logits[n] for n in meta_names])
        oof, fold_parameters = np.full(len(y), np.nan), []
        for fold, (fit, valid) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y)):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=1000, tol=1e-8))
            model.fit(x[fit], y[fit])
            oof[valid] = model.predict_proba(x[valid])[:, 1]
            scale, classifier = model.steps[0][1], model.steps[1][1]
            fold_parameters.append({"fold": fold, "weights": classifier.coef_[0].tolist(),
                                    "intercept": float(classifier.intercept_[0]), "means": scale.mean_.tolist(),
                                    "scales": scale.scale_.tolist(), "metrics": metrics(y[valid], oof[valid])})
        rows.append({"name": f"crossfit_logistic_meta_C{strength:g}", "type": "crossfit_meta", "C": strength,
                     "folds": 5, "shuffle": True, "seed": 42, "logit_input_clip": 1e-7,
                     "components": [{"candidate": n, "weights_by_fold": [f["weights"][j] for f in fold_parameters]}
                                    for j, n in enumerate(meta_names)], "fold_parameters": fold_parameters,
                     "formula": "p_i = expit(intercept_f + sum_j weight_fj * (logit(p_ij)-mean_fj)/scale_fj), f=held-out meta fold",
                     "metrics": metrics(y, oof), "evidence_caveat": CAVEAT})
    rows.sort(key=lambda r: (-r["metrics"]["roc_auc"], r["name"]))
    fixed = [r for r in rows if r["type"] == "fixed_blend"]
    best_single, best_fixed = singles[0], max(fixed, key=lambda r: r["metrics"]["roc_auc"]) if fixed else singles[0]
    gain = best_fixed["metrics"]["roc_auc"] - best_single["metrics"]["roc_auc"]
    eligible = [r for r in fixed if r["metrics"]["roc_auc"] >= best_fixed["metrics"]["roc_auc"] - .0001
                and r["metrics"]["roc_auc"] >= best_single["metrics"]["roc_auc"] + .0001]
    simple = lambda r: (sum(c["weight"] > 0 for c in r["components"]), r["space"] != "probability", -r["metrics"]["roc_auc"])
    recommended = min(eligible, key=simple) if gain >= .0001 and eligible else best_single
    # A constant predictor has undefined correlation; retain it explicitly as null.
    correlations = {"probability_pearson": pd.DataFrame({n: predictions[n] for n in families}).corr().replace({np.nan: None}).to_dict(),
                    "logit_pearson": pd.DataFrame(logits).corr().replace({np.nan: None}).to_dict()}
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "evidence_caveat": CAVEAT,
              "selection_row_id_sha256": hashlib.sha256(ids.to_numpy(dtype="<i8").tobytes()).hexdigest(),
              "hash_method": "Ordered little-endian int64 ID bytes", "family_representatives": representatives,
              "fixed_blend_pool": main, "meta_pool": meta_names, "correlations": correlations,
              "best_single": best_single, "best_fixed_blend": best_fixed, "fixed_gain_vs_single": gain,
              "conservative_recommendation": recommended,
              "recommendation_rule": "Require >=0.0001 fixed-blend AUC gain; within 0.0001 of best fixed, prefer fewer components and probability space. Crossfit-meta is diagnostic only, never automatically promoted.",
              "analyses": rows, "skipped_incomplete": skipped}
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"name": r["name"], "type": r["type"], "family": r.get("family"), **r["metrics"],
                   "formula": r["formula"], "components": json.dumps(r["components"])} for r in rows]).to_csv(output / "optimization_comparison.csv", index=False)
    (output / "blend_analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"single": best_single["name"], "single_auc": best_single["metrics"]["roc_auc"],
                      "fixed": best_fixed["name"], "fixed_auc": best_fixed["metrics"]["roc_auc"],
                      "diagnostic_best": rows[0]["name"], "diagnostic_auc": rows[0]["metrics"]["roc_auc"],
                      "recommended": recommended["name"], "candidates": len(singles)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/optimization"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/server_run/experiments/lightgbm_shallow_raw/selection_predictions.csv"))
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        analyze(args.output_dir, args.baseline)
