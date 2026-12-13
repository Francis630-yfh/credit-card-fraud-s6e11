"""Aligned, repeated-development comparison of candidates from the third round."""
from __future__ import annotations
import json
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round3"


def main():
    anchor_path = ROOT / "outputs/optimization/experiments/ebm_interactions/selection_predictions.csv"
    anchor = pd.read_csv(anchor_path)
    paths = [anchor_path.parent / "metrics.json", *sorted(OUT.rglob("metrics.json"))]
    rows, predictions = [], {}
    for path in paths:
        if "cv" in path.relative_to(ROOT).parts or "references" in path.parts:
            continue
        record = json.loads(path.read_text())
        prediction_path = path.with_name("selection_predictions.csv")
        if not prediction_path.is_file():
            continue
        frame = pd.read_csv(prediction_path)
        assert frame.id.is_unique and set(frame.id) == set(anchor.id)
        frame = frame.set_index("id").loc[anchor.id]
        assert np.array_equal(frame.y_true, anchor.y_true)
        p = frame.y_pred.to_numpy()
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        name = "previous_ebm" if path == paths[0] else path.parent.name
        metrics = {"roc_auc": float(roc_auc_score(anchor.y_true, p)),
                   "average_precision": float(average_precision_score(anchor.y_true, p)),
                   "log_loss": float(log_loss(anchor.y_true, np.clip(p, 1e-7, 1 - 1e-7)))}
        reported = record.get("selection_metrics", record.get("selection", {}))
        for key in metrics:
            if key in reported:
                assert abs(metrics[key] - reported[key]) < 1e-8
        predictions[name] = p
        rows.append({"name": name, "type": "single", **metrics, "source": str(path.relative_to(ROOT))})
    singles = sorted(rows, key=lambda row: -row["roc_auc"])
    # Only fixed weights between different feature/model families; scores remain
    # reused development diagnostics and do not certify future leaderboard AUC.
    if len(singles) > 1:
        core = [name for name in ["digit_boost_m20", "digit_boost_multismooth", "digit_boost_multismooth_nospline", "digit_glm_multismooth", "previous_ebm", "frequency_ebm12"] if name in predictions]
        for best, partner in itertools.combinations(core, 2):
            for weight in [.25, .5, .75]:
                p = expit((1-weight) * logit(np.clip(predictions[best], 1e-7, 1-1e-7))
                          + weight * logit(np.clip(predictions[partner], 1e-7, 1-1e-7)))
                rows.append({"name": f"{best}+{weight:g}*{partner}", "type": "fixed_logit_blend",
                             "roc_auc": roc_auc_score(anchor.y_true, p),
                             "average_precision": average_precision_score(anchor.y_true, p),
                             "log_loss": log_loss(anchor.y_true, np.clip(p, 1e-7, 1-1e-7)), "source": "fixed reused-development blend"})
    table = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    table.to_csv(OUT / "development_comparison.csv", index=False)
    print(table[["name", "type", "roc_auc", "average_precision"]].to_string(index=False))


if __name__ == "__main__":
    main()
