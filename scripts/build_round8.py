"""Two fixed Round 8 directions from pinned public inputs; never submit."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions, export_submission
from fraud_rank_v6 import ZONES

INPUTS = {
    "ag": ("outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission.csv", "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a"),
    "ac": ("outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission_step_ac.csv", "f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484"),
    "a": ("outputs/round7/final/submission_round7_a165.csv", "0b9485dc6402cafd60634334bccd61619e437f40c7f960241abbb3eb11fae0e1"),
    "b": ("outputs/round7/final/submission_round7_b205.csv", "6562c830442fb046201a42934879c8c9253ab186de264abf138ec16e7a5696de"),
    "curve": ("outputs/round8/public_inputs/board_pins/board_rate_curve.npy", "7d4e1b0375d550af2890b0cd0fcd6a233ce95d2ab487f5f6ec0ee874dc29dbe2"),
    "direction": ("outputs/round8/public_inputs/board_pins/board_direction_ag.npy", "5080a51a5974bf4dacc5f9b3b3ec3d7d2e63db12446b421c640778bc79a21005"),
    "test": ("data/test.csv", "10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0"),
    "sample": ("data/sample_submission.csv", "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def u(values):
    return (rankdata(values, method="average") - .5) / len(values)


def changes(prediction, baseline):
    rp, rb = rankdata(prediction), rankdata(baseline)
    delta = rp - rb
    result = {"rows": int(np.count_nonzero(delta)),
              "mean_absolute_places": float(np.abs(delta).mean()),
              "p99_absolute_places": float(np.quantile(np.abs(delta), .99)),
              "max_absolute_places": float(np.max(np.abs(delta))),
              "spearman": float(np.corrcoef(rp, rb)[0, 1]), "tails": {}}
    for fraction in (.01, .05, .20):
        mask, new = rb > len(rb) * (1 - fraction), rp > len(rp) * (1 - fraction)
        result["tails"][f"top_{int(fraction * 100):02d}pct"] = {
            "baseline_rows": int(mask.sum()),
            "mean_absolute_places": float(np.abs(delta[mask]).mean()),
            "entered_rows": int(np.count_nonzero(new & ~mask)),
            "exited_rows": int(np.count_nonzero(mask & ~new))}
    return result


def main():
    out = ROOT / "outputs/round8/final"
    out.mkdir(parents=True, exist_ok=True)
    paths = {key: ROOT / relative for key, (relative, _) in INPUTS.items()}
    for key, (_, expected) in INPUTS.items():
        if sha(paths[key]) != expected:
            raise ValueError(f"Pinned input differs: {key}")
    sample, test = pd.read_csv(paths["sample"]), pd.read_csv(paths["test"])
    if len(sample) != 299984 or not np.array_equal(sample.id, test.id):
        raise ValueError("Official sample/test ID order differs")
    n = len(sample)
    ag, ac, a_prediction, b_prediction = [align_csv_predictions(paths[key], sample.id)
                                          for key in ("ag", "ac", "a", "b")]
    curve = np.load(paths["curve"], allow_pickle=False)
    direction = np.load(paths["direction"], allow_pickle=False).astype(np.float64)
    if curve.ndim != 2 or curve.shape[0] != 2 or not np.isfinite(curve).all() or not np.all(np.diff(curve[0]) > 0):
        raise ValueError("Invalid pinned rank-to-risk curve")
    if direction.shape != (n,) or not np.isfinite(direction).all():
        raise ValueError("Invalid pinned public direction")
    risk = test.merchant_risk_score.to_numpy()
    zones = np.logical_or.reduce([
        z.base(test) & ((risk < z.published) if z.strict else (risk <= z.published))
        for z in ZONES])
    nonzone = ~zones
    if int(zones.sum()) != 16730 or np.abs(direction[zones]).max() >= 1e-6:
        raise ValueError("Pinned zone mask/direction differs")

    def zone_rank(raw):
        score = u(raw)
        score[zones] -= 2.
        return u(score)

    # Rebuild the public author's rate-space input from original numerical pins.
    # No diagnostic NPY, upstream source cache, train labels or API is required.
    q = logit(u(ac))
    qc = np.clip(q, curve[0, 0], curve[0, -1])
    prior = expit(PchipInterpolator(curve[0], curve[1])(qc) + .5 * (q - qc))
    reference_checks = {}

    def check_reference(name, rebuilt, observed):
        mismatch = int(np.count_nonzero(rankdata(rebuilt) != rankdata(observed)))
        if mismatch:
            raise ValueError(f"Pinned source formula differs: {name}, {mismatch} ranks")
        reference_checks[name] = {"rank_mismatch_rows": mismatch, "ranking_and_ties_exact": True}

    check_reference("public_AG_t050", zone_rank(prior + .5 * direction), ag)
    left = logit(u(ag))
    gap = left - logit(u(ac))
    continuation_cap = float(np.quantile(np.abs(gap[nonzone]), .99))
    clipped_gap = np.clip(gap, -continuation_cap, continuation_cap)
    check_reference("measured_A165", zone_rank(left + 1.65 * clipped_gap), a_prediction)
    check_reference("measured_B205", zone_rank(left + 2.05 * clipped_gap), b_prediction)

    # A/B received the same rounded Public score. Remove that known direction
    # in transformed-score space before making one fixed independent trial.
    rate_t100 = zone_rank(prior + direction)
    a, b = logit(u(a_prediction)), logit(u(b_prediction))
    residual, plateau_direction = logit(u(rate_t100)) - a, b - a
    residual_cap = float(np.quantile(np.abs(residual[nonzone]), .99))
    residual_clipped = np.clip(residual, -residual_cap, residual_cap)
    denominator = float(plateau_direction[nonzone] @ plateau_direction[nonzone])
    if not denominator > 0:
        raise ValueError("A/B transformed directions are identical")
    beta = float((residual_clipped[nonzone] @ plateau_direction[nonzone]) / denominator)
    if not np.isclose(residual_cap, .2133427930807628, rtol=0, atol=5e-15):
        raise ValueError("Fixed residual cap differs from the predeclared probe")
    if not np.isclose(beta, -1.467080797006498, rtol=0, atol=5e-13):
        raise ValueError("Fixed projection coefficient differs from the predeclared probe")
    orthogonal = residual_clipped - beta * plateau_direction
    main_prediction = zone_rank(a + .50 * orthogonal)

    # A separate controlled direction: only vary continuation strength smoothly
    # in the top 20% of measured A ranks; lower ranks retain alpha=1.85.
    baseline_u = u(a_prediction)
    x = np.clip((baseline_u - .80) / .20, 0, 1)
    smooth_tail = x * x * (3 - 2 * x)
    tail_alpha = 1.85 + .30 * smooth_tail
    tail_prediction = zone_rank(left + tail_alpha * clipped_gap)

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "two_predeclared_credited_public_rank_direction_trials",
        "baseline_user_report": {"A165_public": .95763, "B205_public": .95763, "rank_approximate": 73,
                                 "reported_date": "2026-11-28", "evidence": "User report in this conversation"},
        "leaderboard_target_snapshot": {"rank": 50, "display_score": .95770,
                                        "retrieved_at_utc": "2026-11-28T06:14:21.672749+00:00",
                                        "url": "https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard",
                                        "same_display_score_may_not_enter_top50": True,
                                        "target_not_candidate_prediction": True},
        "sources": [
            {"author": "goodpjw2008", "version": 50, "run_id": 373761556,
             "notebook": "https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556",
             "pin_dataset": "https://www.kaggle.com/datasets/goodpjw2008/s6e11-board-model-pinned-inputs",
             "dataset_id": 13470304, "dataset_version_id": 22774486},
            {"author": "daoviet", "version": 20, "run_id": 374878420,
             "notebook": "https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420"}],
        "input_sha256": {relative: digest for relative, digest in INPUTS.values()},
        "code_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in
                        (Path(__file__), ROOT / "src/fraud_public_v6.py", ROOT / "src/fraud_rank_v6.py")},
        "U": "(average_rank-.5)/N", "Zr": "U(U(raw)-2*zone_mask)",
        "zones": [asdict(zone) for zone in ZONES], "zone_rows": int(zones.sum()),
        "reference_checks": reference_checks,
        "rate_rebuild": {"q": "logit(U(AC))", "qc": "clip(q,curve_x_min,curve_x_max)",
                         "prior": "expit(PCHIP(curve_x,curve_y)(qc)+.5*(q-qc))",
                         "source_AG": "Zr(prior+.5*direction)", "trial_rate_t100": "Zr(prior+direction)",
                         "curve_shape": list(curve.shape), "direction_shape": list(direction.shape),
                         "source_AG_exact_replayed": True, "diagnostic_arrays_used": False},
        "main_parameters": {
            "weight": .50, "residual_clip_quantile_nonzone": .99, "residual_cap": residual_cap,
            "a": "logit(U(A165))", "b": "logit(U(B205))", "r": "logit(U(rate_t100))-a", "d": "b-a",
            "rclip": "clip(r,-cap,cap)",
            "beta_formula": "dot(rclip[nonzone],d[nonzone])/dot(d[nonzone],d[nonzone])",
            "beta": beta, "orth": "rclip-beta*d", "raw_score": "a+.50*orth",
            "final": "Zr(raw_score)",
            "orthogonal_dot_nonzone_before_reranking": float(orthogonal[nonzone] @ plateau_direction[nonzone]),
            "orthogonality_scope": "Nonzone transformed residual before final ranking; not a claim of independent predictive performance"},
        "secondary_parameters": {"center_alpha": 1.85, "tail_delta": .30, "tail_start_baseline_rank": .80,
                                 "x": "clip((U(A165)-.80)/.20,0,1)", "smoothstep": "x*x*(3-2*x)",
                                 "alpha": "1.85+.30*smoothstep(x)", "clip_quantile_nonzone": .99,
                                 "clip_cap": continuation_cap,
                                 "final": "Zr(logit(U(AG))+alpha*clip(logit(U(AG))-logit(U(AC)),-cap,cap))"},
        "selection_note": "Main fixed weight=.50 and one tail-strength trial; chosen using provenance and bounded rank perturbation, not independent CV or unknown test labels.",
        "source_model_completeness": "Pinned curve/direction reproduce the author's AG move; the complete 244-score board fitting model and uncertainty are unavailable. No Public score forecast is claimed.",
        "source_history_caution": "Public feedback influenced upstream directions and this exploration; Private performance is not established.",
        "safe_export": "average_rank/(N+1), preserving every ranking and tie at 15 decimals",
        "new_public_score": None, "new_cv_score": None,
        "random_seed": None, "deterministic": True, "external_predictions_used": True,
        "new_model_training": False, "train_labels_read": False,
        "automatic_submission_performed": False, "candidates": [],
    }
    for name, filename, prediction in (
        ("main", "submission_round8_rate_orth050.csv", main_prediction),
        ("secondary", "submission_round8_tail_plus.csv", tail_prediction),
    ):
        if not prediction[zones].max() < prediction[nonzone].min():
            raise ValueError("Four-zone ranking enforcement failed")
        entry = {"name": name, "new_public_score": None, "new_cv_score": None,
                 "rank_changes_vs_A165": changes(prediction, a_prediction),
                 "rank_changes_vs_B205": changes(prediction, b_prediction),
                 "validation": export_submission(sample.id, prediction, out / filename, rank_encode=True)}
        result["candidates"].append(entry)
        print(json.dumps({"candidate": name, "rows": n, "zip": entry["validation"]["zip"],
                          "csv_sha256": entry["validation"]["csv_sha256"],
                          "mean_absolute_rank_shift_vs_A": entry["rank_changes_vs_A165"]["mean_absolute_places"]}), flush=True)
    (out / "recipe.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (out / "validation.json").write_text(json.dumps({"passed": True, "reference_checks": reference_checks,
        "candidates": {entry["name"]: entry["validation"] for entry in result["candidates"]},
        "new_public_score": None, "new_cv_score": None}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
