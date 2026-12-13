"""Seven fixed, label-free Round 8 rank diagnostics; no CSV export or submit."""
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
from scipy.special import logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions
from fraud_rank_v6 import ZONES

OUT = ROOT / "outputs/round8/diagnostics/local_directions"
SPECS = [
    {"name": "center_a185_q990", "kind": "continuation", "alpha": 1.85, "clip_quantile": .99},
    {"name": "a185_q975", "kind": "continuation", "alpha": 1.85, "clip_quantile": .975},
    {"name": "a185_q995", "kind": "continuation", "alpha": 1.85, "clip_quantile": .995},
    {"name": "a185_q1000", "kind": "continuation", "alpha": 1.85, "clip_quantile": 1.},
    {"name": "tail_plus030", "kind": "tail_gradient", "alpha": 1.85, "clip_quantile": .99, "tail_delta": .30},
    {"name": "tail_minus030", "kind": "tail_gradient", "alpha": 1.85, "clip_quantile": .99, "tail_delta": -.30},
    {"name": "ab_rank_mean", "kind": "rank_average", "weight_b": .5},
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def u(values):
    return (rankdata(values, method="average") - .5) / len(values)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {
        "ag": ROOT / "outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission.csv",
        "ac": ROOT / "outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission_step_ac.csv",
        "a": ROOT / "outputs/round7/final/submission_round7_a165.csv",
        "b": ROOT / "outputs/round7/final/submission_round7_b205.csv",
        "test": ROOT / "data/test.csv", "sample": ROOT / "data/sample_submission.csv",
    }
    expected = {
        "ag": "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a",
        "ac": "f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484",
        "a": "0b9485dc6402cafd60634334bccd61619e437f40c7f960241abbb3eb11fae0e1",
        "b": "6562c830442fb046201a42934879c8c9253ab186de264abf138ec16e7a5696de",
        "test": "10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0",
        "sample": "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa",
    }
    for key, path in paths.items():
        if sha(path) != expected[key]:
            raise ValueError(f"Pinned input changed: {key}")
    sample, test = pd.read_csv(paths["sample"]), pd.read_csv(paths["test"])
    if len(sample) != 299984 or not np.array_equal(sample.id, test.id):
        raise ValueError("Official sample/test row mismatch")
    n = len(sample)
    ag, ac, baseline_a, baseline_b = [align_csv_predictions(paths[key], sample.id)
                                      for key in ("ag", "ac", "a", "b")]
    rank_a, rank_b = rankdata(baseline_a), rankdata(baseline_b)
    baseline_u = (rank_a - .5) / n
    risk = test.merchant_risk_score.to_numpy()
    zones = np.logical_or.reduce([
        z.base(test) & ((risk < z.published) if z.strict else (risk <= z.published))
        for z in ZONES])
    if int(zones.sum()) != 16730:
        raise ValueError("Published zones differ")
    left, right = logit(u(ag)), logit(u(ac))
    gap = left - right
    nonzone = ~zones
    cap99 = float(np.quantile(np.abs(gap[nonzone]), .99))

    def encode(raw):
        score = u(raw)
        score[zones] -= 2.
        return u(score)

    for alpha, observed in ((1.65, rank_a), (2.05, rank_b)):
        if not np.array_equal(rankdata(encode(left + alpha * np.clip(gap, -cap99, cap99))), observed):
            raise ValueError("Previously submitted A/B source formula does not match")

    smooth_x = np.clip((baseline_u - .80) / .20, 0, 1)
    smooth_tail = smooth_x * smooth_x * (3 - 2 * smooth_x)
    masks = {"all": np.ones(n, dtype=bool), "nonzone": nonzone,
             **{f"top_{int(f*100):02d}pct": rank_a > n * (1 - f) for f in (.01, .05, .20)}}

    def displacement(candidate_ranks, observed_ranks=rank_a):
        delta = candidate_ranks - observed_ranks
        out = {}
        for name, mask in masks.items():
            part = delta[mask]
            out[name] = {"rows": int(mask.sum()), "changed_rows": int(np.count_nonzero(part)),
                         "up_rows": int(np.count_nonzero(part > 0)), "down_rows": int(np.count_nonzero(part < 0)),
                         "mean_absolute_places": float(np.mean(np.abs(part))),
                         "p99_absolute_places": float(np.quantile(np.abs(part), .99)),
                         "max_absolute_places": float(np.max(np.abs(part))),
                         "net_places": float(part.sum())}
            if name.startswith("top_"):
                threshold = n - int(mask.sum())
                new_members = candidate_ranks > threshold
                old_members = observed_ranks > threshold
                out[name]["membership_leaving_rows"] = int(np.count_nonzero(old_members & ~new_members))
                out[name]["membership_entering_rows"] = int(np.count_nonzero(~old_members & new_members))
        out["spearman"] = float(np.corrcoef(candidate_ranks, observed_ranks)[0, 1])
        out["shift_with_gap_direction_rows"] = int(np.count_nonzero(delta * gap > 0))
        out["shift_against_gap_direction_rows"] = int(np.count_nonzero(delta * gap < 0))
        return out

    scores, ranking, summaries = {}, {}, {}
    center_raw = left + 1.85 * np.clip(gap, -cap99, cap99)
    center_ranks = rankdata(encode(center_raw))
    for spec in SPECS:
        name = spec["name"]
        if spec["kind"] == "rank_average":
            score = u(.5 * rank_a + .5 * rank_b)
            raw_info = {"cap": None, "alpha_min": None, "alpha_max": None,
                        "raw_changed_by_clipping_rows_nonzone": None,
                        "clip_contribution_vs_unclipped_same_alpha": None}
        else:
            cap = float(np.quantile(np.abs(gap[nonzone]), spec["clip_quantile"]))
            alpha = (np.full(n, spec["alpha"]) if spec["kind"] == "continuation"
                     else spec["alpha"] + spec["tail_delta"] * smooth_tail)
            raw = left + alpha * np.clip(gap, -cap, cap)
            score = encode(raw)
            unclipped_ranks = rankdata(encode(left + alpha * gap))
            raw_info = {"cap": cap, "alpha_min": float(alpha.min()), "alpha_max": float(alpha.max()),
                        "raw_changed_by_clipping_rows_nonzone": int(np.count_nonzero((np.abs(gap) > cap) & nonzone)),
                        "raw_clipped_positive_rows_nonzone": int(np.count_nonzero((gap > cap) & nonzone)),
                        "raw_clipped_negative_rows_nonzone": int(np.count_nonzero((gap < -cap) & nonzone)),
                        "clipped_rows_by_baseline_tail": {mask_name: int(np.count_nonzero((np.abs(gap) > cap) & mask & nonzone))
                                                         for mask_name, mask in masks.items()},
                        "clip_contribution_vs_unclipped_same_alpha": displacement(rankdata(score), unclipped_ranks),
                        "raw_changes_vs_center_rows_nonzone": int(np.count_nonzero((raw != center_raw) & nonzone)),
                        "raw_change_vs_center_abs_p99_nonzone": float(np.quantile(np.abs(raw[nonzone] - center_raw[nonzone]), .99))}
        if not np.isfinite(score).all() or not score[zones].max() < score[nonzone].min():
            raise ValueError(f"Invalid score or zone ordering: {name}")
        ranks = rankdata(score)
        path = OUT / (name + ".npy")
        np.save(path, score, allow_pickle=False)
        if not np.array_equal(np.load(path, allow_pickle=False), score):
            raise ValueError(f"NPY serialization differs: {name}")
        scores[name], ranking[name] = score, ranks
        summaries[name] = {"spec": spec, "npy": path.relative_to(ROOT).as_posix(), "sha256": sha(path),
                           "rows": n, "zone_ordering_valid": True,
                           "vs_a165": displacement(ranks), "vs_b205": displacement(ranks, rank_b),
                           "vs_center185_q99": displacement(ranks, center_ranks), "raw_components": raw_info,
                           "new_public_score": None, "new_cv_score": None}
    pairwise = {}
    for index, name in enumerate(ranking):
        for other in list(ranking)[index + 1:]:
            delta = ranking[name] - ranking[other]
            pairwise[name + " | " + other] = {"changed_rows": int(np.count_nonzero(delta)),
                                               "mean_absolute_places": float(np.mean(np.abs(delta))),
                                               "mean_absolute_places_top01pct": float(np.mean(np.abs(delta[masks["top_01pct"]]))),
                                               "mean_absolute_places_top05pct": float(np.mean(np.abs(delta[masks["top_05pct"]])))}
    summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "method": "predeclared_label_free_local_direction_diagnostics",
               "baseline_feedback": {"alpha_165_public": .95763, "alpha_205_public": .95763, "rank_approximate": 73,
                                     "evidence": "User report relayed by parent task; no API score verification"},
               "code_sha256": sha(Path(__file__)),
               "input_sha256": {paths[key].relative_to(ROOT).as_posix(): expected[key] for key in paths},
               "predeclared_specs": SPECS, "tail_gradient": "alpha=1.85+delta*smoothstep(clip((baseline_A_U-.80)/.20,0,1))",
               "tails_definition": "Displacement subsets use fixed A=1.65 top ranks. Membership changes compare the candidate and named reference's global top-k sets at that subset's k; no labels are used.",
               "U": "(average_rank-.5)/N", "zone_rows": int(zones.sum()), "reference_formula_checks": "A/B both exact",
               "gap_abs_quantiles_nonzone": {str(q): float(np.quantile(np.abs(gap[nonzone]), q)) for q in (.95, .975, .99, .995, 1)},
               "a_vs_b_displacement": displacement(rank_b), "candidates": summaries, "pairwise_rank_distances": pairwise,
               "train_labels_read": False, "test_labels_available": False, "candidate_performance_known": False,
               "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False,
               "selection_note": "Geometric rank changes describe perturbation, not improvement. Equal rounded A/B Public scores do not establish a flat optimum or identify beneficial row moves."}
    (OUT / "analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    compact = {name: {"cap": entry["raw_components"]["cap"],
                      "mean_abs_vs_A": entry["vs_a165"]["all"]["mean_absolute_places"],
                      "mean_abs_vs_center": entry["vs_center185_q99"]["all"]["mean_absolute_places"],
                      "top1_mean_abs_vs_A": entry["vs_a165"]["top_01pct"]["mean_absolute_places"],
                      "top5_mean_abs_vs_A": entry["vs_a165"]["top_05pct"]["mean_absolute_places"],
                      "top1_entering": entry["vs_a165"]["top_01pct"]["membership_entering_rows"]}
               for name, entry in summaries.items()}
    print(json.dumps({"passed": True, "analysis": str(OUT / "analysis.json"), "candidates": compact}, indent=2))


if __name__ == "__main__":
    main()
