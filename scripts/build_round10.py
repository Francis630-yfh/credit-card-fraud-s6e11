"""Export two unscored middle-shrink probes from a credited public frontier.

Only four pinned numerical CSV inputs are mandatory: the official sample,
the .95798 reference, the author's .95794 reference and scored .95799 output.
No training labels, network, old AG inputs, or diagnostic NPYs are used.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), "/tmp/fraud-competition-deps"]
import numpy as np
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions, export_submission

HELPER = ROOT / "scripts/analyze_round10_frontier.py"
HELPER_SHA256 = "4b7c8d88c273c832f14bfd4b5542488e5dac03fa2211fb552f1a26825ab3b5d5"
EXPORTER = ROOT / "src/fraud_public_v6.py"
EXPORTER_SHA256 = "6828e249f803faea05824f1e6ab083b3c0033817f0002961a6b1a91c2942fdb5"
for path, expected in ((HELPER, HELPER_SHA256), (EXPORTER, EXPORTER_SHA256)):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Pinned implementation differs: {path.name}")
from analyze_round10_frontier import INPUTS, SOURCE, rebuild, sha

SPECS = (("frontier_s032", .32, "submission_round10_middle_s032.csv"),
         ("frontier_s064", .64, "submission_round10_middle_s064.csv"))


def digest_int64(values):
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<i8").tobytes()).hexdigest()


def main():
    sample, predictions, diagnostic = rebuild()
    # Source .16 replay must succeed before either new prediction is exported.
    if diagnostic["reference_checks"]["source_scored_s016_winner"]["rank_mismatch_rows"] != 0:
        raise ValueError("Public source .16 ordering failed verification")
    anchor = align_csv_predictions(ROOT / INPUTS["reference98"][0], sample.id)
    frozen = anchor <= .105
    frozen_count = int(frozen.sum())
    anchor_ranks = rankdata(anchor)
    ids = sample.id.to_numpy(dtype=np.int64)
    prefix_ids = ids[np.lexsort((ids, anchor))[:frozen_count]]
    freeze_metadata = {
        "reference_threshold": .105, "rows": frozen_count,
        "membership_ids_original_sample_order_int64le_sha256": digest_int64(ids[frozen]),
        "prefix_order_ids_sorted_score_then_id_int64le_sha256": digest_int64(prefix_ids),
        "raw_values_preserved_before_safe_export": True,
        "complete_ranking_and_ties_preserved_after_safe_export": True,
        "probability_scale_changed_by_rank_encoding": True,
    }
    out = ROOT / "outputs/round10/final"
    out.mkdir(parents=True, exist_ok=True)
    recipe = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": diagnostic["method"],
        "user_measured_baseline": {
            "candidate": "Round9 w1.00", "public_score": .95777,
            "reported_date": "2026-11-30", "evidence": "User report in this conversation",
            "relationship_to_new_source": "Previous own submission; not the new public frontier's baseline score",
        },
        "public_source": SOURCE,
        "public_source_scored_output_sha256": INPUTS["winner99"][1],
        "source_score_is_not_a_new_submission_score": True,
        "new_public_score": None, "new_cv_score": None,
        "input_sha256": diagnostic["input_sha256"],
        "code_sha256": {
            "scripts/build_round10.py": sha(Path(__file__)),
            "scripts/analyze_round10_frontier.py": HELPER_SHA256,
            "src/fraud_public_v6.py": EXPORTER_SHA256,
        },
        "reference_checks": diagnostic["reference_checks"],
        "parameters": {**diagnostic["parameters"], "coefficients": [.32, .64]},
        "formula": diagnostic["formula"],
        "frozen_prefix": freeze_metadata,
        "safe_export": "average_rank/(N+1), fixed 15 decimals; complete ordering and ties preserved",
        "selection_note": "Exactly two predeclared extensions (.32 and .64) of the public source's successfully scored .16 middle correction. .32 is also the source author's unscored follow-up. No score forecast or independent matched-OOF improvement is asserted.",
        "source_provenance": "Numerical public output files from areebbb Notebook version 34/run 375927806. Original source files are retained locally for audit, not required by this numerical reproduction.",
        "train_labels_read": False, "new_model_training": False,
        "external_predictions_used": True, "deterministic": True,
        "random_seed": None, "automatic_submission_performed": False,
        "candidates": [],
    }
    for name, coefficient, filename in SPECS:
        prediction = predictions[name]
        if np.any(rankdata(prediction)[frozen] != anchor_ranks[frozen]):
            raise ValueError(f"Frozen raw ranks differ: {name}")
        validation = export_submission(sample.id, prediction, out / filename, rank_encode=True)
        exported = align_csv_predictions(out / filename, sample.id)
        exported_ranks = rankdata(exported)
        raw_ranks = rankdata(prediction)
        rank_mismatch = int(np.count_nonzero(exported_ranks != raw_ranks))
        frozen_mismatch = int(np.count_nonzero(exported_ranks[frozen] != anchor_ranks[frozen]))
        exported_prefix_ids = ids[np.lexsort((ids, exported))[:frozen_count]]
        prefix_exact = bool(np.array_equal(exported_prefix_ids, prefix_ids))
        if rank_mismatch or frozen_mismatch or not prefix_exact:
            raise ValueError(f"Serialized full ordering or frozen prefix differs: {name}")
        frozen_check = {
            "complete_raw_vs_exported_rank_mismatch_rows": rank_mismatch,
            "frozen_rank_mismatch_rows_vs_reference": frozen_mismatch,
            "frozen_prefix_membership_and_order_exact": prefix_exact,
            "prefix_order_ids_int64le_sha256": digest_int64(exported_prefix_ids),
            "probability_scale_changed_but_ordering_preserved": True,
        }
        candidate = {
            "name": name, "coefficient": coefficient,
            "new_public_score": None, "new_cv_score": None,
            "rank_changes_vs_source_scored_winner": diagnostic["candidates"][name]["rank_changes_vs_source_scored_winner"],
            "frozen_prefix_check": frozen_check, "validation": validation,
        }
        recipe["candidates"].append(candidate)
        print(json.dumps({"candidate": name, "coefficient": coefficient,
            "rows": len(sample), "csv_sha256": validation["csv_sha256"],
            "zip": validation["zip"], "zip_bytes": validation["zip_bytes"],
            "frozen_prefix_check": frozen_check}, allow_nan=False), flush=True)
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2, allow_nan=False) + "\n")
    (out / "validation.json").write_text(json.dumps({
        "passed": True, "reference_checks": recipe["reference_checks"],
        "frozen_prefix": freeze_metadata,
        "candidates": {entry["name"]: {
            "validation": entry["validation"], "frozen_prefix_check": entry["frozen_prefix_check"]}
            for entry in recipe["candidates"]},
        "new_public_score": None, "new_cv_score": None,
    }, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
