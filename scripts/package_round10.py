"""Independently verify the Round 10 shrinkage recipe and rebuild its package."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
import numpy as np
import pandas as pd
from scipy.special import logit

ROUND = ROOT / "outputs/round10"
FINAL = ROUND / "final"
TARGET = ROUND / "fraud_round10_materials.zip"
SOURCE_DIR = "outputs/round10/public_inputs/areebbb_v34/"
INPUTS = {
    SOURCE_DIR + "submission.csv": "f161437d63aec7acbcbd87556bc8d6018cbb99456530b64b84fdd0411cf974ff",
    SOURCE_DIR + "n32_exact.csv": "0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7",
    SOURCE_DIR + "n30_lm20.csv": "a932bed25f58a7f39c769f57a922ee56e3bdee30d4bf190bae7528ea46492cbd",
    "data/sample_submission.csv": "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa",
}
CANDIDATES = {"submission_round10_middle_s032": .32,
              "submission_round10_middle_s064": .64}
DOCUMENTS = [
    "README_ROUND10.md", "scripts/build_round10.py", "scripts/package_round10.py",
    "scripts/analyze_round10_frontier.py",
    "src/fraud_public_v6.py", "outputs/round10/baseline_feedback.json",
    "outputs/round10/final/recipe.json", "outputs/round10/final/validation.json",
    "outputs/round10/independent_audit.json",
    "outputs/round10/references/research/leaderboard_snapshot.json",
    "outputs/round10/references/research/round10_public_method_notes.json",
    "outputs/round10/references/research/areeb_winner_reconstruction.json",
    "outputs/round10/references/public_input_manifest.json",
    "outputs/round10/references/research/current_csv_audit.json",
    "outputs/round10/diagnostics/frontier_geometry.json",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def ranks(values):
    return pd.Series(values).rank(method="average").to_numpy()


def prediction(path, ids):
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.columns.tolist() != ["id", "is_fraud"]:
        raise ValueError(f"Prediction columns differ: {path}")
    if len(frame) != 299984 or not frame.id.is_unique or not np.array_equal(frame.id.to_numpy(), ids):
        raise ValueError(f"Prediction rows or ID order differ: {path}")
    values = frame.is_fraud.to_numpy(np.float64)
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f"Prediction null, finite or range check failed: {path}")
    return values


def independent_formula(ids):
    source, anchor, old = [prediction(ROOT / (SOURCE_DIR + name), ids)
                           for name in ("submission.csv", "n32_exact.csv", "n30_lm20.csv")]
    frozen = anchor <= .105
    active = ~frozen
    n = len(anchor)
    if int(frozen.sum()) != 31498 or int(active.sum()) != 268486:
        raise ValueError("Frozen prefix is smaller than the source's parked region")
    active_rank = (ranks(anchor[active]) - .5) / active.sum()
    old_rank = (ranks(old[active]) - .5) / active.sum()
    active_logit = logit(active_rank)
    gap = active_logit - logit(old_rank)
    cap = float(np.quantile(np.abs(gap), .985))
    if not np.isclose(cap, .07719767696877214, rtol=0, atol=2e-14):
        raise ValueError(f"Pinned shrinkage clipping cap differs: {cap}")
    clipped = np.maximum(-cap, np.minimum(gap, cap))
    gate = np.interp(anchor[active], [.105, .30, .78, .96, 1.], [0., .4, 1., .3, 0.])

    def reconstruct(coefficient):
        result = anchor.copy()
        ordering = active_logit - coefficient * gate * clipped
        result[active] = (ranks(ordering) - .5 + frozen.sum()) / n
        if not np.array_equal(result[frozen], anchor[frozen]):
            raise ValueError("Raw frozen prefix changed")
        if result[frozen].max() >= result[active].min():
            raise ValueError("Frozen prefix crossed active rows")
        return result

    source_replay = reconstruct(.16)
    source_rank_mismatch = int(np.count_nonzero(ranks(source_replay) != ranks(source)))
    if source_rank_mismatch:
        raise ValueError(f"Independent source coefficient .16 replay differs: {source_rank_mismatch}")
    reference = {"source_coefficient": .16, "source_ranking_and_ties_mismatch_rows": source_rank_mismatch,
                 "frozen_threshold": .105, "frozen_rows": int(frozen.sum()), "active_rows": int(active.sum()),
                 "clip_quantile_active": .985, "clip_cap": cap,
                 "frozen_raw_values_preserved_before_export": True,
                 "source_frozen_rank_mismatch_rows": int(np.count_nonzero(ranks(source)[frozen] != ranks(anchor)[frozen]))}
    return reconstruct, frozen, source, anchor, reference


def audit_final():
    if not CANDIDATES:
        raise ValueError("Round 10 final candidate specifications have not been frozen")
    for relative, digest in INPUTS.items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Pinned input changed: {relative}")
    recipe = read_json(FINAL / "recipe.json")
    if recipe.get("new_public_score") is not None or recipe.get("new_cv_score") is not None:
        raise ValueError("New Public/CV scores must be unknown")
    if recipe.get("new_model_training", False) or recipe.get("automatic_submission_performed", False):
        raise ValueError("Incorrect new training or automatic submission claim")
    for relative, digest in recipe.get("code_sha256", {}).items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Builder or helper code changed: {relative}")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    ids = sample.id.to_numpy()
    if len(ids) != 299984 or not sample.id.is_unique or sample.columns.tolist() != ["id", "is_fraud"]:
        raise ValueError("Official sample schema or rows differ")
    reconstruct, frozen, source, anchor, reference = independent_formula(ids)
    records = {Path(entry["validation"]["csv"]).stem: entry for entry in recipe["candidates"]}
    if set(records) != set(CANDIDATES):
        raise ValueError("Recipe candidate list differs from the two fixed specifications")
    prefix_order = ids[np.lexsort((ids, anchor))[:int(frozen.sum())]]
    prefix_hash = hashlib.sha256(np.ascontiguousarray(prefix_order, dtype="<i8").tobytes()).hexdigest()
    if recipe["frozen_prefix"]["prefix_order_ids_sorted_score_then_id_int64le_sha256"] != prefix_hash:
        raise ValueError("Recipe frozen-prefix ID fingerprint differs")
    summaries = {}
    for stem, coefficient in CANDIDATES.items():
        record = records[stem]
        if record["coefficient"] != coefficient or record["new_public_score"] is not None or record["new_cv_score"] is not None:
            raise ValueError(f"Candidate parameter or score claim differs: {stem}")
        expected = reconstruct(coefficient)
        path = FINAL / (stem + ".csv")
        pred = prediction(path, ids)
        mismatch = int(np.count_nonzero(ranks(pred) != ranks(expected)))
        frozen_mismatch = int(np.count_nonzero(ranks(pred)[frozen] != ranks(anchor)[frozen]))
        if mismatch or frozen_mismatch or pred[frozen].max() >= pred[~frozen].min():
            raise ValueError(f"Candidate formula or frozen prefix differs: {stem}")
        if not np.array_equal(ids[np.lexsort((ids, pred))[:int(frozen.sum())]], prefix_order):
            raise ValueError(f"Candidate frozen-prefix ID order differs: {stem}")
        content = path.read_bytes()
        content.decode("ascii")
        if content.count(b"\r\n") != len(ids) + 1 or content.count(b"\n") != len(ids) + 1:
            raise ValueError(f"CSV serialized line count differs: {stem}")
        validation = read_json(path.with_suffix(".validation.json"))
        if sha(path) != validation["csv_sha256"] or len(content) != validation["csv_bytes"]:
            raise ValueError(f"CSV fingerprint differs: {stem}")
        sidecar = path.with_suffix(".sha256")
        if sidecar.read_text().split() != [sha(path), path.name]:
            raise ValueError(f"CSV checksum sidecar differs: {stem}")
        archive_path = path.with_suffix(".zip")
        if sha(archive_path) != validation["zip_sha256"]:
            raise ValueError(f"ZIP fingerprint differs: {stem}")
        with zipfile.ZipFile(archive_path) as archive:
            if archive.testzip() is not None or archive.namelist() != [path.name, sidecar.name]:
                raise ValueError(f"ZIP CRC or filenames differ: {stem}")
            if archive.read(path.name) != content or archive.read(sidecar.name) != sidecar.read_bytes():
                raise ValueError(f"ZIP decompressed bytes differ: {stem}")
        delta = ranks(pred) - ranks(source)
        summaries[stem] = {"coefficient": coefficient, "rows": len(ids),
            "csv_bytes": len(content), "csv_sha256": sha(path),
            "zip_bytes": archive_path.stat().st_size, "zip_sha256": sha(archive_path),
            "formula_complete_rank_and_tie_mismatch_rows": mismatch,
            "frozen_prefix_rank_mismatch_rows": frozen_mismatch,
            "frozen_prefix_ordered_ids_sha256": prefix_hash,
            "mean_absolute_rank_displacement_vs_public_source": float(np.abs(delta).mean()),
            "geometric_displacement_is_not_a_score_forecast": True,
            "new_public_score": None, "new_cv_score": None}
    audit = {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "independent_rank_implementation": "pandas.Series.rank; builder uses scipy.stats.rankdata",
        "formula_reference": reference, "candidates": summaries,
        "csv_rows_ids_finite_bounds_ascii_crlf_verified": True,
        "zip_crc_decompressed_bytes_and_sha256_verified": True,
        "source_external_public_score": .95799,
        "source_score_is_not_new_candidate_measurement": True,
        "new_public_score": None, "new_cv_score": None,
        "train_labels_read": False, "automatic_submission_performed": False}
    return audit, summaries


def has_blob(obj):
    if isinstance(obj, dict):
        return "blob" in obj or any(has_blob(value) for value in obj.values())
    return isinstance(obj, list) and any(has_blob(value) for value in obj)


def package_files():
    names = list(DOCUMENTS)
    names.extend(relative for relative in INPUTS if not relative.startswith("data/"))
    for stem in CANDIDATES:
        names.extend("outputs/round10/final/" + stem + suffix for suffix in (".csv", ".zip", ".sha256", ".validation.json"))
    paths = [ROOT / name for name in names]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate whitelist file")
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or unsafe whitelist file: {path}")
        if path.suffix == ".json" and has_blob(read_json(path)):
            raise ValueError(f"Upstream source blob cannot be redistributed: {path}")
    return paths


def write_archive(path, files):
    manifest = {item.relative_to(ROOT).as_posix(): sha(item) for item in sorted(files)}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for item in sorted(files):
            archive.write(item, item.relative_to(ROOT).as_posix())
        archive.writestr("SHA256_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(manifest) | {"SHA256_MANIFEST.json"}:
            raise ValueError("Materials ZIP CRC or whitelist differs")
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Materials ZIP entry SHA differs: {name}")


def offline_rebuild(path, summaries):
    with tempfile.TemporaryDirectory(prefix="round10_package_rebuild_", dir="/tmp") as directory:
        checkout = Path(directory)
        with zipfile.ZipFile(path) as archive:
            if any(Path(name).is_absolute() or ".." in Path(name).parts for name in archive.namelist()):
                raise ValueError("Unsafe archive filename")
            archive.extractall(checkout)
        (checkout / "data").mkdir()
        (checkout / "data/sample_submission.csv").symlink_to(ROOT / "data/sample_submission.csv")
        if list(checkout.rglob("*.ipynb")) or list(checkout.rglob("*.extracted.py")):
            raise ValueError("Upstream source is unexpectedly present")
        process = subprocess.run([sys.executable, "scripts/build_round10.py"], cwd=checkout,
                                 capture_output=True, text=True, timeout=180)
        if process.returncode:
            raise RuntimeError("Offline rebuild failed:\n" + process.stdout[-2000:] + process.stderr[-4000:])
        reproduced = {}
        for stem in CANDIDATES:
            digest = sha(checkout / "outputs/round10/final" / (stem + ".csv"))
            if digest != summaries[stem]["csv_sha256"]:
                raise ValueError(f"Offline rebuilt CSV bytes differ: {stem}")
            reproduced[stem + ".csv"] = digest
        return {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "actual_zip_extracted_and_rebuilt": True, "exit_code": 0,
            "command": "python scripts/build_round10.py",
            "official_data_supplied_by_symlink": ["data/sample_submission.csv"],
            "exact_reproduced_csv_sha256": reproduced,
            "upstream_source_models_or_large_prediction_banks_present": False,
            "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False,
            "final_archive_difference": "Only generated rebuild audit and its manifest entry are added. Code and numerical inputs are identical."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit, summaries = audit_final()
    if args.check:
        print(json.dumps(audit, indent=2, allow_nan=False))
        return
    (ROUND / "independent_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    files = package_files()
    pending = TARGET.with_suffix(".pending.zip")
    write_archive(pending, files)
    rebuilt = offline_rebuild(pending, summaries)
    rebuild_path = ROUND / "package_rebuild_validation.json"
    rebuild_path.write_text(json.dumps(rebuilt, indent=2, allow_nan=False) + "\n")
    files.append(rebuild_path)
    write_archive(pending, files)
    pending.replace(TARGET)
    report = {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(TARGET), "bytes": TARGET.stat().st_size, "sha256": sha(TARGET),
        "files": len(files), "whitelist_only": True, "zip_crc_passed": True,
        "all_entry_sha256_verified": True, "offline_rebuild_exact": True,
        "raw_competition_data_models_large_bank_or_upstream_source_included": False,
        "third_party_numeric_predictions_included": True, "candidates": summaries,
        "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False}
    (ROUND / "package_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (ROUND / "fraud_round10_materials.sha256").write_text(f"{sha(TARGET)}  {TARGET.name}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
