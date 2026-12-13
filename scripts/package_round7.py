"""Audit and package the two fixed Round 7 candidates; never submit anything."""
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

ROUND = ROOT / "outputs/round7"
FINAL = ROUND / "final"
TARGET = ROUND / "fraud_round7_materials.zip"
INPUT_HASHES = {
    "outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission.csv": "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a",
    "outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission_step_ac.csv": "f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484",
    "outputs/round6/final/submission_round6.csv": "65fe5db529749db97937fe1dafb798f23d4e8b75b506f403553b437811fbaae3",
    "outputs/round7/public_inputs/mzishran_v13/submission.csv": "d62a32f5c673a90201529dcec6f61964fde4e6d060189f1cea2da1bbabc99221",
    "data/test.csv": "10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0",
    "data/sample_submission.csv": "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa",
}
SPECS = (("A", 1.65, "submission_round7_a165"), ("B", 2.05, "submission_round7_b205"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def ranks(values):
    """Use pandas' ranking implementation independently of builder's scipy."""
    return pd.Series(values).rank(method="average").to_numpy()


def read_prediction(path, ids):
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.columns.tolist() != ["id", "is_fraud"]:
        raise ValueError(f"Wrong prediction columns: {path}")
    if len(frame) != 299984 or not frame.id.is_unique or not np.array_equal(frame.id, ids):
        raise ValueError(f"Wrong prediction rows/IDs/order: {path}")
    values = frame.is_fraud.to_numpy()
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f"Invalid prediction values: {path}")
    return values


def audit_final():
    recipe = load(FINAL / "recipe.json")
    if recipe["new_public_score"] is not None or recipe["new_cv_score"] is not None:
        raise ValueError("Candidate scores must remain unknown in this package snapshot")
    if recipe["automatic_submission_performed"] or recipe["new_model_training"]:
        raise ValueError("Unexpected training/submission claim")
    if recipe["baseline_user_report"]["public_score"] != .95758:
        raise ValueError("Unexpected measured baseline score")
    for relative, digest in INPUT_HASHES.items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Pinned input changed: {relative}")
    for relative, digest in recipe["code_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Builder implementation changed: {relative}")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    ids = sample.id.to_numpy()
    if len(ids) != 299984 or not np.array_equal(ids, test.id):
        raise ValueError("Official sample/test IDs differ")
    ag, ac, baseline, reference = [read_prediction(ROOT / name, ids) for name in list(INPUT_HASHES)[:4]]
    # Explicit, independently written zone expressions; do not call ZONES.base.
    clear = (test[["cvv_retry_count", "prior_disputes", "is_new_merchant",
                   "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
                   "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]] == 0).all(axis=1)
    risk, velocity = test.merchant_risk_score, test.velocity_score
    zones = ((risk < 13.1) | ((velocity <= 4.1) & (risk <= 20))
             | (clear & (velocity <= 4.1) & (risk <= 33.8))
             | (clear & (velocity <= 6) & (risk <= 25))).to_numpy()
    if int(zones.sum()) != 16730:
        raise ValueError("Independent zone expression differs")
    left, right = [logit((ranks(values) - .5) / len(ids)) for values in (ag, ac)]
    gap = left - right
    cap = float(np.quantile(np.abs(gap[~zones]), .99))
    if cap != recipe["clip_cap"]:
        raise ValueError("Independent clipping cap differs")

    def expected_ranks(alpha):
        raw = left + alpha * np.maximum(-cap, np.minimum(gap, cap))
        inner = (ranks(raw) - .5) / len(ids)
        inner[zones] -= 2
        return ranks(inner)

    comparisons = {}
    for name, alpha, observed in (("round6", 1.28, baseline), ("mzishran_v13", 1.35, reference)):
        mismatch = int(np.count_nonzero(expected_ranks(alpha) != ranks(observed)))
        if mismatch:
            raise ValueError(f"Independent published reference mismatch: {name}")
        comparisons[name] = {"alpha": alpha, "rank_mismatch_rows": mismatch}
    baseline_ranks = ranks(baseline)
    summaries = {}
    records = {entry["name"]: entry for entry in recipe["candidates"]}
    for key, alpha, stem in SPECS:
        record = records[key]
        if record["alpha"] != alpha or record["new_public_score"] is not None or record["new_cv_score"] is not None:
            raise ValueError(f"Incorrect candidate identity/score claim: {key}")
        path = FINAL / (stem + ".csv")
        prediction = read_prediction(path, ids)
        observed_ranks = ranks(prediction)
        mismatch = int(np.count_nonzero(observed_ranks != expected_ranks(alpha)))
        if mismatch or not prediction[zones].max() < prediction[~zones].min():
            raise ValueError(f"Independent candidate ranking/zone mismatch: {key}")
        content, validation = path.read_bytes(), record["validation"]
        content.decode("ascii")
        if content.count(b"\r\n") != len(ids) + 1 or content.count(b"\n") != len(ids) + 1:
            raise ValueError(f"Wrong serialized CSV line count: {key}")
        if sha(path) != validation["csv_sha256"] or len(content) != validation["csv_bytes"]:
            raise ValueError(f"CSV fingerprint differs: {key}")
        sidecar = path.with_suffix(".sha256")
        if sidecar.read_text().split() != [sha(path), path.name]:
            raise ValueError(f"CSV checksum sidecar differs: {key}")
        archive_path = path.with_suffix(".zip")
        if sha(archive_path) != validation["zip_sha256"]:
            raise ValueError(f"ZIP fingerprint differs: {key}")
        with zipfile.ZipFile(archive_path) as archive:
            if archive.testzip() is not None or archive.namelist() != [path.name, sidecar.name]:
                raise ValueError(f"ZIP CRC or file list differs: {key}")
            if archive.read(path.name) != content or archive.read(sidecar.name) != sidecar.read_bytes():
                raise ValueError(f"ZIP decompressed bytes differ: {key}")
        change = observed_ranks - baseline_ranks
        statistics = {"rows": int(np.count_nonzero(change)),
                      "mean_absolute_places": float(np.mean(np.abs(change))),
                      "p99_absolute_places": float(np.quantile(np.abs(change), .99)),
                      "max_absolute_places": float(np.max(np.abs(change))),
                      "spearman": float(np.corrcoef(observed_ranks, baseline_ranks)[0, 1])}
        if statistics != record["rank_changes_vs_baseline"]:
            raise ValueError(f"Rank change statistics differ: {key}")
        summaries[key] = {"alpha": alpha, "rows": len(ids), "csv_sha256": sha(path),
                          "zip_bytes": archive_path.stat().st_size, "formula_rank_mismatch_rows": mismatch,
                          "rank_changes_vs_baseline": statistics, "new_public_score": None, "new_cv_score": None}
    audit = {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
             "independent_rank_implementation": "pandas.Series.rank versus scipy.stats.rankdata in builder",
             "independent_explicit_zone_mask": True, "zone_rows": int(zones.sum()), "cap": cap,
             "reference_checks": comparisons, "candidates": summaries,
             "csv_rows_ids_finite_bounds_ascii_crlf_verified": True,
             "zip_crc_decompressed_bytes_and_sha256_verified": True,
             "baseline_user_report": recipe["baseline_user_report"],
             "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False}
    return audit, summaries


def has_blob(obj):
    if isinstance(obj, dict):
        return "blob" in obj or any(has_blob(value) for value in obj.values())
    return isinstance(obj, list) and any(has_blob(value) for value in obj)


def package_files():
    relative = [
        "README_ROUND7.md", "scripts/build_round7_continuations.py", "scripts/prepare_round7.py",
        "scripts/package_round7.py", "src/fraud_public_v6.py", "src/fraud_rank_v6.py",
        "outputs/round6/rank_experiments/kabartay_LICENSE", "outputs/round7/baseline_feedback.json",
        "outputs/round7/final/recipe.json", "outputs/round7/independent_audit.json",
        "outputs/round7/references/research/round7_public_method_notes.json",
        "outputs/round7/references/research/source_formula_audit.json",
        "outputs/round7/references/research/download_manifest.json",
        "outputs/round7/diagnostics/public_seed_audit.json",
        "outputs/round7/diagnostics/audit_public_seeds.py",
    ]
    relative.extend(name for name in INPUT_HASHES if not name.startswith("data/"))
    for _, _, stem in SPECS:
        relative.extend("outputs/round7/final/" + stem + suffix
                        for suffix in (".csv", ".zip", ".sha256", ".validation.json"))
    paths = [ROOT / name for name in relative]
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing/unsafe whitelist file: {path}")
        if path.suffix == ".json" and has_blob(load(path)):
            raise ValueError(f"Upstream source RPC blob must not be distributed: {path}")
    return paths


def write_archive(path, files):
    manifest = {item.relative_to(ROOT).as_posix(): sha(item) for item in sorted(files)}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for item in sorted(files):
            archive.write(item, item.relative_to(ROOT).as_posix())
        archive.writestr("SHA256_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(manifest) | {"SHA256_MANIFEST.json"}:
            raise ValueError("Materials ZIP CRC or whitelist failed")
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Materials entry fingerprint differs: {name}")


def offline_rebuild(path, summaries):
    with tempfile.TemporaryDirectory(prefix="round7_package_rebuild_", dir="/tmp") as directory:
        checkout = Path(directory)
        with zipfile.ZipFile(path) as archive:
            for name in archive.namelist():
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("Unsafe archive path")
            archive.extractall(checkout)
        data = checkout / "data"
        data.mkdir()
        for name in ("test.csv", "sample_submission.csv"):
            (data / name).symlink_to(ROOT / "data" / name)
        if list(checkout.rglob("*.ipynb")) or list(checkout.rglob("*.extracted.py")):
            raise ValueError("Upstream source unexpectedly present")
        process = subprocess.run([sys.executable, "scripts/build_round7_continuations.py"],
                                 cwd=checkout, capture_output=True, text=True, timeout=180)
        if process.returncode:
            raise RuntimeError("Offline rebuild failed:\n" + process.stdout[-2000:] + process.stderr[-4000:])
        reproduced = {}
        for key, _, stem in SPECS:
            digest = sha(checkout / "outputs/round7/final" / (stem + ".csv"))
            if digest != summaries[key]["csv_sha256"]:
                raise ValueError(f"Offline CSV fingerprint differs: {key}")
            reproduced[stem + ".csv"] = digest
        return {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "actual_zip_extracted_and_rebuilt": True, "exit_code": 0,
                "command": "python scripts/build_round7_continuations.py",
                "official_data_supplied_by_symlink": ["data/test.csv", "data/sample_submission.csv"],
                "exact_reproduced_csv_sha256": reproduced,
                "upstream_source_models_or_large_prediction_banks_present": False,
                "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False,
                "final_archive_difference": "Only this generated audit and its SHA manifest entry are added after rebuild; all executable code and numerical inputs are unchanged."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Audit final files without creating a package")
    args = parser.parse_args()
    audit, summaries = audit_final()
    if args.check:
        print(json.dumps(audit, indent=2))
        return
    audit_path = ROUND / "independent_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    files = package_files()
    pending = TARGET.with_suffix(".pending.zip")
    write_archive(pending, files)
    rebuilt = offline_rebuild(pending, summaries)
    rebuilt_path = ROUND / "package_rebuild_validation.json"
    rebuilt_path.write_text(json.dumps(rebuilt, indent=2, allow_nan=False) + "\n")
    files.append(rebuilt_path)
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
    (ROUND / "fraud_round7_materials.sha256").write_text(f"{sha(TARGET)}  {TARGET.name}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
