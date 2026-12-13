"""Independently replay measured .50/1.00 residuals, then verify and package 1.50/2.00."""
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

ROUND = ROOT / "outputs/round13"
FINAL = ROUND / "final"
TARGET = ROUND / "fraud_round13_materials.zip"
INPUTS = {
    "sample": ("data/sample_submission.csv", "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"),
    "anchor": ("outputs/round10/public_inputs/areebbb_v34/n32_exact.csv", "0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7"),
    "s032": ("outputs/round10/final/submission_round10_middle_s032.csv", "7e8dd5675c0e398bc7b4d1a05cd5626051b9e11dac6744493cb644be512fd985"),
    "s064": ("outputs/round10/final/submission_round10_middle_s064.csv", "47ea0c1ef6529ae392e9232d108617e13f6b29d8ebc6bc1326544cc18a572acf"),
    "rate050": ("outputs/round8/final/submission_round8_rate_orth050.csv", "62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c"),
    "rate100": ("outputs/round9/final/submission_round9_rate_w100.csv", "639531e0696e3b79e4a78ad71d7a0b6e4378a15dd7d04fc3841307de62f1c1f4"),
    "measured050": ("outputs/round11/final/submission_round11_rate_residual050.csv", "0f06883261f237100e7c68adbd0c1f7728de846af38693c28f0b204a99e5961a"),
    "measured100": ("outputs/round12/final/submission_round12_rate_residual100.csv", "61d5775d4738052b28d108189b4a2cf976f1ae92f19578c6486a7714a7d5e289"),
}
CANDIDATES = {"submission_round13_rate_residual150": 1.50,
              "submission_round13_rate_residual200": 2.00}
DOCUMENTS = [
    "README_ROUND13.md", "scripts/build_round13.py", "scripts/package_round13.py",
    "src/fraud_public_v6.py", "outputs/round13/baseline_feedback.json",
    "outputs/round13/final/recipe.json", "outputs/round13/final/validation.json",
    "outputs/round13/independent_audit.json",
    "outputs/round13/references/leaderboard_snapshot.json",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def ranks(values):
    return pd.Series(values).rank(method="average").to_numpy()


def u(values):
    return (ranks(values) - .5) / len(values)


def prediction(path, ids):
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.columns.tolist() != ["id", "is_fraud"]:
        raise ValueError(f"Prediction columns differ: {path}")
    if len(frame) != 299984 or not frame.id.is_unique or not np.array_equal(frame.id.to_numpy(), ids):
        raise ValueError(f"Prediction row IDs or order differ: {path}")
    values = frame.is_fraud.to_numpy(np.float64)
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f"Prediction null, finite or range error: {path}")
    return values


def serialize_expected(ids, scores):
    """Independent Python formatting, without using the export helper."""
    encoded = ranks(scores) / (len(ids) + 1)
    rows = (f"{int(identifier)},{value:.15f}\r\n" for identifier, value in zip(ids, encoded))
    return ("id,is_fraud\r\n" + "".join(rows)).encode("ascii")


def independent_predictions(ids):
    pred = {key: prediction(ROOT / relative, ids) for key, (relative, _) in INPUTS.items() if key != "sample"}
    anchor, base = pred["anchor"], pred["s032"]
    frozen = anchor <= .105
    active = ~frozen
    if int(frozen.sum()) != 31498 or int(active.sum()) != 268486:
        raise ValueError("Frozen or active row count differs")
    base_l = logit(u(base[active]))
    plateau = logit(u(pred["s064"][active])) - base_l
    old_step = logit(u(pred["rate100"][active])) - logit(u(pred["rate050"][active]))
    cap = float(np.quantile(np.abs(old_step), .985))
    clipped = np.maximum(-cap, np.minimum(cap, old_step))
    denominator = float(np.dot(plateau, plateau))
    if denominator <= 0:
        raise ValueError("Measured platform direction is degenerate")
    beta = float(np.dot(clipped, plateau) / denominator)
    residual = clipped - beta * plateau

    def reconstruct(weight):
        values = base.copy()
        values[active] = (ranks(base_l + weight * residual) - .5 + frozen.sum()) / len(ids)
        if not np.array_equal(values[frozen], base[frozen]) or values[frozen].max() >= values[active].min():
            raise ValueError("Frozen raw prefix changed")
        return values

    replay = reconstruct(.50)
    mismatch = int(np.count_nonzero(ranks(replay) != ranks(pred["measured050"])))
    replay_bytes = serialize_expected(ids, replay)
    replay_digest = hashlib.sha256(replay_bytes).hexdigest()
    if mismatch or replay_digest != INPUTS["measured050"][1] or replay_bytes != (ROOT / INPUTS["measured050"][0]).read_bytes():
        raise ValueError("Measured .50 independent ranking or exact CSV byte replay differs")
    replay100 = reconstruct(1.)
    mismatch100 = int(np.count_nonzero(ranks(replay100) != ranks(pred["measured100"])))
    replay100_bytes = serialize_expected(ids, replay100)
    replay100_digest = hashlib.sha256(replay100_bytes).hexdigest()
    if (mismatch100 or replay100_digest != INPUTS["measured100"][1]
            or replay100_bytes != (ROOT / INPUTS["measured100"][0]).read_bytes()):
        raise ValueError("Measured 1.00 independent ranking or exact CSV byte replay differs")
    checks = {"measured050_complete_rank_and_tie_mismatch_rows": mismatch,
        "measured050_exact_csv_bytes_reproduced": True, "measured050_csv_sha256": replay_digest,
        "measured100_complete_rank_and_tie_mismatch_rows": mismatch100,
        "measured100_exact_csv_bytes_reproduced": True, "measured100_csv_sha256": replay100_digest,
        "frozen_rows": int(frozen.sum()), "active_rows": int(active.sum()),
        "residual_clip_quantile": .985, "residual_clip_cap": cap,
        "platform_projection_beta": beta, "raw_residual_dot_platform": float(residual @ plateau),
        "base": "Measured s032 .95799", "measured050_public_score": .95801,
        "measured100_public_score": .95803, "measured075_public_score": .95802,
        "new_weights": [1.50, 2.00], "frozen_raw_values_preserved_before_export": True}
    return {stem: reconstruct(weight) for stem, weight in CANDIDATES.items()}, frozen, anchor, pred["measured100"], checks


def audit_final():
    for key, (relative, digest) in INPUTS.items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Pinned numerical input changed: {key}")
    recipe = read_json(FINAL / "recipe.json")
    if recipe.get("new_public_score") is not None or recipe.get("new_cv_score") is not None:
        raise ValueError("New candidate scores must remain unknown")
    if recipe.get("automatic_submission_performed", False):
        raise ValueError("Automatic submission claim is incorrect")
    if recipe["training_labels_read_during_build"] or recipe["new_base_model_training_performed"]:
        raise ValueError("Inference-only provenance is incorrect")
    feedback = read_json(ROUND / "baseline_feedback.json")
    if (feedback["round12_rate_residual100"]["public_score"] != .95803
            or feedback["round12_rate_residual075"]["public_score"] != .95802
            or feedback["round12_rate_residual100"]["rank_at_report"] is not None
            or feedback["round11_agreement035"]["public_score"] != .95799):
        raise ValueError("Latest measured feedback differs")
    snapshot = ROOT / "outputs/round13/references/leaderboard_snapshot.json"
    if sha(snapshot) != "3d0fee7199aa5669f2c9fdb9fc806727d02bf46406ee53d8b319b3039af37423":
        raise ValueError("Pinned leaderboard snapshot changed")
    records = {entry["name"]: entry for entry in recipe["candidates"]}
    if set(records) != set(CANDIDATES):
        raise ValueError("Recipe candidate list differs")
    for stem, weight in CANDIDATES.items():
        record = records[stem]
        if record["weight"] != weight or record["new_public_score"] is not None or record["new_cv_score"] is not None:
            raise ValueError(f"Candidate weight or measurement claim differs: {stem}")
    expected_inputs = {relative: digest for relative, digest in INPUTS.values()}
    if recipe["input_sha256"] != expected_inputs:
        raise ValueError("Recipe numerical input whitelist differs")
    for relative, digest in recipe["code_sha256"].items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Pinned inference code changed: {relative}")
    sample = pd.read_csv(ROOT / INPUTS["sample"][0])
    ids = sample.id.to_numpy(dtype=np.int64)
    if len(ids) != 299984 or not sample.id.is_unique or sample.columns.tolist() != ["id", "is_fraud"]:
        raise ValueError("Official sample rows or schema differ")
    expected, frozen, anchor, baseline, checks = independent_predictions(ids)
    if (recipe["measured050_replay"]["complete_rank_mismatch_rows"] != 0
            or not recipe["measured050_replay"]["csv_bytes_exact"]
            or recipe["measured050_replay"]["csv_bytes_sha256"] != INPUTS["measured050"][1]):
        raise ValueError("Measured reference recipe claim differs")
    if (recipe["measured100_replay"]["complete_rank_mismatch_rows"] != 0
            or not recipe["measured100_replay"]["csv_bytes_exact"]
            or recipe["measured100_replay"]["csv_bytes_sha256"] != INPUTS["measured100"][1]):
        raise ValueError("Measured 1.00 reference recipe claim differs")
    if (not np.isclose(recipe["parameters"]["cap"], checks["residual_clip_cap"], rtol=0, atol=1e-14)
            or not np.isclose(recipe["parameters"]["projection_beta"], checks["platform_projection_beta"], rtol=0, atol=1e-12)):
        raise ValueError("Recipe residual parameters differ from independent reconstruction")
    prefix = ids[np.lexsort((ids, anchor))[:int(frozen.sum())]]
    prefix_digest = hashlib.sha256(np.ascontiguousarray(prefix, dtype="<i8").tobytes()).hexdigest()
    summaries = {}
    for stem, weight in CANDIDATES.items():
        path = FINAL / (stem + ".csv")
        pred = prediction(path, ids)
        mismatch = int(np.count_nonzero(ranks(pred) != ranks(expected[stem])))
        frozen_mismatch = int(np.count_nonzero(ranks(pred)[frozen] != ranks(anchor)[frozen]))
        ordered = ids[np.lexsort((ids, pred))[:int(frozen.sum())]]
        if mismatch or frozen_mismatch or not np.array_equal(prefix, ordered) or pred[frozen].max() >= pred[~frozen].min():
            raise ValueError(f"Independent formula or frozen-prefix order differs: {stem}")
        content = path.read_bytes()
        content.decode("ascii")
        if content != serialize_expected(ids, expected[stem]):
            raise ValueError(f"Independent expected CSV bytes differ: {stem}")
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
        delta = ranks(pred) - ranks(baseline)
        summaries[stem] = {"weight": weight, "rows": len(ids), "csv_bytes": len(content),
            "csv_sha256": sha(path), "zip_bytes": archive_path.stat().st_size,
            "zip_sha256": sha(archive_path), "formula_complete_rank_and_tie_mismatch_rows": mismatch,
            "independent_expected_csv_bytes_exact": True,
            "frozen_prefix_rank_mismatch_rows": frozen_mismatch,
            "frozen_prefix_ordered_ids_sha256": prefix_digest,
            "mean_absolute_rank_displacement_vs_measured100": float(np.abs(delta).mean()),
            "geometric_displacement_is_not_a_score_forecast": True,
            "new_public_score": None, "new_cv_score": None}
    audit = {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "independent_rank_implementation": "pandas.Series.rank; builder uses SciPy rankdata",
        "independent_csv_implementation": "Python formatting; builder uses pandas to_csv",
        "formula_reference": checks, "candidates": summaries,
        "csv_rows_ids_finite_bounds_ascii_crlf_verified": True,
        "zip_crc_decompressed_bytes_and_sha256_verified": True,
        "new_public_score": None, "new_cv_score": None,
        "train_labels_read": False, "automatic_submission_performed": False}
    return audit, summaries


def has_blob(obj):
    if isinstance(obj, dict):
        return "blob" in obj or any(has_blob(value) for value in obj.values())
    return isinstance(obj, list) and any(has_blob(value) for value in obj)


def package_files():
    names = list(DOCUMENTS)
    names.extend(relative for relative, _ in INPUTS.values() if not relative.startswith("data/"))
    for stem in CANDIDATES:
        names.extend("outputs/round13/final/" + stem + suffix for suffix in (".csv", ".zip", ".sha256", ".validation.json"))
    paths = [ROOT / name for name in names]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate whitelist path")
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
    with tempfile.TemporaryDirectory(prefix="round13_package_rebuild_", dir="/tmp") as directory:
        checkout = Path(directory)
        with zipfile.ZipFile(path) as archive:
            if any(Path(name).is_absolute() or ".." in Path(name).parts for name in archive.namelist()):
                raise ValueError("Unsafe archive filename")
            archive.extractall(checkout)
        (checkout / "data").mkdir()
        (checkout / "data/sample_submission.csv").symlink_to(ROOT / "data/sample_submission.csv")
        if list(checkout.rglob("*.ipynb")) or list(checkout.rglob("*.extracted.py")) or list(checkout.rglob("*.npz")) or list(checkout.rglob("*.npy")):
            raise ValueError("Unexpected model, training bank or upstream source in material package")
        process = subprocess.run([sys.executable, "scripts/build_round13.py"], cwd=checkout,
                                 capture_output=True, text=True, timeout=180)
        if process.returncode:
            raise RuntimeError("Offline rebuild failed:\n" + process.stdout[-2000:] + process.stderr[-4000:])
        reproduced = {}
        for stem in CANDIDATES:
            digest = sha(checkout / "outputs/round13/final" / (stem + ".csv"))
            if digest != summaries[stem]["csv_sha256"]:
                raise ValueError(f"Offline rebuilt CSV bytes differ: {stem}")
            reproduced[stem + ".csv"] = digest
        return {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "actual_zip_extracted_and_rebuilt": True, "exit_code": 0,
            "command": "python scripts/build_round13.py",
            "official_data_supplied_by_symlink": ["data/sample_submission.csv"],
            "exact_reproduced_csv_sha256": reproduced,
            "upstream_source_train_data_oof_banks_or_models_present": False,
            "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False,
            "final_archive_difference": "Only the rebuild audit, README verification tense and their manifest entries are updated; code and numerical inputs are identical."}


def finalize_readme():
    path = ROOT / "README_ROUND13.md"
    content = path.read_text()
    old = "正式材料包需实际解压到临时目录，仅补入官方样例并重建，两份 CSV 的字节 SHA 必须与交付文件一致。"
    new = "材料包已实际解压到临时目录，仅补入官方样例并完成重建，两份 CSV 的字节 SHA 与交付文件完全一致。"
    if old in content:
        path.write_text(content.replace(old, new))
    elif new not in content:
        raise ValueError("README validation paragraph unexpectedly changed")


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
    finalize_readme()
    rebuild_path = ROUND / "package_rebuild_validation.json"
    rebuild_path.write_text(json.dumps(rebuilt, indent=2, allow_nan=False) + "\n")
    files.append(rebuild_path)
    write_archive(pending, files)
    pending.replace(TARGET)
    report = {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(TARGET), "bytes": TARGET.stat().st_size, "sha256": sha(TARGET),
        "files": len(files), "whitelist_only": True, "zip_crc_passed": True,
        "all_entry_sha256_verified": True, "offline_rebuild_exact": True,
        "raw_competition_data_oof_banks_models_or_upstream_source_included": False,
        "seven_numerical_input_csvs_included": True, "candidates": summaries,
        "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False}
    (ROUND / "package_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (ROUND / "fraud_round13_materials.sha256").write_text(f"{sha(TARGET)}  {TARGET.name}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
