"""Independent Round 11 calibrated inference, rank audit and offline package."""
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
from scipy.interpolate import interp1d
from scipy.special import logit

ROUND = ROOT / "outputs/round11"
FINAL = ROUND / "final"
TARGET = ROUND / "fraud_round11_materials.zip"
INPUTS = {
    "sample": ("data/sample_submission.csv", "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"),
    "anchor": ("outputs/round10/public_inputs/areebbb_v34/n32_exact.csv", "0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7"),
    "old94": ("outputs/round10/public_inputs/areebbb_v34/n30_lm20.csv", "a932bed25f58a7f39c769f57a922ee56e3bdee30d4bf190bae7528ea46492cbd"),
    "source_agreement": ("outputs/round11/public_inputs/areebbb_v34/n34_agree_middle.csv", "c3be293ccc7e6ba894c4be62b7b023978655d08b251e049b198a43d2428cc013"),
    "s032": ("outputs/round10/final/submission_round10_middle_s032.csv", "7e8dd5675c0e398bc7b4d1a05cd5626051b9e11dac6744493cb644be512fd985"),
    "s064": ("outputs/round10/final/submission_round10_middle_s064.csv", "47ea0c1ef6529ae392e9232d108617e13f6b29d8ebc6bc1326544cc18a572acf"),
    "w050": ("outputs/round8/final/submission_round8_rate_orth050.csv", "62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c"),
    "w100": ("outputs/round9/final/submission_round9_rate_w100.csv", "639531e0696e3b79e4a78ad71d7a0b6e4378a15dd7d04fc3841307de62f1c1f4"),
    "xgb_test": ("outputs/round11/public_inputs/cartoonistbeard_v9/preds.npy", "3d96b67c011f5c9fbc6a199c63d58a7c613e5f79235d236a4e63949abdeecfc5"),
    "lm_test": ("outputs/round11/calibration/lm_test_prob.npy", "7b4dea5ccb786f3f9aa82cf4ddc3238798e52c7f7f3d236ee860d35c39367155"),
    "models": ("outputs/round11/calibration/isotonic_models.json", "087aa4135d33e006a531b13db4ce716755f27940c31a2b89a26f42b888ca66c4"),
}
CANDIDATES = {"submission_round11_agreement035": "agreement035",
              "submission_round11_rate_residual050": "old_rate_step050"}
DOCUMENTS = [
    "README_ROUND11.md", "scripts/build_round11.py", "scripts/package_round11.py",
    "scripts/fit_round11_calibration.py", "src/fraud_public_v6.py",
    "src/fraud_calibration_v11.py",
    "outputs/round11/baseline_feedback.json", "outputs/round11/final/recipe.json",
    "outputs/round11/final/validation.json", "outputs/round11/independent_audit.json",
    "outputs/round11/calibration/calibration_audit.json",
    "outputs/round11/diagnostics/frozen_region_audit.json",
    "outputs/round11/diagnostics/fusion_geometry.json",
    "outputs/round11/references/research/round11_public_method_notes.json",
    "outputs/round11/references/research/agreement_reference_audit.json",
    "outputs/round11/references/research/monya_pack_audit.json",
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


def independent_calibration(model, xgb_test, lm_test):
    """Use SciPy interpolation; the builder uses NumPy interpolation."""
    if (model["format"] != "two_component_isotonic_thresholds_v1" or model["n_splits"] != 5
            or model["jitter"] != 1e-4 or len(model["folds"]) != 5):
        raise ValueError("Unexpected calibration model specification")
    if sorted(fold["fold"] for fold in model["folds"]) != list(range(5)):
        raise ValueError("Missing or duplicate calibration fold")
    inputs = {"xgb": np.asarray(xgb_test, dtype=np.float32),
              "lm34": np.asarray(lm_test, dtype=np.float64)}
    result = np.zeros(len(xgb_test), dtype=np.float64)
    for fold in model["folds"]:
        calibrated = {}
        for name, values in inputs.items():
            curve = fold["calibrators"][name]
            x, y = np.asarray(curve["x_thresholds"]), np.asarray(curve["y_thresholds"])
            if (x.ndim != 1 or y.shape != x.shape or len(x) < 2
                    or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or not np.all(np.diff(x) > 0) or not np.all(np.diff(y) >= 0)
                    or y.min() < 0 or y.max() > 1 or curve["out_of_bounds"] != "clip"):
                raise ValueError(f"Invalid isotonic thresholds: {name}")
            f = interp1d(x, y, kind="linear", assume_sorted=True, bounds_error=False,
                         fill_value=(y[0], y[-1]))
            # The original xgb input is float32. Preserve its float32 jitter
            # product before adding the float64 interpolation output.
            calibrated[name] = f(values) + model["jitter"] * values
        alpha = fold["selected_lm_weight"]
        if alpha not in [.35, .50, .65, .80]:
            raise ValueError("Unexpected selected component mixture")
        result += ((1 - alpha) * calibrated["xgb"] + alpha * calibrated["lm34"]) / 5
    if not np.isfinite(result).all():
        raise ValueError("Calibrated inference is nonfinite")
    return result


def independent_predictions(ids):
    pred = {key: prediction(ROOT / INPUTS[key][0], ids)
            for key in ("anchor", "old94", "source_agreement", "s032", "s064", "w050", "w100")}
    anchor = pred["anchor"]
    frozen, active = anchor <= .105, anchor > .105
    if frozen.sum() != 31498 or active.sum() != 268486:
        raise ValueError("Frozen or active row count differs")
    arank = u(anchor[active])
    alogit = logit(arank)
    gap = alogit - logit(u(pred["old94"][active]))
    cap = float(np.quantile(np.abs(gap), .985))
    clipped = np.maximum(-cap, np.minimum(cap, gap))
    middle = np.interp(anchor[active], [.105, .30, .78, .96, 1.], [0., .4, 1., .3, 0.])
    model = read_json(ROOT / INPUTS["models"][0])
    xgb = np.load(ROOT / INPUTS["xgb_test"][0], allow_pickle=False)
    lm = np.load(ROOT / INPUTS["lm_test"][0], allow_pickle=False)
    if xgb.dtype != np.float32 or lm.dtype != np.float64 or xgb.shape != (len(ids),) or lm.shape != (len(ids),):
        raise ValueError("Inference component array dtype/shape differs")
    for value in (xgb, lm):
        if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
            raise ValueError("Inference probability is invalid")
    meta = independent_calibration(model, xgb, lm)
    move = u(meta[active]) - arank
    agree = move * clipped < 0
    scale = float(np.quantile(np.abs(move), .70))
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Agreement confidence scale is invalid")
    confidence = np.minimum(np.abs(move) / scale, 1.) * agree

    def park_order(raw, base):
        result = base.copy()
        result[active] = (ranks(raw) - .5 + frozen.sum()) / len(ids)
        if not np.array_equal(result[frozen], base[frozen]) or result[frozen].max() >= result[active].min():
            raise ValueError("Frozen prefix changed before export")
        return result

    reference = park_order(alogit - (.16 + .19 * confidence) * middle * clipped, anchor)
    reference_mismatch = int(np.count_nonzero(ranks(reference) != ranks(pred["source_agreement"])))
    if reference_mismatch:
        raise ValueError(f"Independent source agreement .19 ordering differs: {reference_mismatch}")
    main = park_order(alogit - (.16 + .35 * confidence) * middle * clipped, anchor)
    base_l = logit(u(pred["s032"][active]))
    platform = logit(u(pred["s064"][active])) - base_l
    step = logit(u(pred["w100"][active])) - logit(u(pred["w050"][active]))
    step_cap = float(np.quantile(np.abs(step), .985))
    step_clip = np.maximum(-step_cap, np.minimum(step_cap, step))
    denominator = float(np.dot(platform, platform))
    if denominator <= 0:
        raise ValueError("Platform direction is degenerate")
    beta = float(np.dot(step_clip, platform) / denominator)
    residual = step_clip - beta * platform
    backup = park_order(base_l + .50 * residual, pred["s032"])
    checks = {"source_agreement019_complete_rank_mismatch_rows": reference_mismatch,
        "calibration_interpolation": "SciPy interp1d; independent from NumPy interp in inference recipe",
        "component_dtype_and_jitter_preserved": True,
        "frozen_rows": int(frozen.sum()), "active_rows": int(active.sum()),
        "agreement": {"clip_cap": cap, "confidence_scale": scale,
            "agreement_rows": int(agree.sum()), "nonzero_confidence_rows": int(np.count_nonzero(confidence)),
            "base_coefficient": .16, "source_extra_coefficient": .19, "new_extra_coefficient": .35},
        "old_rate": {"clip_cap": step_cap, "platform_projection_beta": beta,
            "raw_residual_dot_platform": float(residual @ platform), "weight": .50}}
    return {"agreement035": main, "old_rate_step050": backup}, frozen, anchor, pred["s032"], checks


def audit_final():
    if not CANDIDATES or "models" not in INPUTS or "lm_test" not in INPUTS:
        raise ValueError("Final Round 11 inference artifacts have not been pinned yet")
    for key, (relative, digest) in INPUTS.items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Pinned input changed: {key}")
    recipe = read_json(FINAL / "recipe.json")
    if recipe.get("new_public_score") is not None or recipe.get("new_cv_score") is not None:
        raise ValueError("New complete submission scores must remain unknown")
    if recipe.get("automatic_submission_performed", False):
        raise ValueError("Automatic submission claim is incorrect")
    if recipe["training_labels_read_during_build"] or recipe["new_base_model_training_performed"]:
        raise ValueError("Inference-only training provenance is incorrect")
    expected_inputs = {relative: digest for key, (relative, digest) in INPUTS.items() if key != "models"}
    if recipe["input_sha256"] != expected_inputs:
        raise ValueError("Recipe inference input whitelist differs")
    if recipe["calibration_model"]["sha256"] != INPUTS["models"][1]:
        raise ValueError("Recipe calibration model fingerprint differs")
    records = {entry["name"]: entry for entry in recipe["candidates"]}
    if set(records) != set(CANDIDATES):
        raise ValueError("Recipe final candidate list differs")
    for record in records.values():
        if record["new_public_score"] is not None or record["new_cv_score"] is not None:
            raise ValueError("Candidate score was asserted before measurement")
    for relative, digest in recipe.get("code_sha256", {}).items():
        if sha(ROOT / relative) != digest:
            raise ValueError(f"Pinned inference code changed: {relative}")
    sample = pd.read_csv(ROOT / INPUTS["sample"][0])
    ids = sample.id.to_numpy(dtype=np.int64)
    if len(ids) != 299984 or not sample.id.is_unique or sample.columns.tolist() != ["id", "is_fraud"]:
        raise ValueError("Official sample rows or schema differ")
    expected, frozen, anchor, base, checks = independent_predictions(ids)
    prefix = ids[np.lexsort((ids, anchor))[:int(frozen.sum())]]
    prefix_sha = hashlib.sha256(np.ascontiguousarray(prefix, dtype="<i8").tobytes()).hexdigest()
    summaries = {}
    for stem, direction in CANDIDATES.items():
        path = FINAL / (stem + ".csv")
        pred = prediction(path, ids)
        mismatch = int(np.count_nonzero(ranks(pred) != ranks(expected[direction])))
        frozen_mismatch = int(np.count_nonzero(ranks(pred)[frozen] != ranks(anchor)[frozen]))
        order = ids[np.lexsort((ids, pred))[:int(frozen.sum())]]
        if mismatch or frozen_mismatch or not np.array_equal(prefix, order) or pred[frozen].max() >= pred[~frozen].min():
            raise ValueError(f"Independent candidate formula or frozen-prefix order differs: {stem}")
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
                raise ValueError(f"ZIP CRC or file list differs: {stem}")
            if archive.read(path.name) != content or archive.read(sidecar.name) != sidecar.read_bytes():
                raise ValueError(f"ZIP decompressed bytes differ: {stem}")
        delta = ranks(pred) - ranks(base)
        summaries[stem] = {"direction": direction, "rows": len(ids),
            "csv_bytes": len(content), "csv_sha256": sha(path),
            "zip_bytes": archive_path.stat().st_size, "zip_sha256": sha(archive_path),
            "formula_complete_rank_and_tie_mismatch_rows": mismatch,
            "frozen_prefix_rank_mismatch_rows": frozen_mismatch,
            "frozen_prefix_ordered_ids_sha256": prefix_sha,
            "mean_absolute_rank_displacement_vs_scored_s032": float(np.abs(delta).mean()),
            "geometric_displacement_is_not_a_score_forecast": True,
            "new_public_score": None, "new_cv_score": None}
    audit = {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "independent_rank_implementation": "pandas.Series.rank; builder uses SciPy rankdata",
        "formula_reference": checks, "candidates": summaries,
        "csv_rows_ids_finite_bounds_ascii_crlf_verified": True,
        "zip_crc_decompressed_bytes_and_sha256_verified": True,
        "new_public_score": None, "new_cv_score": None,
        "train_labels_read_during_inference_audit": False,
        "automatic_submission_performed": False}
    return audit, summaries


def has_blob(obj):
    if isinstance(obj, dict):
        return "blob" in obj or any(has_blob(value) for value in obj.values())
    return isinstance(obj, list) and any(has_blob(value) for value in obj)


def package_files():
    names = list(DOCUMENTS)
    names.extend(relative for relative, _ in INPUTS.values() if not relative.startswith("data/"))
    for stem in CANDIDATES:
        names.extend("outputs/round11/final/" + stem + suffix for suffix in (".csv", ".zip", ".sha256", ".validation.json"))
    paths = [ROOT / name for name in names]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate whitelist path")
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or unsafe whitelist file: {path}")
        if path.suffix == ".json" and has_blob(read_json(path)):
            raise ValueError(f"Upstream source blob must not be redistributed: {path}")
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
                raise ValueError(f"Materials entry SHA differs: {name}")


def offline_rebuild(path, summaries):
    with tempfile.TemporaryDirectory(prefix="round11_package_rebuild_", dir="/tmp") as directory:
        checkout = Path(directory)
        with zipfile.ZipFile(path) as archive:
            if any(Path(name).is_absolute() or ".." in Path(name).parts for name in archive.namelist()):
                raise ValueError("Unsafe archive path")
            archive.extractall(checkout)
        (checkout / "data").mkdir()
        (checkout / "data/sample_submission.csv").symlink_to(ROOT / "data/sample_submission.csv")
        if list(checkout.rglob("*.ipynb")) or list(checkout.rglob("*.extracted.py")) or list(checkout.rglob("oof.npy")):
            raise ValueError("Upstream source or training bank is unexpectedly present")
        process = subprocess.run([sys.executable, "scripts/build_round11.py"], cwd=checkout,
                                 capture_output=True, text=True, timeout=180)
        if process.returncode:
            raise RuntimeError("Offline rebuild failed:\n" + process.stdout[-2000:] + process.stderr[-4000:])
        reproduced = {}
        for stem in CANDIDATES:
            digest = sha(checkout / "outputs/round11/final" / (stem + ".csv"))
            if digest != summaries[stem]["csv_sha256"]:
                raise ValueError(f"Offline rebuilt CSV bytes differ: {stem}")
            reproduced[stem + ".csv"] = digest
        return {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "actual_zip_extracted_and_rebuilt": True, "exit_code": 0,
            "command": "python scripts/build_round11.py",
            "official_data_supplied_by_symlink": ["data/sample_submission.csv"],
            "exact_reproduced_csv_sha256": reproduced,
            "upstream_source_train_data_or_oof_bank_present": False,
            "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False,
            "final_archive_difference": "Only the generated rebuild audit, README verification tense and their manifest entries are updated. Code and numerical inputs are identical."}


def finalize_readme():
    path = ROOT / "README_ROUND11.md"
    content = path.read_text()
    old = "独立审核将用另一套排名及校准插值实现复现来源 `0.19` 参照和两份新公式，并检查冻结前缀、完整排序、CSV 行数、ID、空值、SHA、ZIP CRC 与解压字节。正式材料包需实际解压到临时目录，仅补入官方样例并重建，得到相同 CSV 字节 SHA。"
    new = "独立审核已用另一套排名及校准插值实现核对来源 `0.19` 参照和两份新公式，完整排序差异均为零；冻结前缀、CSV 行数、ID、空值、SHA、ZIP CRC 与解压字节检查均已通过。材料包已实际解压到临时目录，仅补入官方样例并完成重建，两份 CSV 字节 SHA 均完全一致。"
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
        "raw_competition_data_large_oof_bank_or_upstream_source_included": False,
        "third_party_numeric_predictions_and_local_calibrator_included": True,
        "candidates": summaries, "new_public_score": None, "new_cv_score": None,
        "automatic_submission_performed": False}
    (ROUND / "package_validation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (ROUND / "fraud_round11_materials.sha256").write_text(f"{sha(TARGET)}  {TARGET.name}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
