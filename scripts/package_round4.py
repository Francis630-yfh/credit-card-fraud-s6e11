"""Validate and package round-four measurements, source and reference artifacts.

Raw competition feature tables and saved model weights are never distributed.
The archive includes the old reference's original fold predictions and recipe,
so its reported OOF and submission can be reconstructed without model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round4"
SECTIONS = ("一、实验目的", "二、实验原理", "三、实验内容", "四、实验步骤",
            "五、实验结果", "六、实验分析", "七、个人心得")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_path(value, default):
    path = Path(value) if value else Path(default)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=OUT / "round4_result.json")
    args = parser.parse_args()
    import numpy as np
    import pandas as pd
    from scipy.special import expit, logit
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    result_path = args.result.resolve()
    result = json.loads(result_path.read_text())
    recipe_path = OUT / "final_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    recipe_hash = sha(recipe_path)
    if result.get("recipe") is not None and result["recipe"] != recipe:
        raise ValueError("Result recipe differs from final_recipe.json")
    for name, fingerprint in recipe.get("input_sha256", {}).items():
        if sha(local_path(name, name)) != fingerprint:
            raise ValueError("Frozen input/source changed: " + name)
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "is_fraud"])
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    ids, labels = train.id.to_numpy(), train.is_fraud.to_numpy(dtype="int8")
    if len(train) != 699960 or len(sample) != 299984:
        raise ValueError("Unexpected official row counts")
    splits = list(StratifiedKFold(recipe["folds"], shuffle=True, random_state=recipe["seed"]).split(train, labels))
    fold_ids = np.empty(len(train), dtype="int8")
    for fold, (_, validation) in enumerate(splits):
        fold_ids[validation] = fold

    def read_submission(path):
        frame = pd.read_csv(path, float_precision="round_trip")
        if list(frame) != ["id", "is_fraud"] or len(frame) != len(sample):
            raise ValueError(f"Submission columns or row count differ: {path}")
        if not frame.id.is_unique or not np.array_equal(frame.id, sample.id):
            raise ValueError(f"Submission ID order differs: {path}")
        values = frame.is_fraud.to_numpy(dtype="float64")
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"Submission has missing/non-finite/out-of-range probabilities: {path}")
        return frame

    def read_oof(path):
        frame = pd.read_csv(path, float_precision="round_trip")
        if list(frame) != ["id", "y_true", "y_pred", "fold"] or len(frame) != len(train):
            raise ValueError(f"OOF columns or rows differ: {path}")
        if not frame.id.is_unique or not np.array_equal(frame.id, ids) or not np.array_equal(frame.y_true, labels):
            raise ValueError(f"OOF ID/label alignment differs: {path}")
        if not np.array_equal(frame.fold, fold_ids):
            raise ValueError(f"OOF fold assignments differ from the frozen stratification: {path}")
        values = frame.y_pred.to_numpy(dtype="float64")
        if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"OOF has invalid probabilities: {path}")
        return frame

    submission_path = local_path(result.get("submission_path"), OUT / "submission_round4.csv")
    oof_path = local_path(result.get("oof_path"), OUT / "oof_round4.csv")
    submission, oof = read_submission(submission_path), read_oof(oof_path)
    if sha(submission_path) != result["submission_sha256"]:
        raise ValueError("Submission differs from recorded SHA-256")
    recomputed = {
        "roc_auc": float(roc_auc_score(labels, oof.y_pred)),
        "average_precision": float(average_precision_score(labels, oof.y_pred)),
        "log_loss": float(log_loss(labels, np.clip(oof.y_pred, 1e-7, 1 - 1e-7))),
    }
    for key, measured in recomputed.items():
        if abs(measured - result["new_cv_metrics"][key]) > 1e-12:
            raise ValueError("OOF metric mismatch: " + key)

    component_oof, component_test = [], []
    reference_files = set()
    fit_records = []
    for spec in recipe["components"]:
        if spec["kind"] == "reference":
            reference_oof = local_path(spec.get("oof_path", spec.get("reference_oof")), ROOT / "outputs/round3/oof_round3.csv")
            reference_test = local_path(spec.get("submission_path", spec.get("reference_submission")), ROOT / "outputs/round3/submission_round3.csv")
            component_oof.append(read_oof(reference_oof).y_pred.to_numpy())
            component_test.append(read_submission(reference_test).is_fraud.to_numpy())
            reference_files.update((reference_oof, reference_test))
            continue
        directory = OUT / "cv" / spec["name"]
        predictions = np.full(len(train), np.nan)
        tests = []
        for fold, (_, val) in enumerate(splits):
            part = directory / f"fold_{fold}"
            record = json.loads((part / "metrics.json").read_text())
            if record["recipe_sha256"] != recipe_hash or record["spec"] != spec:
                raise ValueError(f"CV fit does not match frozen recipe: {part}")
            if record["component"] != spec["name"] or str(record["fold"]) != str(fold):
                raise ValueError(f"CV fit identity mismatch: {part}")
            if record["fit_info"]["rows"] != len(train) - len(val):
                raise ValueError(f"CV fit training-row count mismatch: {part}")
            frame = pd.read_csv(part / "validation_predictions.csv", float_precision="round_trip")
            if not np.array_equal(frame.id, ids[val]) or not np.array_equal(frame.y_true, labels[val]):
                raise ValueError(f"Fold validation rows differ from frozen split: {part}")
            values = frame.y_pred.to_numpy()
            if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
                raise ValueError(f"Invalid fold probabilities: {part}")
            predictions[val] = values
            tests.append(read_submission(part / "test_predictions.csv").is_fraud.to_numpy())
            fit_records.append({"component": spec["name"], "fold": fold, "rows": len(val)})
        full = directory / "full"
        record = json.loads((full / "metrics.json").read_text())
        if record["recipe_sha256"] != recipe_hash or record["spec"] != spec:
            raise ValueError(f"Full-fit model does not match frozen recipe: {full}")
        if record["component"] != spec["name"] or str(record["fold"]) != "full":
            raise ValueError(f"Full-fit identity mismatch: {full}")
        if record["fit_info"]["rows"] != len(train):
            raise ValueError(f"Full-fit training-row count mismatch: {full}")
        full_predictions = read_submission(full / "test_predictions.csv").is_fraud.to_numpy()
        aggregation = recipe["test_aggregation"]
        if not np.isclose(aggregation["cv_mean"] + aggregation["full_fit"], 1.0):
            raise ValueError("CV/full weights must sum to one")
        component_oof.append(predictions)
        component_test.append(aggregation["cv_mean"] * np.mean(tests, axis=0) + aggregation["full_fit"] * full_predictions)
    weights = np.asarray([item["weight"] for item in recipe["components"]], dtype="float64")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("Component weights must be nonnegative and sum to one")

    def combine(parts):
        if recipe["aggregation_space"] == "logit":
            return expit(sum(weight * logit(np.clip(part, 1e-7, 1 - 1e-7)) for weight, part in zip(weights, parts)))
        if recipe["aggregation_space"] in ("probability", "proba"):
            return sum(weight * part for weight, part in zip(weights, parts))
        raise ValueError("Unknown aggregation space")

    if not np.allclose(combine(component_oof), oof.y_pred, atol=1e-13, rtol=0):
        raise ValueError("Final OOF cannot be reconstructed from the frozen recipe")
    if not np.allclose(combine(component_test), submission.is_fraud, atol=1e-13, rtol=0):
        raise ValueError("Final submission cannot be reconstructed from the frozen recipe")
    report_path = OUT / "fraud_round4_report_draft.docx"
    with zipfile.ZipFile(report_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("DOCX zip corruption")
        for name in archive.namelist():
            if name.endswith(".xml"):
                ET.fromstring(archive.read(name))
        document = archive.read("word/document.xml").decode()
        if not all(section in document for section in SECTIONS):
            raise ValueError("Seven report sections missing")
        if not all(value in document for value in ('w:eastAsia="宋体"', 'w:ascii="Times New Roman"', 'w:val="24"', 'w:val="28"')):
            raise ValueError("Report fonts or sizes differ from course format")
        figure_count = len([name for name in archive.namelist() if name.startswith("word/media/")])
    validation = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "submission_rows": len(submission), "oof_rows": len(oof),
        "submission_sha256": sha(submission_path), "recipe_sha256": recipe_hash,
        "recomputed_cv_metrics": recomputed,
        "sample_id_order_exact": True, "oof_id_labels_exact": True,
        "fold_rows_match_frozen_stratification": True,
        "oof_and_submission_reconstructed_from_frozen_recipe": True,
        "word_seven_sections_fonts_xml_verified": True, "embedded_png_count": figure_count,
        "new_public_score": result.get("new_public_score"),
        "new_oof_is_post_selection_diagnostic": True,
    }
    validation_path = OUT / "package_validation.json"
    validation_path.write_text(json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    files = {result_path, recipe_path, submission_path, oof_path, report_path, validation_path}
    mandatory = [ROOT / "README_ROUND4.md", ROOT / "requirements-round4.txt"]
    for path in mandatory:
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(path)
    files.update(ROOT.glob("requirements*.txt"))
    files.update(path for path in ROOT.glob("README*.md") if path.is_file())
    if (ROOT / "THIRD_PARTY_NOTICES.md").is_file():
        files.add(ROOT / "THIRD_PARTY_NOTICES.md")
    for directory in ("src", "scripts", "tests"):
        files.update((ROOT / directory).rglob("*.py"))
    allowed = {".py", ".json", ".csv", ".png", ".docx", ".txt", ".md", ".sha256"}
    for path in OUT.rglob("*"):
        if not path.is_file():
            continue
        parts = path.relative_to(OUT).parts
        if "nn_cache" in parts or any(part.startswith(".") or part == "__pycache__" for part in parts):
            continue
        if path.suffix not in allowed and path.name != "LICENSE":
            continue
        # Public repository-list queries are discovery metadata, not model inputs.
        if path.name.endswith("_repos.json") or path.name in {"slayer_tree.json", "package_result.json"}:
            continue
        files.add(path)
    round3 = ROOT / "outputs/round3"
    for name in ("final_recipe.json", "round3_result.json", "oof_round3.csv", "submission_round3.csv", "public_result.json", "validation.json"):
        path = round3 / name
        if path.is_file():
            reference_files.add(path)
    old_recipe = json.loads((round3 / "final_recipe.json").read_text())
    reference_fit_count = 0
    for spec in old_recipe["components"]:
        for fold in [*range(old_recipe["folds"]), "full"]:
            directory = round3 / "cv" / spec["name"] / ("full" if fold == "full" else f"fold_{fold}")
            for name in ("metrics.json", "test_predictions.csv", *(() if fold == "full" else ("validation_predictions.csv",))):
                path = directory / name
                if not path.is_file():
                    raise FileNotFoundError(path)
                reference_files.add(path)
            reference_fit_count += 1
    if reference_fit_count != 12:
        raise ValueError("Expected the round-three anchor's original 12 component fits")
    files.update(reference_files)
    # Keep the inputs needed by the shipped development analyzer and by the
    # old reference runner's automatic aggregate/report step, without weights.
    for candidate in ("digit_boost_m20", "digit_boost_multismooth"):
        for name in ("metrics.json", "selection_predictions.csv"):
            path = round3 / "experiments" / candidate / name
            if not path.is_file():
                raise FileNotFoundError(path)
            files.add(path)
    for relative in ("outputs/optimization/optimized_model_result.json", "outputs/optimization/oof_optimized.csv",
                     "outputs/round3/development_comparison.csv"):
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(path)
    if (round3 / "development_comparison.json").is_file():
        files.add(round3 / "development_comparison.json")
    for path in (round3 / "references/kabartay_s6e11").rglob("*"):
        if path.is_file() and (path.suffix in {".py", ".json", ".md", ".txt"} or path.name == "LICENSE"):
            files.add(path)
    entries = {"source/" + path.relative_to(ROOT).as_posix(): path for path in sorted(files)}
    diagnostics = OUT / "experiments/nn_cache"
    for name, renamed in (("realmlp_first_attempt.json", "realmlp_first_attempt.json"), ("validation.json", "neural_preprocessing_validation.json")):
        if (diagnostics / name).is_file():
            entries[f"source/outputs/round4/diagnostics/{renamed}"] = diagnostics / name
    for name in entries:
        if name.endswith(("/train.csv", "/test.csv", ".joblib", ".zip")) or "/nn_cache/" in name:
            raise ValueError("Disallowed archive entry: " + name)
    if not any(name.endswith("/slayer_source/LICENSE") for name in entries):
        raise ValueError("Source license missing")
    manifest = {name: {"bytes": path.stat().st_size, "sha256": sha(path)} for name, path in entries.items()}
    destination = OUT / "fraud_round4_results.zip"
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in entries.items():
            archive.write(path, name)
        archive.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("README.txt", "进入source目录阅读README_ROUND4.md。提交文件为source/outputs/round4/submission_round4.csv。0.95131属于旧版；本地OOF为选型后诊断，新Public另行记录。原始比赛数据、模型权重、缓存和旧压缩包不包含在内。\n")
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive integrity failed")
        for name, fingerprint in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != fingerprint["sha256"]:
                raise ValueError("Archive fingerprint mismatch: " + name)
    temporary.replace(destination)
    print(json.dumps({"archive": str(destination), "bytes": destination.stat().st_size,
                      "sha256": sha(destination), "entries": len(entries) + 2,
                      "reference_original_fits": reference_fit_count,
                      "validation": validation}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
