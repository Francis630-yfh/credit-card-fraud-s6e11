"""Verify and package final third-round artifacts without private competition rows."""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round3"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import numpy as np
    import pandas as pd
    from scipy.special import expit, logit
    from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
    from sklearn.model_selection import StratifiedKFold
    recipe_path = OUT / "final_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    result = json.loads((OUT / "round3_result.json").read_text())
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "is_fraud"])
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    submission = pd.read_csv(OUT / "submission_round3.csv")
    assert list(submission) == list(sample) == ["id", "is_fraud"]
    pd.testing.assert_series_equal(submission.id, sample.id)
    assert submission.id.is_unique and len(submission) == 299984
    assert submission.notna().all().all()
    assert np.isfinite(submission.is_fraud).all() and submission.is_fraud.between(0, 1).all()
    oof = pd.read_csv(OUT / "oof_round3.csv")
    assert len(oof) == len(train) == 699960 and oof.id.is_unique
    pd.testing.assert_series_equal(oof.id, train.id)
    assert np.array_equal(oof.y_true, train.is_fraud)
    recomputed = {"roc_auc": roc_auc_score(oof.y_true, oof.y_pred),
                  "average_precision": average_precision_score(oof.y_true, oof.y_pred),
                  "log_loss": log_loss(oof.y_true, np.clip(oof.y_pred, 1e-7, 1-1e-7))}
    for key in recomputed:
        assert abs(recomputed[key] - result["new_cv_metrics"][key]) < 1e-12
    assert result["new_public_score"] is None
    assert sha(OUT / "submission_round3.csv") == result["submission_sha256"]
    for name, fingerprint in recipe["data_sha256"].items():
        assert sha(ROOT / "data" / name) == fingerprint
    old_public = json.loads((ROOT / "outputs/optimization/public_result.json").read_text())
    assert old_public["public_score"] == .94830
    assert old_public["submission_sha256"] == sha(ROOT / "outputs/optimization/submission_optimized.csv")
    splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(train, train.is_fraud))
    oof_parts, test_parts = [], []
    for spec in recipe["components"]:
        directory = OUT / "cv" / spec["name"]
        component_oof = np.full(len(train), np.nan)
        component_test = []
        for fold, (_, val) in enumerate(splits):
            prediction = pd.read_csv(directory / f"fold_{fold}/validation_predictions.csv")
            assert np.array_equal(prediction.id, train.iloc[val].id)
            assert np.array_equal(prediction.y_true, train.iloc[val].is_fraud)
            component_oof[val] = prediction.y_pred.to_numpy()
            testing = pd.read_csv(directory / f"fold_{fold}/test_predictions.csv")
            pd.testing.assert_series_equal(testing.id, sample.id)
            component_test.append(testing.is_fraud.to_numpy())
        full = pd.read_csv(directory / "full/test_predictions.csv")
        pd.testing.assert_series_equal(full.id, sample.id)
        oof_parts.append(component_oof)
        test_parts.append(recipe["test_aggregation"]["cv_mean"] * np.mean(component_test, axis=0)
                          + recipe["test_aggregation"]["full_fit"] * full.is_fraud.to_numpy())
    weights = [spec["weight"] for spec in recipe["components"]]
    def combine(parts):
        if len(parts) == 1:
            return parts[0]
        if recipe["aggregation_space"] == "logit":
            return expit(sum(weight * logit(np.clip(p, 1e-7, 1-1e-7)) for weight, p in zip(weights, parts)))
        return sum(weight * p for weight, p in zip(weights, parts))
    assert np.allclose(combine(oof_parts), oof.y_pred, atol=1e-14, rtol=0)
    assert np.allclose(combine(test_parts), submission.is_fraud, atol=1e-14, rtol=0)
    report = OUT / "fraud_round3_report_draft.docx"
    with zipfile.ZipFile(report) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            if name.endswith(".xml"):
                ET.fromstring(archive.read(name))
        document = archive.read("word/document.xml").decode()
        for title in ["一、实验目的", "二、实验原理", "三、实验内容", "四、实验步骤", "五、实验结果", "六、实验分析", "七、个人心得"]:
            assert title in document
        assert 'w:eastAsia="宋体"' in document and 'w:ascii="Times New Roman"' in document
        assert 'w:val="24"' in document and 'w:val="28"' in document
        assert len([name for name in archive.namelist() if name.startswith("word/media/")]) == 2
    validation = {"verified_at_utc": datetime.now(timezone.utc).isoformat(),
                  "submission_rows": len(submission), "oof_rows": len(oof),
                  "submission_sha256": result["submission_sha256"],
                  "recomputed_cv_metrics": recomputed, "sample_id_order_exact": True,
                  "each_fold_ids_match_seed42_stratification": True,
                  "oof_and_test_reconstructed_from_recipe": True,
                  "all_data_fingerprints_match_original_upload": True,
                  "old_public_csv_preserved": True, "new_public_score": None,
                  "word_xml_fonts_figures_checked": True,
                  "note": result["validation_note"]}
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False))
    files = set()
    for name in ["README.md", "README_OPTIMIZATION.md", "README_ROUND3.md", "THIRD_PARTY_NOTICES.md",
                 "requirements.txt", "requirements-optimization.txt", "requirements-experiments-optional.txt",
                 "requirements-round3.txt", "credit_card_fraud_s6e11.ipynb"]:
        files.add(ROOT / name)
    for directory in ["src", "scripts", "tests"]:
        files.update((ROOT / directory).rglob("*.py"))
    for path in OUT.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".md", ".csv", ".json", ".log", ".png", ".docx", ".txt"} and path.name != "LICENSE":
            continue
        if any(part.startswith(".") for part in path.relative_to(OUT).parts):
            continue
        if path.name == "test_predictions.csv" and "cv" not in path.relative_to(OUT).parts:
            continue
        if path.name == "package_final.log":
            continue
        files.add(path)
    for name in ["public_result.json", "optimized_model_result.json", "oof_optimized.csv", "submission_optimized.csv",
                 "credit_card_fraud_optimization_report_draft.docx", "baseline_public_result.json"]:
        files.add(ROOT / "outputs/optimization" / name)
    for name in ["data_audit.json", "data_summary.json", "rank_record.json", "credit_card_fraud_report_draft.docx", "submission.csv"]:
        files.add(ROOT / "outputs/server_run" / name)
    entries = {"source/" + str(path.relative_to(ROOT)): path for path in sorted(files)}
    assert all(path.is_file() for path in entries.values())
    manifest = {name: {"bytes": path.stat().st_size, "sha256": sha(path)} for name, path in entries.items()}
    destination = OUT / "fraud_round3_results.zip"
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in entries.items():
            archive.write(path, name)
        archive.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("README.txt", "进入source目录阅读README_ROUND3.md。新提交为source/outputs/round3/submission_round3.csv。原始数据、模型权重和他人预测不随包分发；新Public未知，0.94830属于上一版CSV。\n")
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        for name, record in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == record["sha256"]
        assert not any(name.endswith(("train.csv", "test.csv", ".joblib")) for name in archive.namelist())
        assert "source/outputs/round3/references/kabartay_s6e11/LICENSE" in archive.namelist()
    print(json.dumps({"validation": validation, "archive": str(destination),
                      "archive_bytes": destination.stat().st_size, "entries": len(entries) + 2,
                      "archive_sha256": sha(destination)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
