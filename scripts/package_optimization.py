"""Check measured predictions and package the optimization evidence and source."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    output = ROOT / "outputs/optimization"
    result = json.loads((output / "optimized_model_result.json").read_text())
    recipe = json.loads((output / "final_recipe.json").read_text())
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "is_fraud"])
    submission = pd.read_csv(output / "submission_optimized.csv")
    assert list(submission) == list(sample) == ["id", "is_fraud"]
    pd.testing.assert_series_equal(submission["id"], sample["id"])
    assert submission["id"].is_unique and len(submission) == 299984
    probabilities = submission["is_fraud"].to_numpy()
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    assert sha256(output / "submission_optimized.csv") == result["submission_sha256"]
    baseline_sha = "5715d7a9062fb88497386014ed82f4aa011017766a5b7b6ade0e43ce6b8c1a00"
    assert sha256(output / "submission_baseline.csv") == baseline_sha
    assert sha256(ROOT / "outputs/server_run/submission.csv") == baseline_sha
    assert result["optimized_public_score"] is None

    oof = pd.read_csv(output / "oof_optimized.csv")
    assert len(oof) == len(train) == 699960 and oof["id"].is_unique
    pd.testing.assert_series_equal(oof["id"], train["id"])
    assert np.array_equal(oof["y_true"], train["is_fraud"])
    assert oof.notna().all().all()
    recomputed = {"roc_auc": roc_auc_score(oof["y_true"], oof["y_pred"]),
                  "average_precision": average_precision_score(oof["y_true"], oof["y_pred"]),
                  "log_loss": log_loss(oof["y_true"], np.clip(oof["y_pred"], 1e-7, 1 - 1e-7))}
    for key, value in recomputed.items():
        assert abs(value - result["new_cv_metrics"][key]) < 1e-12
    model_dir = output / "cv" / recipe["candidate"]
    fold_test = []
    splits = StratifiedKFold(3, shuffle=True, random_state=42).split(train, train["is_fraud"])
    for fold, (fit_indices, val_indices) in enumerate(splits):
        val = pd.read_csv(model_dir / f"fold_{fold}/validation_predictions.csv")
        assert np.array_equal(val["id"], train.iloc[val_indices]["id"])
        assert not set(train.iloc[fit_indices]["id"]) & set(val["id"])
        assert np.array_equal(oof.loc[oof["fold"] == fold, "id"], train.iloc[val_indices]["id"])
        fold_test.append(pd.read_csv(model_dir / f"fold_{fold}/test_predictions.csv")["is_fraud"].to_numpy())
    full_test = pd.read_csv(model_dir / "full/test_predictions.csv")["is_fraud"].to_numpy()
    reconstructed = (recipe["test_aggregation"]["cv_mean"] * np.mean(fold_test, axis=0)
                     + recipe["test_aggregation"]["full_fit"] * full_test)
    assert np.allclose(reconstructed, probabilities, atol=1e-14, rtol=0)

    docx_path = output / "credit_card_fraud_optimization_report_draft.docx"
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(docx_path) as docx:
        assert docx.testzip() is None
        for name in docx.namelist():
            if name.endswith(".xml"):
                ET.fromstring(docx.read(name))
        document = ET.fromstring(docx.read("word/document.xml"))
        text = "".join(document.itertext())
        assert "0.94763" in text and "新文件尚未取得Kaggle Public" in text
        for title in ["一、实验目的", "二、实验原理", "三、实验内容", "四、实验步骤", "五、实验结果", "六、实验分析", "七、个人心得"]:
            assert title in text
        assert len([name for name in docx.namelist() if name.startswith("word/media/")]) == 2
        fonts = document.findall(".//w:rFonts", ns)
        assert any(font.get("{" + ns["w"] + "}eastAsia") == "宋体" for font in fonts)
    validation = {"verified_at_utc": datetime.now(timezone.utc).isoformat(),
                  "submission_rows": len(submission), "oof_rows": len(oof),
                  "submission_sha256": result["submission_sha256"], "baseline_sha256_unchanged": baseline_sha,
                  "recomputed_cv_metrics": recomputed,
                  "probability_min": float(probabilities.min()), "probability_max": float(probabilities.max()),
                  "sample_id_order_exact": True, "fold_ids_match_seed42_stratification": True,
                  "final_probability_reconstructed_from_frozen_recipe": True,
                  "report_xml_fonts_seven_sections_and_two_figures": True,
                  "optimized_public_score": None,
                  "limitation": recipe["evaluation_note"]}
    (output / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2, allow_nan=False))

    files = set()
    for name in ["README.md", "README_OPTIMIZATION.md", "requirements.txt", "requirements-optimization.txt",
                 "requirements-experiments-optional.txt", "credit_card_fraud_s6e11.ipynb"]:
        files.add(ROOT / name)
    for directory in ["src", "scripts", "tests"]:
        files.update((ROOT / directory).glob("*.py"))
    for path in output.rglob("*"):
        if not path.is_file() or path.suffix not in {".csv", ".json", ".txt", ".docx", ".png", ".log"}:
            continue
        if any(part.startswith(".") for part in path.relative_to(output).parts):
            continue
        # Development test predictions were exploratory, and are not submissions.
        if "experiments" in path.parts and path.name == "test_predictions.csv":
            continue
        files.add(path)
    baseline = ROOT / "outputs/server_run"
    for name in ["rank_record.json", "data_audit.json", "data_summary.json", "data_profile.csv",
                 "model_comparison.csv", "threshold_analysis.csv", "selection_decision.json",
                 "credit_card_fraud_report_draft.docx", "credit_card_fraud_report_draft.txt",
                 "final_model/metrics.json", "final_model/oof_predictions.csv"]:
        files.add(baseline / name)
    files.update((baseline / "figures").glob("*.png"))
    for name in ["metrics.json", "selection_predictions.csv"]:
        files.add(baseline / "experiments/lightgbm_shallow_raw" / name)
    entries = {"source/" + str(path.relative_to(ROOT)): path for path in sorted(files)}
    assert all(path.is_file() for path in entries.values())
    manifest = {name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for name, path in entries.items()}
    archive_path = output / "fraud_optimized_results.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in entries.items():
            archive.write(path, name)
        archive.writestr("MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("README.txt", "进入source目录阅读README_OPTIMIZATION.md。比赛原始数据与模型权重不随包分发；预测、运行记录、两轮报告与源码已保留。上传source/outputs/optimization/submission_optimized.csv，新Public尚未知。\n")
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        for name, record in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == record["sha256"]
        assert not any(name.endswith(("train.csv", "test.csv", ".joblib")) for name in archive.namelist())
        assert "source/src/fraud_boosting.py" in archive.namelist()
        assert "source/scripts/cross_validate_optimization.py" in archive.namelist()
    print(json.dumps({"validation": validation, "archive": str(archive_path),
                      "archive_bytes": archive_path.stat().st_size, "entries": len(entries) + 2,
                      "archive_sha256": sha256(archive_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
