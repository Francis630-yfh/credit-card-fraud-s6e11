"""Package round-five diagnostics; deliberately exports no new submission."""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
from xml.etree import ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round5"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    comparison = json.loads((OUT / "development_comparison.json").read_text())
    if abs(comparison["baseline_auc"] - .9466121321283523) > 1e-13:
        raise ValueError("The round-four development anchor changed")
    # Old frozen inputs must remain byte-identical throughout this exploration.
    recipe = json.loads((ROOT / "outputs/round4/final_recipe.json").read_text())
    for relative, digest in recipe["input_sha256"].items():
        path = Path(relative)
        path = path if path.is_absolute() else ROOT / path
        if sha(path) != digest:
            raise ValueError(f"Frozen input changed: {relative}")
    report = OUT / "fraud_round5_report_draft.docx"
    with zipfile.ZipFile(report) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupted report")
        for name in archive.namelist():
            if name.endswith(".xml"):
                ET.fromstring(archive.read(name))
        text = archive.read("word/document.xml").decode()
        for section in ("一、实验目的", "二、实验原理", "三、实验内容", "四、实验步骤",
                        "五、实验结果", "六、实验分析", "七、个人心得"):
            if section not in text:
                raise ValueError(f"Missing course section: {section}")
        for pattern in ('w:eastAsia="宋体"', 'w:ascii="Times New Roman"', 'w:val="24"', 'w:val="28"'):
            if pattern not in text:
                raise ValueError(f"Missing report typography: {pattern}")
        if "0.95137" not in text:
            raise ValueError("Report does not contain the latest user-reported score")

    versions = {}
    for package in ("numpy", "pandas", "scikit-learn", "scipy", "joblib", "torch", "pytabkit",
                    "lightgbm", "catboost", "interpret-core", "dill", "pytorch-lightning",
                    "torchmetrics", "lightning-utilities", "filelock", "tokenizers"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    runtime_path = OUT / "runtime_versions.json"
    runtime_path.write_text(json.dumps(versions, indent=2) + "\n")

    files = {report, runtime_path, ROOT / "README_ROUND5.md",
             ROOT / "THIRD_PARTY_NOTICES.md", ROOT / "THIRD_PARTY_NOTICES_ROUND5.md"}
    for directory in ("src", "scripts"):
        files.update((ROOT / directory).glob("*.py"))
    files.update(ROOT.glob("requirements*.txt"))
    # Include only small experiment metadata and the development predictions
    # needed for recomputation, not large test predictions, caches or weights.
    for part in (OUT / "experiments").iterdir():
        if part.is_dir():
            files.update(part.glob("*.json"))
            files.update(part.glob("*.py"))
            prediction = part / "selection_predictions.csv"
            if prediction.is_file():
                files.add(prediction)
    for filename in ("development_comparison.json", "development_comparison.csv", "baseline_public_result.json",
                     "char_review.json", "character_checkpoint_validation.json", "round5_diagnostic_result.json",
                     "report_validation.json"):
        path = OUT / filename
        if path.is_file():
            files.add(path)
    for name in ("char_standalone.log", "char_glm_offset.log", "neural_v5_raw.log", "neural_v5_scale_te.log", "neural_v5_tabm.log"):
        path = OUT / name
        if path.is_file():
            files.add(path)
    for relative in ("round3/experiments/digit_boost_m20", "round3/experiments/digit_boost_multismooth",
                     "round4/experiments/lgb_enc_scalecv3", "round4/experiments/cat_offset_d2_long"):
        for name in ("metrics.json", "selection_predictions.csv"):
            files.add(ROOT / "outputs" / relative / name)
    for relative in ("round3/final_recipe.json", "round3/public_result.json", "round4/final_recipe.json",
                     "round4/round4_result.json", "round4/public_result.json", "round4/validation.json"):
        files.add(ROOT / "outputs" / relative)
    # Research notes can mention the unlicensed reference, but its implementation
    # is excluded by an explicit, narrow list instead of a recursive archive.
    files.add(OUT / "references/research_notes.json")
    files.add(OUT / "references/source_inventory.json")
    files.add(OUT / "references/original_data_audit.json")
    files.update((OUT / "references/kabartay_new_jobs").glob("*.txt"))
    jace = OUT / "references/new_repositories/z5rcnws7bz-eng__reading-the-generators-handwriting-machine-learning-research-JaceE.Roman"
    for name in ("LICENSE", "NOTICE.md"):
        files.add(jace / name)
    for relative in ("round3/references/kabartay_s6e11/LICENSE", "round4/references/slayer_source/LICENSE",
                     "round4/references/gpt2_tokenizer/LICENSE"):
        files.add(ROOT / "outputs" / relative)
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
        relative = path.relative_to(ROOT).as_posix()
        if "akmalkhaniub__" in relative or path.suffix in (".joblib", ".npy", ".npz") or path.name == "test_predictions.csv":
            raise ValueError(f"Excluded artifact entered package: {relative}")

    target = OUT / "round5_diagnostics.zip"
    manifest = {path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(files)}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(files):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("SHA256_MANIFEST.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive failed CRC")
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Archive checksum mismatch: {name}")
    result = {"archive": str(target.relative_to(ROOT)), "bytes": target.stat().st_size,
              "sha256": sha(target), "source_and_metadata_files": len(files),
              "frozen_round4_inputs_unchanged": True, "report_xml_and_course_sections_verified": True,
              "zip_crc_and_all_entry_sha256_verified": True,
              "new_submission_included": False, "raw_data_or_model_weights_included": False,
              "unlicensed_reference_implementation_included": False}
    (OUT / "package_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
