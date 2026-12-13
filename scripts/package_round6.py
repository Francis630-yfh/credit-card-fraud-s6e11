"""Package a small, explicitly credited round-six reproduction; never submit.

Only the paths in package_files() are distributed. In particular, retrieved
upstream Notebook/source blobs, competition data, banks and models are absent.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
ROUND = ROOT / "outputs/round6"
FINAL = ROUND / "final"
POOL = ROUND / "public_inputs/neural_pool"
TARGET = ROUND / "fraud_round6_materials.zip"
INPUT_HASHES = {
    "goodpjw2008_v50/submission.csv": "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a",
    "goodpjw2008_v50/submission_step_ac.csv": "f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484",
    "daoviet_v20/submission.csv": "43a87a7ed5c1e752c2fe125c98e3ccdbc4904c59c3848b542de93d708d5bf2c8",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path):
    return json.loads(path.read_text())


def read_csv(path: Path):
    with path.open(newline="", encoding="ascii") as handle:
        reader = csv.reader(handle)
        if next(reader) != ["id", "is_fraud"]:
            raise ValueError(f"Wrong CSV columns: {path}")
        ids, values = [], []
        for row in reader:
            if len(row) != 2:
                raise ValueError(f"Malformed CSV row: {path}")
            ids.append(row[0])
            value = float(row[1])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"Invalid prediction: {path}")
            values.append(value)
    if len(ids) != 299984 or len(set(ids)) != len(ids):
        raise ValueError(f"Wrong row count or duplicate IDs: {path}")
    return ids, values


def rank_signature(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    boundaries = [values[order[i]] != values[order[i - 1]] for i in range(1, len(order))]
    return order, boundaries


def validate_final():
    recipe, result = load(FINAL / "recipe.json"), load(FINAL / "result.json")
    validation = load(FINAL / "validation.json")
    for record in (recipe, result):
        if record.get("new_public_score") is not None or record.get("new_cv_score") is not None:
            raise ValueError("This package snapshot must not claim a new measured Public/CV score")
        if record.get("automatic_submission_performed") is not False:
            raise ValueError("Unexpected submission status")
    if result.get("source_notebook_best_public_score") != 0.95758:
        raise ValueError("Unexpected source score evidence")
    if not validation.get("passed"):
        raise ValueError("Final build validation did not pass")
    if sha(FINAL / "recipe.json") != result["recipe_sha256"]:
        raise ValueError("Recipe changed after result.json was generated")
    inputs = {}
    for relative, digest in INPUT_HASHES.items():
        path = POOL / relative
        if sha(path) != digest:
            raise ValueError(f"Pinned public prediction changed: {relative}")
        inputs[relative] = read_csv(path)
    sample_ids = inputs["goodpjw2008_v50/submission.csv"][0]
    if any(ids != sample_ids for ids, _ in inputs.values()):
        raise ValueError("Public prediction ID order differs")
    sample = ROOT / "data/sample_submission.csv"
    if sample.exists() and read_csv(sample)[0] != sample_ids:
        raise ValueError("IDs differ from the official sample")
    summaries = {}
    for key, filename, alpha in (
        ("primary", "submission_round6.csv", 1.28),
        ("secondary", "submission_round6_alpha078.csv", 0.78),
    ):
        path, record = FINAL / filename, result[key]
        ids, values = read_csv(path)
        if ids != sample_ids or record["alpha"] != alpha:
            raise ValueError(f"Unexpected candidate or ID order: {filename}")
        if sha(path) != record["csv_sha256"] or path.stat().st_size != record["csv_bytes"]:
            raise ValueError(f"Final CSV fingerprint differs: {filename}")
        if not record.get("passed") or not record.get("ordering_and_ties_exact"):
            raise ValueError(f"Candidate validation failed: {filename}")
        if path.with_suffix(".sha256").read_text().split()[0] != sha(path):
            raise ValueError(f"SHA sidecar differs: {filename}")
        zip_path = path.with_suffix(".zip")
        if sha(zip_path) != record["zip_sha256"]:
            raise ValueError(f"Submission ZIP fingerprint differs: {filename}")
        with zipfile.ZipFile(zip_path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Submission ZIP CRC failed: {filename}")
            if archive.read(filename) != path.read_bytes():
                raise ValueError(f"Submission ZIP contents differ: {filename}")
        if key == "primary" and rank_signature(values) != rank_signature(inputs["daoviet_v20/submission.csv"][1]):
            raise ValueError("Primary ranking/ties differ from the pinned daoviet v20 output")
        summaries[key] = {"rows": len(ids), "csv_sha256": sha(path), "alpha": alpha}
    return recipe, result, summaries


def render_readme(recipe, result):
    primary, secondary = result["primary"], result["secondary"]
    return f"""# 第六轮提交与复现材料

下载 `outputs/round6/final/submission_round6.zip`，完整解压后上传其中的 `submission_round6.csv` 到 Kaggle。不要直接上传 ZIP，也不要复制网页预览里的部分行。主文件 alpha=1.28；`submission_round6_alpha078.zip` 是 alpha=0.78 的备选。

本轮使用第三方公开预测和已发表的排名延伸公式。来源 Notebook 的官方 **bestPublicScore=0.95758**；这是来源最佳成绩，不能记作本文件的实测成绩。当前本轮 Public、CV、排名均未取得；没有自动提交。主文件与 daoviet v20 输出的全部排名和并列关系一致。

两个最终 CSV 均为 {primary['rows']:,} 行，ID 顺序匹配样例，无空值，ASCII/CRLF、15位小数。主文件 {primary['csv_bytes']:,} 字节，SHA-256 `{primary['csv_sha256']}`；备选 SHA-256 `{secondary['csv_sha256']}`。ZIP 已做 CRC 和解压内容校验，详细证据见 `final/validation.json`、`recipe.json`、`result.json`。

## 来源与公式

数值输入 AG/AC 来自 [goodpjw2008 v50](https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556)。复现方法来自 [daoviet v20](https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420)，并保留 wenimohamed、areebbb、malyshevdanil 等上游署名。

```text
AG SHA256  {INPUT_HASHES['goodpjw2008_v50/submission.csv']}
AC SHA256  {INPUT_HASHES['goodpjw2008_v50/submission_step_ac.csv']}
U(v) = (average_rank(v)-0.5)/N
L(v) = logit(U(v))
gap = L(AG)-L(AC)
cap = quantile(abs(gap[非zone行]), 0.99)
score = L(AG)+alpha*clip(gap,-cap,cap)
pred = U(U(score)-2*zone_mask)
```

本次 cap={recipe['cap_nonzone_abs_gap_quantile']:.17g}，采用来源公开的四个区域，共 {recipe['test_zone_rows']:,} 个测试行；定义见 recipe。固定复现 alpha=1.28 和0.78，没有搜索新系数。最终按 `average_rank/(N+1)` 导出，保持排名及并列关系，改变概率标度。完整方法没有配对 OOF；Public 驱动的系数与区域不构成独立 CV 证据。

## 本地重建

将本人已取得的比赛 `test.csv`、`sample_submission.csv` 放入 `data/`，安装 numpy、pandas、scipy，在项目根目录运行：

```bash
python scripts/build_round6.py
python scripts/package_round6.py
```

材料包保留 AG/AC 和 daoviet 的数值 CSV、自己编写的脚本、来源元数据与校验记录；不含原始比赛数据、模型、大型预测池或上游完整 Notebook/提取源码。上游 Notebook 的精确许可证未从可读元数据核实，不声明为已核实 Apache2。[kabartay 的区域辅助方法](https://github.com/kabartay/playground-series-s6e11/blob/7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b/src/zones.py)用于 `src/fraud_rank_v6.py`；代码版权声明及 `outputs/round6/rank_experiments/kabartay_LICENSE` 一并保留。

打包脚本会将白名单 ZIP 解压至临时目录，仅链接已有 test/sample 数据，在不含上游源码和大型池的环境重跑 build，并核对两个最终 CSV 的字节 SHA。验收结果见 `outputs/round6/package_rebuild_validation.json`。

原自行训练的前三至五轮材料保持原样。本轮不能冒称全部自行训练，课程自训过程仍引用原材料。重建或重新打包不会替你提交比赛。
"""


def package_files():
    relative = [
        "README_ROUND6.md", "scripts/build_round6.py", "scripts/package_round6.py",
        "src/fraud_public_v6.py", "src/fraud_rank_v6.py",
        "outputs/round6/rank_experiments/kabartay_LICENSE",
        "outputs/round6/final/recipe.json", "outputs/round6/final/result.json",
        "outputs/round6/final/validation.json",
        "outputs/round6/references/high_public_method_notes.json",
        "outputs/round6/references/neural_pool/manifest.json",
        "outputs/round6/references/neural_pool/high_public_csv_audit.json",
        "outputs/round6/references/neural_pool/goodpjw2008_submission.csv.download.json",
        "outputs/round6/references/neural_pool/goodpjw2008_submission_step_ac.csv.download.json",
        "outputs/round6/references/neural_pool/daoviet_submission.csv.download.json",
        "outputs/round6/references/rpc/frontend_good_license.json",
        "outputs/round6/references/rpc/frontend_daoviet_license.json",
    ]
    for stem in ("submission_round6", "submission_round6_alpha078"):
        relative.extend(f"outputs/round6/final/{stem}{suffix}"
                        for suffix in (".csv", ".sha256", ".validation.json", ".zip"))
    relative.extend("outputs/round6/public_inputs/neural_pool/" + name for name in INPUT_HASHES)
    paths = [ROOT / name for name in relative]
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing/unsafe whitelisted package file: {path}")
        if path.suffix == ".json":
            value = load(path)
            # GetKernel RPC JSON contains upstream source in blob.source and must
            # never be added simply because its filename ends in .json.
            def has_blob(obj):
                if isinstance(obj, dict):
                    return "blob" in obj or any(has_blob(v) for v in obj.values())
                return isinstance(obj, list) and any(has_blob(v) for v in obj)
            if has_blob(value):
                raise ValueError(f"Upstream source blob is excluded: {path}")
    return paths


def write_archive(path, files):
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for item in sorted(files):
            archive.write(item, item.relative_to(ROOT).as_posix())
        archive.writestr("SHA256_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Materials ZIP failed CRC")
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f"Materials ZIP entry hash differs: {name}")
        if set(archive.namelist()) != set(manifest) | {"SHA256_MANIFEST.json"}:
            raise ValueError("Materials ZIP contains an unexpected entry")
    return manifest


def check_offline_rebuild(archive_path, summaries):
    """Exercise the actual archive in a clean path, with only raw-data links."""
    with tempfile.TemporaryDirectory(prefix="round6_package_rebuild_", dir="/tmp") as temporary:
        checkout = Path(temporary)
        with zipfile.ZipFile(archive_path) as archive:
            for name in archive.namelist():
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe archive path")
            archive.extractall(checkout)
        data = checkout / "data"
        data.mkdir()
        for name in ("test.csv", "sample_submission.csv"):
            source = ROOT / "data" / name
            if not source.is_file():
                raise ValueError(f"Official data needed for offline verification: {source}")
            (data / name).symlink_to(source)
        # The only source implementations in this checkout are our own package
        # whitelist (plus the attributed MIT zones helper), never RPC blobs.
        forbidden = list(checkout.rglob("*.ipynb")) + list(checkout.rglob("*.extracted.py"))
        if forbidden:
            raise ValueError("Offline checkout unexpectedly contains upstream source")
        process = subprocess.run(
            [sys.executable, "scripts/build_round6.py"], cwd=checkout,
            capture_output=True, text=True, timeout=180, check=False)
        if process.returncode:
            raise RuntimeError("Offline package rebuild failed:\n" + process.stdout[-3000:] + process.stderr[-5000:])
        reproduced = {}
        for key, name in (("primary", "submission_round6.csv"),
                          ("secondary", "submission_round6_alpha078.csv")):
            digest = sha(checkout / "outputs/round6/final" / name)
            if digest != summaries[key]["csv_sha256"]:
                raise ValueError(f"Offline rebuilt CSV differs: {name}")
            reproduced[name] = digest
        return {"passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "actual_zip_extracted_and_rebuilt": True,
                "temporary_directory_prefix": "/tmp/round6_package_rebuild_",
                "raw_data_supplied_by_readonly_symlinks": ["data/test.csv", "data/sample_submission.csv"],
                "upstream_source_or_large_bank_present": False,
                "command": "python scripts/build_round6.py", "exit_code": process.returncode,
                "exact_reproduced_csv_sha256": reproduced,
                "new_public_score": None, "new_cv_score": None,
                "automatic_submission_performed": False,
                "final_archive_difference": "Only this generated audit JSON and its manifest entry are added after rebuilding; executable code and all numerical inputs are unchanged."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate existing files without writing a package")
    args = parser.parse_args()
    recipe, result, summaries = validate_final()
    if args.check:
        files = package_files()
        print(json.dumps({"passed": True, "package_written": False,
                          "files": len(files), "candidates": summaries}, indent=2))
        return
    (ROOT / "README_ROUND6.md").write_text(render_readme(recipe, result), encoding="utf-8")
    files = package_files()
    pending = TARGET.with_suffix(".pending.zip")
    write_archive(pending, files)
    offline = check_offline_rebuild(pending, summaries)
    offline_path = ROUND / "package_rebuild_validation.json"
    offline_path.write_text(json.dumps(offline, indent=2) + "\n")
    files.append(offline_path)
    write_archive(pending, files)
    pending.replace(TARGET)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "archive": str(TARGET.relative_to(ROOT)), "bytes": TARGET.stat().st_size,
              "sha256": sha(TARGET), "files": len(files), "zip_crc_passed": True,
              "all_entry_sha256_verified": True, "whitelist_only": True,
              "offline_rebuild_csv_sha256_exact": True,
              "upstream_notebook_or_source_blob_included": False,
              "raw_competition_data_models_or_large_bank_included": False,
              "third_party_numeric_predictions_included": True,
              "new_public_score": None, "new_cv_score": None,
              "automatic_submission_performed": False, "candidates": summaries}
    (ROUND / "package_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    (ROUND / "fraud_round6_materials.sha256").write_text(f"{sha(TARGET)}  {TARGET.name}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
