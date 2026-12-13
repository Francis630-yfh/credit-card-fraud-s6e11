"""Create a Kaggle replay notebook using explicitly credited public outputs."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round6"

REPLAY = r'''
from pathlib import Path
import hashlib, json, zipfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata

# Public leaderboard scores below are source claims, not results of this run.
# Attach the Code outputs in this priority order using Kaggle's Add Input menu.
SOURCES = [
    dict(owner="dennis6886", slug="s6e11-fraud-signal-rank-fusion-four-refinements", reported_public=.95740),
    dict(owner="daoviet", slug="s6e11-on-the-journey-to-your-first-top-100", reported_public=.95740),
    dict(owner="monya1", slug="s6e11-zero-fraud-zones-and-rank-extrapolation", reported_public=.95726),
    dict(owner="goodpjw2008", slug="s6e11-board-model-realmlp-lb-0-95687", reported_public=.95687),
]
# Optional exact path if the mounted source contains multiple submission files.
SOURCE_FILE_OVERRIDE = ""
# Set false for a probability-preserving copy. True keeps exactly the same
# ranking, converts scores to ranks/(N+1), and avoids decimal-rounding ties.
RANK_ENCODE = True
INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working")
OUTPUT.mkdir(exist_ok=True, parents=True)

samples = []
for path in INPUT.rglob("sample_submission.csv"):
    data = pd.read_csv(path)
    if list(data.columns) == ["id", "is_fraud"] and len(data) == 299984 and data.id.is_unique:
        samples.append((path, data))
if not samples:
    raise FileNotFoundError("Add the competition data: playground-series-s6e11")
sample_path, sample = samples[0]
if any(not sample.id.equals(other.id) for _, other in samples[1:]):
    raise ValueError("Several sample submissions disagree on ID order")

def read_prediction(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    if list(frame.columns) != ["id", "is_fraud"] or len(frame) != len(sample):
        raise ValueError("Not a two-column official-size test submission: " + str(path))
    if frame.isna().any().any() or not frame.id.is_unique:
        raise ValueError("Missing values or repeated IDs: " + str(path))
    index = pd.Index(frame.id)
    positions = index.get_indexer(sample.id)
    if np.any(positions < 0):
        raise ValueError("Source ID set differs from the official sample")
    values = frame.is_fraud.to_numpy(dtype="float64")[positions]
    if not np.isfinite(values).all() or not ((0 <= values) & (values <= 1)).all():
        raise ValueError("Source probabilities are invalid")
    return values

all_csv = sorted(INPUT.rglob("*.csv"))
available = []
if SOURCE_FILE_OVERRIDE:
    source_path = Path(SOURCE_FILE_OVERRIDE)
    matches = [s for s in SOURCES if s["slug"] in str(source_path).lower()]
    if not matches:
        raise ValueError("Override must belong to one of the credited public sources")
    source = matches[0]
    values = read_prediction(source_path)
else:
    chosen = None
    for source in SOURCES:
        candidates = []
        for path in all_csv:
            if source["slug"] not in str(path).lower():
                continue
            try:
                values = read_prediction(path)
            except (ValueError, TypeError, pd.errors.ParserError):
                continue
            candidates.append((path, values))
        available.extend(str(p) for p, _ in candidates)
        preferred = [(p, v) for p, v in candidates if p.name == "submission.csv"]
        if len(preferred) == 1:
            chosen = (source, *preferred[0])
        elif len(candidates) == 1:
            chosen = (source, *candidates[0])
        elif candidates:
            print("Available source files:", *[str(p) for p, _ in candidates], sep="\n")
            raise ValueError("Set SOURCE_FILE_OVERRIDE to the desired final submission; do not guess a stage file")
        if chosen is not None:
            break
    if chosen is None:
        raise FileNotFoundError("Add a credited public Notebook's Code outputs. Attach its output files, not only its source text. Refs: " + ", ".join(s["owner"]+"/"+s["slug"] for s in SOURCES))
    source, source_path, values = chosen

original_ranks = rankdata(values)
scores = original_ranks / (len(values)+1) if RANK_ENCODE else values
result = sample.copy()
result.is_fraud = scores
target = OUTPUT / "submission_round6_replay.csv"
result.to_csv(target, index=False, float_format="%.15f", lineterminator="\r\n", encoding="ascii")
check = pd.read_csv(target, float_precision="round_trip")
if not check.id.equals(sample.id) or check.isna().any().any() or len(check) != 299984:
    raise ValueError("Export row/ID/null verification failed")
if not np.array_equal(rankdata(check.is_fraud), original_ranks):
    raise ValueError("Serialization changed ranking. Enable RANK_ENCODE")
digest = hashlib.sha256(target.read_bytes()).hexdigest()
checksum = target.with_suffix(".sha256")
checksum.write_text(digest+"  "+target.name+"\n", encoding="ascii")
metadata = {
    "method": "replay_credited_public_prediction",
    "public_source": "https://www.kaggle.com/code/"+source["owner"]+"/"+source["slug"],
    "source_file": str(source_path),
    "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
    "source_reported_public_score_unverified": source["reported_public"],
    "our_new_kaggle_public_score": None,
    "our_new_cv_score": None,
    "external_predictions_used": True,
    "independently_trained_here": False,
    "source_version_note": "Kaggle attaches a source version. Keep its UI version and this SHA-256 with the experiment; a mutable source title does not verify its score.",
    "rank_encoded_not_calibrated_probability": RANK_ENCODE,
    "rows": len(check), "id_order_matches_sample": True,
    "null_count": 0, "ranking_exactly_preserved": True,
    "csv_sha256": digest, "csv_bytes": target.stat().st_size,
    "automatic_submission_performed": False,
}
record = OUTPUT / "round6_replay_validation.json"
record.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n")
package = OUTPUT / "submission_round6_replay_safe.zip"
with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in (target, checksum, record):
        archive.write(path, path.name)
with zipfile.ZipFile(package) as archive:
    if archive.testzip() is not None or archive.read(target.name) != target.read_bytes():
        raise ValueError("ZIP CRC/content validation failed")
print(json.dumps(metadata, ensure_ascii=False, indent=2))
print("Download and submit:", target)
try:
    from IPython.display import FileLink, display
except ImportError:
    print("Download ZIP:", package)
else:
    display(FileLink(str(target)))
    display(FileLink(str(package)))
'''


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    description = """# S6E11：公开高分输出复现（刷分分支）

此 Notebook 读取明确引用的公开预测，输出可提交 CSV；不把外部结果称为自己训练的模型。
来源声称的 Public 分数仅供选择来源，**本次实际得分须在 Kaggle 提交后确认**。

1. 在 Kaggle 新建 Notebook，上传此文件，加入比赛数据 `playground-series-s6e11`。
2. 在 **Add Input → Code** 加入下面任一公开 Notebook 的输出。优先选择第一项；有一项即可运行。
3. Run All。下载 `submission_round6_replay_safe.zip` 并解压，上传其中 CSV。

公开输入（按优先顺序）：
- `dennis6886/s6e11-fraud-signal-rank-fusion-four-refinements`
- `daoviet/s6e11-on-the-journey-to-your-first-top-100`
- `monya1/s6e11-zero-fraud-zones-and-rank-extrapolation`
- `goodpjw2008/s6e11-board-model-realmlp-lb-0-95687`

如果某源有多个测试 CSV，代码会要求填写 SOURCE_FILE_OVERRIDE，不会猜测哪个阶段分数最高。
只做单调排名编码时排序不变；提升来自选取的外部预测，不来自该编码变换。
未自动提交，不需要填写 API 密钥，也不需要 GPU。保留原作者署名和输入版本信息。
"""
    notebook = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": description.splitlines(keepends=True)},
            {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": REPLAY.splitlines(keepends=True)},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    # IDs are required by nbformat 4.5 and make validation deterministic.
    for cell, identifier in zip(notebook["cells"], ("credited-method", "validate-and-export")):
        cell["id"] = identifier
    path = OUT / "round6_public_replay.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+"\n")
    compile(REPLAY, str(path), "exec")
    try:
        import nbformat
    except ImportError:
        pass
    else:
        nbformat.validate(nbformat.reads(path.read_text(), as_version=4))
    print(path)


if __name__ == "__main__":
    main()
