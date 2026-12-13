"""Small fixed-weight prediction and submission helpers; no automatic submission."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def validate_vector(scores, length):
    scores = np.asarray(scores, dtype="float64")
    if scores.shape != (length,) or length == 0 or not np.isfinite(scores).all():
        raise ValueError(f"Expected {length} finite scores in a one-dimensional vector")
    return scores


def _ids(sample_ids):
    ids = pd.Index(sample_ids)
    if len(ids) == 0 or not ids.is_unique or ids.isna().any():
        raise ValueError("Sample IDs must be nonempty, unique and non-null")
    return ids


def align_csv_predictions(path, sample_ids, prediction_column="is_fraud", id_column="id"):
    """Strict unique/exact ID set; return finite predictions in sample order."""
    ids = _ids(sample_ids)
    frame = pd.read_csv(path, float_precision="round_trip")
    actual = _ids(frame[id_column])
    if len(actual) != len(ids) or not actual.difference(ids).empty or not ids.difference(actual).empty:
        raise ValueError("CSV IDs differ from the exact sample ID set")
    return validate_vector(frame.set_index(id_column).loc[ids, prediction_column], len(ids))


def fractional_ranks(scores):
    """Average ties, preserving their equality; strictly inside (0, 1)."""
    scores = validate_vector(scores, len(scores))
    return rankdata(scores, method="average") / (len(scores) + 1)


def weighted_blend(predictions, weights, space="rank"):
    """Raw weighted score in the chosen space; explicit negative weights allowed.

    Weights are used exactly as supplied, without normalization. Logit-rank
    returns weighted rank logits; export's default rank encoding handles them.
    """
    if len(predictions) == 0:
        raise ValueError("At least one prediction vector required")
    vectors = [validate_vector(p, len(predictions[0])) for p in predictions]
    weights = validate_vector(weights, len(vectors))
    if space == "rank":
        vectors = [fractional_ranks(p) for p in vectors]
    elif space in ("logit_rank", "logit-rank"):
        ranks = [fractional_ranks(p) for p in vectors]
        vectors = [np.log(r) - np.log1p(-r) for r in ranks]
    elif space in ("probability", "prob"):
        if any(not ((p >= 0) & (p <= 1)).all() for p in vectors):
            raise ValueError("Probability-space inputs must lie in [0, 1]")
    else:
        raise ValueError("space must be rank, logit_rank or probability")
    return validate_vector(np.einsum("i,ij->j", weights, np.asarray(vectors)), len(vectors[0]))


def export_submission(sample_ids, scores, out_csv, rank_encode=True):
    """Export ASCII/CRLF/15 decimals, verify complete weak ordering, then ZIP.

    The returned dictionary is also saved as <stem>.validation.json. Rank
    encoding changes calibration while preserving all pairwise ranks and ties.
    """
    ids = _ids(sample_ids)
    scores = validate_vector(scores, len(ids))
    probabilities = fractional_ranks(scores) if rank_encode else scores.copy()
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Probabilities must be in [0, 1]; use rank_encode=True for arbitrary scores")
    rounded = np.asarray([float(f"{p:.15f}") for p in probabilities])
    ranks = rankdata(scores, method="average")
    if not np.array_equal(ranks, rankdata(rounded, method="average")):
        raise ValueError("15-decimal export changes ordering/ties; use rank_encode=True")
    out_csv = Path(out_csv).resolve()
    out_csv.name.encode("ascii")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "is_fraud": probabilities}).to_csv(
        out_csv, index=False, float_format="%.15f", encoding="ascii", lineterminator="\r\n")
    data = out_csv.read_bytes()
    data.decode("ascii")
    check = pd.read_csv(out_csv, float_precision="round_trip")
    parsed = validate_vector(check.is_fraud, len(ids))
    if check.columns.tolist() != ["id", "is_fraud"] or not np.array_equal(check.id, ids):
        raise ValueError("Serialized submission IDs/columns differ from sample order")
    if not ((parsed >= 0) & (parsed <= 1)).all() or not np.array_equal(parsed, rounded):
        raise ValueError("Serialized probabilities differ from the declared decimal values")
    if not np.array_equal(ranks, rankdata(parsed, method="average")):
        raise ValueError("Serialized ordering/ties changed; use rank_encode=True")
    if data.count(b"\r\n") != len(ids) + 1 or data.count(b"\n") != len(ids) + 1:
        raise ValueError("CSV does not contain exactly one CRLF line per row")
    sha = hashlib.sha256(data).hexdigest()
    sha_path, zip_path = out_csv.with_suffix(".sha256"), out_csv.with_suffix(".zip")
    sha_bytes = f"{sha}  {out_csv.name}\r\n".encode("ascii")
    sha_path.write_bytes(sha_bytes)
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, content in ((out_csv.name, data), (sha_path.name, sha_bytes)):
            archive.writestr(zipfile.ZipInfo(name), content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None or archive.namelist() != [out_csv.name, sha_path.name]:
            raise ValueError("ZIP CRC or contents verification failed")
        if archive.read(out_csv.name) != data or archive.read(sha_path.name) != sha_bytes:
            raise ValueError("ZIP decompressed bytes differ from validated originals")
    result = {"passed": True, "rows": len(ids), "rank_encoded": bool(rank_encode),
              "id_order_exact": True, "ordering_and_ties_exact": True, "nulls": 0,
              "probabilities_in_0_1": True, "encoding": "ASCII", "newlines": "CRLF",
              "decimal_places": 15, "csv": str(out_csv), "csv_bytes": len(data), "csv_sha256": sha,
              "sha_file": str(sha_path), "zip": str(zip_path), "zip_bytes": zip_path.stat().st_size,
              "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
              "zip_crc_passed": True, "zip_decompressed_bytes_exact": True}
    out_csv.with_suffix(".validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
