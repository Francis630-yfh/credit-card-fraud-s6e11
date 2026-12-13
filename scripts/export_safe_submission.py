"""Export and verify a plain-decimal CSV without substituting any missing values."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    import numpy as np
    import pandas as pd
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    output = ROOT / "outputs/round3"
    source = output / "submission_round3.csv"
    target = output / "submission_round3_safe.csv"
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    original = pd.read_csv(source, float_precision="round_trip")
    assert list(original) == list(sample) == ["id", "is_fraud"]
    pd.testing.assert_series_equal(original.id, sample.id)
    probabilities = original.is_fraud.to_numpy()
    assert original.notna().all().all() and original.id.is_unique
    assert np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()
    # Rebuild each row from the official sample ID list. No fillna or fallback
    # probabilities are used: any missing/invalid prediction stops the export.
    with target.open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\r\n")
        writer.writerow(["id", "is_fraud"])
        writer.writerows((str(int(identifier)), f"{probability:.15f}")
                         for identifier, probability in zip(sample.id, probabilities, strict=True))
    raw = target.read_bytes()
    assert raw.isascii() and not raw.startswith(b"\xef\xbb\xbf")
    assert b"nan" not in raw.lower() and b"null" not in raw.lower() and b"inf" not in raw.lower()
    lines = raw.splitlines()
    assert lines[0] == b"id,is_fraud" and len(lines) == len(sample) + 1
    assert all(re.fullmatch(rb"[0-9]+,[01]\.[0-9]{15}", line) for line in lines[1:])
    restored = pd.read_csv(target, float_precision="round_trip")
    pd.testing.assert_series_equal(restored.id, sample.id)
    assert restored.notna().all().all() and restored.is_fraud.between(0, 1).all()
    rounded = restored.is_fraud.to_numpy()
    max_difference = float(np.max(np.abs(rounded - probabilities)))
    assert max_difference < 1e-14
    rank_changes = int(np.count_nonzero(rankdata(rounded) != rankdata(probabilities)))
    oof = pd.read_csv(output / "oof_round3.csv", float_precision="round_trip")
    oof_formatted = np.asarray([float(f"{value:.15f}") for value in oof.y_pred])
    auc_original = float(roc_auc_score(oof.y_true, oof.y_pred))
    auc_formatted = float(roc_auc_score(oof.y_true, oof_formatted))
    record = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "output": str(target), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
              "rows": len(restored), "columns": list(restored), "exact_sample_id_order": True,
              "null_values": 0, "encoding": "ASCII", "line_ending": "CRLF",
              "decimal_places": 15, "scientific_notation_rows": 0,
              "maximum_probability_change": max_difference, "test_rank_changes": rank_changes,
              "oof_auc_before_formatting": auc_original, "oof_auc_after_formatting": auc_formatted,
              "note": "Compatibility export only; original file also has no local nulls. Remote rejection cause remains unconfirmed until uploaded filename/bytes are checked."}
    (output / "safe_submission_validation.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
