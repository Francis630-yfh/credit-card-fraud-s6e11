"""Independently audit original Round 9 scalar trials, then package and rebuild."""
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
sys.path[:0] = [str(ROOT / 'src'), '/tmp/fraud-competition-deps']
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit

ROUND = ROOT / 'outputs/round9'
FINAL = ROUND / 'final'
TARGET = ROUND / 'fraud_round9_materials.zip'
PINS = ROOT / 'outputs/round8/public_inputs/board_pins'
INPUTS = {
    'outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission.csv': '5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a',
    'outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission_step_ac.csv': 'f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484',
    'outputs/round7/final/submission_round7_a165.csv': '0b9485dc6402cafd60634334bccd61619e437f40c7f960241abbb3eb11fae0e1',
    'outputs/round7/final/submission_round7_b205.csv': '6562c830442fb046201a42934879c8c9253ab186de264abf138ec16e7a5696de',
    'outputs/round8/final/submission_round8_rate_orth050.csv': '62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c',
    'outputs/round8/public_inputs/board_pins/board_rate_curve.npy': '7d4e1b0375d550af2890b0cd0fcd6a233ce95d2ab487f5f6ec0ee874dc29dbe2',
    'outputs/round8/public_inputs/board_pins/board_direction_ag.npy': '5080a51a5974bf4dacc5f9b3b3ec3d7d2e63db12446b421c640778bc79a21005',
    'data/test.csv': '10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0',
    'data/sample_submission.csv': '13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa',
}
STEMS = ('submission_round9_rate_w100', 'submission_round9_rate_w150')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def ranks(values):
    return pd.Series(values).rank(method='average').to_numpy()


def read_prediction(path, ids):
    frame = pd.read_csv(path, float_precision='round_trip')
    if frame.columns.tolist() != ['id', 'is_fraud']:
        raise ValueError(f'Prediction columns differ: {path}')
    if len(frame) != 299984 or not frame.id.is_unique or not np.array_equal(frame.id.to_numpy(), ids):
        raise ValueError(f'Prediction row IDs/order differ: {path}')
    values = frame.is_fraud.to_numpy(np.float64)
    if not np.isfinite(values).all() or not ((values >= 0) & (values <= 1)).all():
        raise ValueError(f'Prediction null/nonfinite/range error: {path}')
    return values


def audit_final():
    recipe = read_json(FINAL / 'recipe.json')
    if recipe['new_public_score'] is not None or recipe['new_cv_score'] is not None:
        raise ValueError('New candidate Public/CV must remain unknown')
    if recipe['new_model_training'] or recipe['automatic_submission_performed']:
        raise ValueError('Incorrect training/submission claim')
    feedback = read_json(ROUND / 'baseline_feedback.json')
    if (feedback['best']['public_score'] != .95771 or feedback['best']['rank'] != 49
            or feedback['best']['orthogonal_weight'] != .5
            or feedback['secondary']['public_score'] != .95760):
        raise ValueError('Round 9 measured baseline feedback differs')
    if feedback['best']['csv_sha256'] != INPUTS['outputs/round8/final/submission_round8_rate_orth050.csv']:
        raise ValueError('Measured baseline fingerprint differs')
    for name, digest in INPUTS.items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Pinned input changed: {name}')
    for name, digest in recipe['code_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f'Builder/helper code changed: {name}')
    sample = pd.read_csv(ROOT / 'data/sample_submission.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    ids = sample.id.to_numpy()
    if len(ids) != 299984 or not sample.id.is_unique or not np.array_equal(ids, test.id.to_numpy()):
        raise ValueError('Official sample/test IDs differ')
    ag, ac, a, b = [read_prediction(ROOT / name, ids) for name in list(INPUTS)[:4]]
    # Independently spell out all four published regions rather than using the
    # builder's imported zone utility.
    clear = (test[['cvv_retry_count', 'prior_disputes', 'is_new_merchant',
                   'is_foreign_transaction', 'used_vpn', 'ip_country_mismatch',
                   'billing_shipping_mismatch', 'is_ai_generated_scam_attempt']] == 0).all(axis=1)
    risk, velocity = test.merchant_risk_score, test.velocity_score
    zone = ((risk < 13.1) | ((velocity <= 4.1) & (risk <= 20))
            | (clear & (velocity <= 4.1) & (risk <= 33.8))
            | (clear & (velocity <= 6) & (risk <= 25))).to_numpy()
    if int(zone.sum()) != 16730:
        raise ValueError('Independent zone rows differ')
    n = len(ids)
    u = lambda x: (ranks(x) - .5) / n
    lr = lambda x: logit(u(x))
    zr_ranks = lambda x: ranks(u(x) - 2 * zone)
    left, right = lr(ag), lr(ac)
    gap = left - right
    cap = float(np.quantile(np.abs(gap[~zone]), .99))
    clipped_gap = np.maximum(-cap, np.minimum(gap, cap))
    for alpha, reference in ((1.65, a), (2.05, b)):
        if not np.array_equal(zr_ranks(left + alpha * clipped_gap), ranks(reference)):
            raise ValueError(f'Independent measured reference differs: alpha {alpha}')
    curve = np.load(PINS / 'board_rate_curve.npy')
    direction = np.load(PINS / 'board_direction_ag.npy').astype(np.float64)
    if curve.shape != (2, 46) or direction.shape != (n,) or not np.isfinite(direction).all():
        raise ValueError('Pinned curve/direction shape differs')
    q = lr(ac)
    qc = np.maximum(curve[0, 0], np.minimum(q, curve[0, -1]))
    prior = expit(PchipInterpolator(curve[0], curve[1])(qc) + .5 * (q - qc))
    if not np.array_equal(zr_ranks(prior + .5 * direction), ranks(ag)):
        raise ValueError('Independent pinned AG exact reconstruction failed')
    t1 = zr_ranks(prior + direction)
    residual = lr(t1) - lr(a)
    cap_r = float(np.quantile(np.abs(residual[~zone]), .99))
    clipped_residual = np.maximum(-cap_r, np.minimum(residual, cap_r))
    ab = lr(b) - lr(a)
    beta = float(np.dot(clipped_residual[~zone], ab[~zone]) / np.dot(ab[~zone], ab[~zone]))
    if not np.isclose(beta, -1.467080797006498, rtol=0, atol=1e-12):
        raise ValueError(f'Independent projection coefficient differs: {beta}')
    orth = clipped_residual - beta * ab
    measured = read_prediction(ROOT / 'outputs/round8/final/submission_round8_rate_orth050.csv', ids)
    if not np.array_equal(zr_ranks(lr(a) + .5 * orth), ranks(measured)):
        raise ValueError('Original orth direction does not exactly reproduce measured w=.50')
    expected = {
        STEMS[0]: zr_ranks(lr(a) + 1.0 * orth),
        STEMS[1]: zr_ranks(lr(a) + 1.5 * orth),
    }
    records = {Path(entry['validation']['csv']).stem: entry for entry in recipe['candidates']}
    summaries = {}
    for stem in STEMS:
        record = records[stem]
        expected_weight = 1.0 if stem == STEMS[0] else 1.5
        if record['weight'] != expected_weight:
            raise ValueError(f'Candidate scalar weight differs: {stem}')
        if record['new_public_score'] is not None or record['new_cv_score'] is not None:
            raise ValueError(f'Unobserved candidate score asserted: {stem}')
        path = FINAL / (stem + '.csv')
        pred = read_prediction(path, ids)
        mismatch = int(np.count_nonzero(ranks(pred) != expected[stem]))
        if mismatch or not pred[zone].max() < pred[~zone].min():
            raise ValueError(f'Complete weak ordering/zone differs: {stem}')
        content, validation = path.read_bytes(), record['validation']
        content.decode('ascii')
        if content.count(b'\r\n') != n + 1 or content.count(b'\n') != n + 1:
            raise ValueError(f'CSV serialized line count differs: {stem}')
        if sha(path) != validation['csv_sha256'] or len(content) != validation['csv_bytes']:
            raise ValueError(f'CSV fingerprint differs: {stem}')
        sidecar = path.with_suffix('.sha256')
        if sidecar.read_text().split() != [sha(path), path.name]:
            raise ValueError(f'CSV checksum sidecar differs: {stem}')
        archive_path = path.with_suffix('.zip')
        if sha(archive_path) != validation['zip_sha256']:
            raise ValueError(f'ZIP fingerprint differs: {stem}')
        with zipfile.ZipFile(archive_path) as archive:
            if archive.testzip() is not None or archive.namelist() != [path.name, sidecar.name]:
                raise ValueError(f'ZIP CRC or file list differs: {stem}')
            if archive.read(path.name) != content or archive.read(sidecar.name) != sidecar.read_bytes():
                raise ValueError(f'ZIP decompressed bytes differ: {stem}')
        observed_rank, measured_rank = ranks(pred), ranks(measured)
        displacement = observed_rank - measured_rank
        top = measured_rank > n * .99
        new_top = observed_rank > n * .99
        geometric_change = {
            'mean_absolute_places': float(np.abs(displacement).mean()),
            'p99_absolute_places': float(np.quantile(np.abs(displacement), .99)),
            'max_absolute_places': float(np.abs(displacement).max()),
            'top1pct_mean_absolute_places': float(np.abs(displacement[top]).mean()),
            'top1pct_entered_rows': int(np.count_nonzero(new_top & ~top)),
            'top1pct_exited_rows': int(np.count_nonzero(top & ~new_top)),
            'not_a_score_forecast': True,
        }
        summaries[stem] = {
            'weight': expected_weight,
            'rows': n, 'csv_bytes': len(content), 'csv_sha256': sha(path),
            'zip_bytes': archive_path.stat().st_size, 'zip_sha256': sha(archive_path),
            'formula_complete_rank_and_tie_mismatch_rows': mismatch,
            'geometric_change_vs_measured_w050': geometric_change,
            'new_public_score': None, 'new_cv_score': None,
        }
    audit = {
        'passed': True, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'independent_rank_implementation': 'pandas.Series.rank versus scipy.stats.rankdata in builder',
        'independent_explicit_zone_mask': True, 'zone_rows': int(zone.sum()),
        'reference_checks': {'AG_rate_t050': 0, 'A_alpha165': 0, 'B_alpha205': 0,
                             'measured_round8_w050': 0},
        'amplification_uses_original_unranked_orth': True,
        'main_residual_clip_cap': cap_r, 'independent_beta': beta,
        'candidates': summaries, 'csv_rows_ids_finite_bounds_ascii_crlf_verified': True,
        'zip_crc_decompressed_bytes_and_sha256_verified': True,
        'baseline_user_report': feedback, 'new_public_score': None, 'new_cv_score': None,
        'automatic_submission_performed': False,
    }
    return audit, summaries


def has_blob(obj):
    if isinstance(obj, dict):
        return 'blob' in obj or any(has_blob(v) for v in obj.values())
    return isinstance(obj, list) and any(has_blob(v) for v in obj)


def package_files():
    names = [
        'README_ROUND9.md', 'scripts/build_round9.py', 'scripts/package_round9.py',
        'scripts/build_round8.py',
        'src/fraud_public_v6.py', 'src/fraud_rank_v6.py',
        'outputs/round6/rank_experiments/kabartay_LICENSE',
        'outputs/round9/baseline_feedback.json', 'outputs/round9/final/recipe.json',
        'outputs/round9/final/validation.json',
        'outputs/round9/independent_audit.json',
        'outputs/round9/references/leaderboard_snapshot.json',
        'outputs/round9/references/leaderboard_notes.json',
        'outputs/round9/diagnostics/weight_sensitivity.json',
        'outputs/round8/references/research/round8_public_method_notes.json',
        'outputs/round8/diagnostics/board_model_audit.json',
        'outputs/round8/public_inputs/board_pins/SHA256SUMS',
        'outputs/round8/public_inputs/board_pins/download_manifest.json',
    ]
    names.extend(name for name in INPUTS if not name.startswith('data/'))
    for stem in STEMS:
        names.extend('outputs/round9/final/' + stem + suffix
                     for suffix in ('.csv', '.zip', '.sha256', '.validation.json'))
    paths = [ROOT / name for name in names]
    for path in paths:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f'Missing/unsafe whitelist file: {path}')
        if path.suffix == '.json' and has_blob(read_json(path)):
            raise ValueError(f'Upstream source blob must not be distributed: {path}')
    return paths


def write_archive(path, files):
    manifest = {item.relative_to(ROOT).as_posix(): sha(item) for item in sorted(files)}
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for item in sorted(files):
            archive.write(item, item.relative_to(ROOT).as_posix())
        archive.writestr('SHA256_MANIFEST.json', json.dumps(manifest, indent=2) + '\n')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != set(manifest) | {'SHA256_MANIFEST.json'}:
            raise ValueError('Materials ZIP CRC/whitelist differs')
        for name, digest in manifest.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != digest:
                raise ValueError(f'Materials entry SHA differs: {name}')


def offline_rebuild(path, summaries):
    with tempfile.TemporaryDirectory(prefix='round9_package_rebuild_', dir='/tmp') as directory:
        checkout = Path(directory)
        with zipfile.ZipFile(path) as archive:
            if any(Path(name).is_absolute() or '..' in Path(name).parts for name in archive.namelist()):
                raise ValueError('Unsafe archive path')
            archive.extractall(checkout)
        data = checkout / 'data'
        data.mkdir()
        for name in ('test.csv', 'sample_submission.csv'):
            (data / name).symlink_to(ROOT / 'data' / name)
        if list(checkout.rglob('*.ipynb')) or list(checkout.rglob('*.extracted.py')):
            raise ValueError('Upstream source unexpectedly present')
        process = subprocess.run([sys.executable, 'scripts/build_round9.py'], cwd=checkout,
                                 capture_output=True, text=True, timeout=180)
        if process.returncode:
            raise RuntimeError('Offline rebuild failed:\n' + process.stdout[-2000:] + process.stderr[-4000:])
        reproduced = {}
        for stem in STEMS:
            digest = sha(checkout / 'outputs/round9/final' / (stem + '.csv'))
            if digest != summaries[stem]['csv_sha256']:
                raise ValueError(f'Offline rebuilt CSV bytes differ: {stem}')
            reproduced[stem + '.csv'] = digest
        return {
            'passed': True, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'actual_zip_extracted_and_rebuilt': True, 'exit_code': 0,
            'command': 'python scripts/build_round9.py',
            'official_data_supplied_by_symlink': ['data/test.csv', 'data/sample_submission.csv'],
            'exact_reproduced_csv_sha256': reproduced,
            'upstream_source_models_or_large_prediction_banks_present': False,
            'new_public_score': None, 'new_cv_score': None, 'automatic_submission_performed': False,
            'final_archive_difference': 'Only generated rebuild audit and its SHA manifest entry are added after rebuild. Code and numerical inputs remain identical.',
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    audit, summaries = audit_final()
    if args.check:
        print(json.dumps(audit, indent=2))
        return
    (ROUND / 'independent_audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    files = package_files()
    pending = TARGET.with_suffix('.pending.zip')
    write_archive(pending, files)
    rebuilt = offline_rebuild(pending, summaries)
    rebuild_path = ROUND / 'package_rebuild_validation.json'
    rebuild_path.write_text(json.dumps(rebuilt, indent=2, allow_nan=False) + '\n')
    files.append(rebuild_path)
    write_archive(pending, files)
    pending.replace(TARGET)
    report = {
        'passed': True, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'archive': str(TARGET), 'bytes': TARGET.stat().st_size, 'sha256': sha(TARGET),
        'files': len(files), 'whitelist_only': True, 'zip_crc_passed': True,
        'all_entry_sha256_verified': True, 'offline_rebuild_exact': True,
        'raw_competition_data_models_large_bank_or_upstream_source_included': False,
        'third_party_numeric_predictions_included': True, 'candidates': summaries,
        'new_public_score': None, 'new_cv_score': None, 'automatic_submission_performed': False,
    }
    (ROUND / 'package_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    (ROUND / 'fraud_round9_materials.sha256').write_text(f'{sha(TARGET)}  {TARGET.name}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
