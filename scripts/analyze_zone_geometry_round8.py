"""Exploratory cross-fitted support-envelope diagnostics; not AG-chain CV."""
from pathlib import Path
import sys, json, hashlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/tmp/fraud-competition-deps']
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from fraud_rank_v6 import ZONES, ZERO_FLAGS


def zone_mask(frame):
    risk = frame.merchant_risk_score.to_numpy()
    return np.logical_or.reduce([z.base(frame) & ((risk < z.published) if z.strict else (risk <= z.published)) for z in ZONES])


def envelope(fit, y, query, clear_only, risk_margin, velocity_margin):
    fit_clear = (fit[list(ZERO_FLAGS)] == 0).all(axis=1).to_numpy()
    query_clear = (query[list(ZERO_FLAGS)] == 0).all(axis=1).to_numpy()
    positive = (y == 1) & (fit_clear if clear_only else True)
    velocity = fit.velocity_score.to_numpy()[positive]
    risk = fit.merchant_risk_score.to_numpy()[positive]
    order = np.argsort(velocity)
    velocity, floors = velocity[order], np.minimum.accumulate(risk[order])
    index = np.searchsorted(velocity, query.velocity_score.to_numpy() + velocity_margin, side='right') - 1
    # Do not extrapolate an unobserved low-velocity part of the support.
    floor = np.full(len(query), -np.inf)
    seen = index >= 0
    floor[seen] = floors[index[seen]] - risk_margin
    mask = query.merchant_risk_score.to_numpy() < floor
    if clear_only:
        mask &= query_clear
    return mask


def main():
    out = ROOT / 'outputs/round8/diagnostics/zone_geometry'
    out.mkdir(parents=True, exist_ok=True)
    plan = [(clear, risk, velocity) for clear in (True, False) for risk, velocity in ((1., .5), (2., 1.))]
    (out / 'plan.json').write_text(json.dumps({
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'fixed_candidates': plan,
        'selection_note': 'Exploratory reuse of existing development labels and OOF, after earlier rounds; not independent validation. Candidate envelope edges fit only other folds.',
        'method': 'Monotone lower-left positive support envelope in merchant risk / velocity, with fixed inward margins; union with published four zones.',
        'new_cv_for_ag_chain': None,
    }, indent=2) + '\n')
    train = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    old = pd.read_csv(ROOT / 'outputs/round4/oof_round4.csv')
    folds = np.load(ROOT / 'outputs/round6/public_inputs/neural_pool/amanatar_q17/folds.npy')
    q17 = np.load(ROOT / 'outputs/round6/public_inputs/neural_pool/amanatar_q17/oof_anchor_095370.npy')
    q17_y = np.load(ROOT / 'outputs/round6/public_inputs/neural_pool/amanatar_q17/y_train.npy')
    q17_ids = np.load(ROOT / 'outputs/round6/public_inputs/neural_pool/amanatar_q17/train_ids.npy')
    y = train.is_fraud.to_numpy(dtype=int)
    assert np.array_equal(train.id, old.id) and np.array_equal(train.id, q17_ids)
    assert np.array_equal(y, old.y_true) and np.array_equal(y, q17_y) and np.array_equal(old.fold, folds)
    published, published_test = zone_mask(train), zone_mask(test)
    streams = {'own_round4': old.y_pred.to_numpy(), 'public_q17': q17}

    def metrics(prediction, mask):
        score = rankdata(prediction)
        score[mask] -= len(score) + 1
        return float(roc_auc_score(y, score)), [float(roc_auc_score(y[folds == k], score[folds == k])) for k in range(5)]

    base = {name: metrics(p, published) for name, p in streams.items()}
    records = []
    for clear, rm, vm in plan:
        mask = published.copy()
        for k in range(5):
            fit, val = folds != k, folds == k
            mask[val] |= envelope(train.loc[fit], y[fit], train.loc[val], clear, rm, vm)
        full_mask = published_test | envelope(train, y, test, clear, rm, vm)
        name = f"{'clear' if clear else 'all'}_r{rm:g}_v{vm:g}"
        np.save(out / (name + '_test_mask.npy'), full_mask)
        np.save(out / (name + '_oof_mask.npy'), mask)
        record = {'name': name, 'clear_only': clear, 'risk_margin': rm, 'velocity_margin': vm,
                  'extra_oof_rows': int(np.count_nonzero(mask & ~published)),
                  'extra_oof_frauds': int(y[mask & ~published].sum()),
                  'extra_test_rows': int(np.count_nonzero(full_mask & ~published_test)),
                  'extra_oof_frauds_per_fold': [int(y[(folds == k) & mask & ~published].sum()) for k in range(5)],
                  'test_mask_sha256': hashlib.sha256((out / (name + '_test_mask.npy')).read_bytes()).hexdigest(),
                  'metrics': {}}
        for stream, p in streams.items():
            auc, fold_auc = metrics(p, mask)
            record['metrics'][stream] = {'diagnostic_auc': auc, 'delta_vs_published_zones': auc - base[stream][0],
                'fold_delta_vs_published_zones': [a - b for a, b in zip(fold_auc, base[stream][1])]}
        records.append(record)
    result = {'published_rows': int(published.sum()), 'published_frauds': int(y[published].sum()),
              'published_test_rows': int(published_test.sum()), 'baseline_diagnostic_metrics': base,
              'candidates': records, 'full_ag_chain_cv_available': False, 'new_public_score': None,
              'limitations': 'No training predictions exist for full AG/AC continuation; these reused-development OOF diagnostics only test the rule shape on older paired streams. All full-data test envelopes remain unscored.'}
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for record in records:
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
