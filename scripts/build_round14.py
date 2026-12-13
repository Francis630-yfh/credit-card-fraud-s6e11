"""Two fixed extensions after the user-scored 2.00 residual; never submit."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/tmp/fraud-competition-deps']
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions, export_submission

INPUTS = {
    'sample': ('data/sample_submission.csv', '13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa'),
    'anchor': ('outputs/round10/public_inputs/areebbb_v34/n32_exact.csv', '0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7'),
    's032': ('outputs/round10/final/submission_round10_middle_s032.csv', '7e8dd5675c0e398bc7b4d1a05cd5626051b9e11dac6744493cb644be512fd985'),
    's064': ('outputs/round10/final/submission_round10_middle_s064.csv', '47ea0c1ef6529ae392e9232d108617e13f6b29d8ebc6bc1326544cc18a572acf'),
    'rate050': ('outputs/round8/final/submission_round8_rate_orth050.csv', '62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c'),
    'rate100': ('outputs/round9/final/submission_round9_rate_w100.csv', '639531e0696e3b79e4a78ad71d7a0b6e4378a15dd7d04fc3841307de62f1c1f4'),
    'measured050': ('outputs/round11/final/submission_round11_rate_residual050.csv', '0f06883261f237100e7c68adbd0c1f7728de846af38693c28f0b204a99e5961a'),
    'measured200': ('outputs/round13/final/submission_round13_rate_residual200.csv', 'e0281f5e9eb200723e905125a4f621655f773c5ac3c57ec3abf10f1c2f239ee4'),
}
WEIGHTS = {'submission_round14_rate_residual300': 3.00,
           'submission_round14_rate_residual400': 4.00}
EXPORTER_SHA256 = '6828e249f803faea05824f1e6ab083b3c0033817f0002961a6b1a91c2942fdb5'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def u(values):
    return (rankdata(values, method='average') - .5) / len(values)


def geometry(prediction, baseline):
    new, old = rankdata(prediction), rankdata(baseline)
    delta = np.abs(new - old)
    return {'changed_rows': int(np.count_nonzero(delta)),
            'mean_absolute_places': float(delta.mean()),
            'p99_absolute_places': float(np.quantile(delta, .99)),
            'max_absolute_places': float(delta.max()),
            'top1pct_mean_absolute_places': float(delta[old > len(old) * .99].mean()),
            'top5pct_mean_absolute_places': float(delta[old > len(old) * .95].mean())}


def main():
    exporter = ROOT / 'src/fraud_public_v6.py'
    if sha(exporter) != EXPORTER_SHA256:
        raise ValueError('Frozen submission exporter differs')
    paths = {key: ROOT / relative for key, (relative, _) in INPUTS.items()}
    for key, (_, expected) in INPUTS.items():
        if sha(paths[key]) != expected:
            raise ValueError(f'Pinned numerical input differs: {key}')
    sample = pd.read_csv(paths['sample'])
    if sample.columns.tolist() != ['id', 'is_fraud'] or len(sample) != 299984 or not sample.id.is_unique:
        raise ValueError('Official sample differs')
    scores = {key: align_csv_predictions(path, sample.id)
              for key, path in paths.items() if key != 'sample'}
    anchor, base, measured = scores['anchor'], scores['s032'], scores['measured200']
    frozen = anchor <= .105
    active = ~frozen
    if frozen.sum() != 31498 or active.sum() != 268486:
        raise ValueError('Frozen prefix differs')
    base_l = logit(u(base[active]))
    plateau = logit(u(scores['s064'][active])) - base_l
    step = logit(u(scores['rate100'][active])) - logit(u(scores['rate050'][active]))
    cap = float(np.quantile(np.abs(step), .985))
    clipped = np.clip(step, -cap, cap)
    denominator = float(plateau @ plateau)
    if denominator <= 0:
        raise ValueError('Platform direction is degenerate')
    beta = float((clipped @ plateau) / denominator)
    residual = clipped - beta * plateau

    def prediction(weight):
        result = base.copy()
        result[active] = (rankdata(base_l + weight * residual) - .5 + int(frozen.sum())) / len(sample)
        if not np.array_equal(rankdata(result)[frozen], rankdata(anchor)[frozen]):
            raise ValueError('Frozen complete ordering differs')
        if result[frozen].max() >= result[active].min():
            raise ValueError('Frozen prefix crosses active region')
        return result

    def check_replay(weight, key):
        replay = prediction(weight)
        mismatch = int(np.count_nonzero(rankdata(replay) != rankdata(scores[key])))
        content = pd.DataFrame({'id': sample.id,
            'is_fraud': rankdata(replay) / (len(sample) + 1)}).to_csv(
                index=False, float_format='%.15f', lineterminator='\r\n').encode('ascii')
        digest = hashlib.sha256(content).hexdigest()
        if mismatch or digest != INPUTS[key][1] or content != paths[key].read_bytes():
            raise ValueError(f'Scored {weight:.2f} reference does not replay exactly')
        return {'complete_rank_mismatch_rows': mismatch, 'csv_bytes_sha256': digest,
                'csv_bytes_exact': True}

    replay050 = check_replay(.50, 'measured050')
    replay200 = check_replay(2.00, 'measured200')
    out = ROOT / 'outputs/round14/final'
    out.mkdir(parents=True, exist_ok=True)
    result = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'two_fixed_weights_on_user_scored_residual_direction',
        'user_measured_baseline': {'file': INPUTS['measured200'][0], 'weight': 2.00,
            'public_score': .95807, 'previous150_public_score': .95805,
            'previous100_public_score': .95803, 'previous075_public_score': .95802,
            'previous050_public_score': .95801, 'agreement035_public_score': .95799,
            'previous_s032_s064_public_score': .95799,
            'date_asia_shanghai': '2026-11-30', 'source': 'user report',
            'precision': 'five-decimal display', 'rank_at_user_report': None,
            'score_interpretation': 'User shorthand 150:805,200:807 interpreted in existing .958xx context'},
        'input_sha256': {relative: expected for relative, expected in INPUTS.values()},
        'code_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in (Path(__file__), exporter)},
        'measured050_replay': replay050,
        'measured200_replay': replay200,
        'frozen_prefix': {'threshold': .105, 'rows': int(frozen.sum()),
            'membership_and_complete_order_preserved': True},
        'parameters': {'clip_quantile': .985, 'cap': cap, 'projection_beta': beta,
            'base': 'Original submitted s032; total residual weight, not cumulative reranking',
            'step': 'logit(U(rate100[active]))-logit(U(rate050[active]))',
            'platform': 'logit(U(s064[active]))-logit(U(s032[active]))',
            'residual': 'clip(step,-cap,cap)-beta*platform',
            'raw': 'logit(U(s032[active]))+weight*residual',
            'weights': list(WEIGHTS.values()),
            'residual_dot_platform_before_reranking': float(residual @ plateau)},
        'selection_note': 'Fixed 3.00 and 4.00 follow-up after user-scored 1.50=.95805 and 2.00=.95807. Public-guided tuning, no full-chain OOF, no claim of expected score improvement.',
        'external_predictions_used': True, 'training_labels_read_during_build': False,
        'new_base_model_training_performed': False, 'automatic_submission_performed': False,
        'new_public_score': None, 'new_cv_score': None, 'candidates': [],
    }
    for stem, weight in WEIGHTS.items():
        pred = prediction(weight)
        validation = export_submission(sample.id, pred, out / (stem + '.csv'), rank_encode=True)
        result['candidates'].append({'name': stem, 'weight': weight,
            'new_public_score': None, 'new_cv_score': None, 'frozen_rank_mismatch_rows': 0,
            'rank_changes_vs_measured200': geometry(pred, measured), 'validation': validation})
        print(json.dumps({'candidate': stem, 'rows': validation['rows'],
            'csv_sha256': validation['csv_sha256'], 'zip': validation['zip']}, allow_nan=False), flush=True)
    (out / 'recipe.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (out / 'validation.json').write_text(json.dumps({'passed': True,
        'measured050_replay': result['measured050_replay'],
        'measured200_replay': result['measured200_replay'],
        'candidates': {v['name']: v['validation'] for v in result['candidates']},
        'new_public_score': None, 'new_cv_score': None}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
