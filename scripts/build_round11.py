"""Two fixed non-platform trials; frozen-prefix inference only, never submit."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/tmp/fraud-competition-deps']
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions, export_submission

CALIBRATION_HELPER_SHA256 = '2995496c97fc09d620078d8e95b97814ad450a0c15b7ba17e6875c34c6dd168c'
CALIBRATION_MODEL_SHA256 = '087aa4135d33e006a531b13db4ce716755f27940c31a2b89a26f42b888ca66c4'
INPUTS = {
    'sample': ('data/sample_submission.csv', '13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa'),
    'anchor': ('outputs/round10/public_inputs/areebbb_v34/n32_exact.csv', '0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7'),
    'old94': ('outputs/round10/public_inputs/areebbb_v34/n30_lm20.csv', 'a932bed25f58a7f39c769f57a922ee56e3bdee30d4bf190bae7528ea46492cbd'),
    's032': ('outputs/round10/final/submission_round10_middle_s032.csv', '7e8dd5675c0e398bc7b4d1a05cd5626051b9e11dac6744493cb644be512fd985'),
    's064': ('outputs/round10/final/submission_round10_middle_s064.csv', '47ea0c1ef6529ae392e9232d108617e13f6b29d8ebc6bc1326544cc18a572acf'),
    'rate050': ('outputs/round8/final/submission_round8_rate_orth050.csv', '62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c'),
    'rate100': ('outputs/round9/final/submission_round9_rate_w100.csv', '639531e0696e3b79e4a78ad71d7a0b6e4378a15dd7d04fc3841307de62f1c1f4'),
    'agreement_ref': ('outputs/round11/public_inputs/areebbb_v34/n34_agree_middle.csv', 'c3be293ccc7e6ba894c4be62b7b023978655d08b251e049b198a43d2428cc013'),
    'xgb_test': ('outputs/round11/public_inputs/cartoonistbeard_v9/preds.npy', '3d96b67c011f5c9fbc6a199c63d58a7c613e5f79235d236a4e63949abdeecfc5'),
    'lm_test': ('outputs/round11/calibration/lm_test_prob.npy', '7b4dea5ccb786f3f9aa82cf4ddc3238798e52c7f7f3d236ee860d35c39367155'),
}
STEMS = ('submission_round11_agreement035', 'submission_round11_rate_residual050')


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
    helper = ROOT / 'src/fraud_calibration_v11.py'
    model_path = ROOT / 'outputs/round11/calibration/isotonic_models.json'
    if sha(helper) != CALIBRATION_HELPER_SHA256 or sha(model_path) != CALIBRATION_MODEL_SHA256:
        raise ValueError('Frozen calibration implementation/model differs')
    exporter = ROOT / 'src/fraud_public_v6.py'
    if sha(exporter) != '6828e249f803faea05824f1e6ab083b3c0033817f0002961a6b1a91c2942fdb5':
        raise ValueError('Frozen submission exporter differs')
    from fraud_calibration_v11 import predict_component_meta, agreement_rank_prediction
    paths = {key: ROOT / relative for key, (relative, _) in INPUTS.items()}
    for key, (_, expected) in INPUTS.items():
        if sha(paths[key]) != expected:
            raise ValueError(f'Pinned numerical input differs: {key}')
    sample = pd.read_csv(paths['sample'])
    if len(sample) != 299984 or not sample.id.is_unique:
        raise ValueError('Official sample differs')
    csv_keys = ('anchor', 'old94', 's032', 's064', 'rate050', 'rate100', 'agreement_ref')
    scores = {key: align_csv_predictions(paths[key], sample.id) for key in csv_keys}
    anchor, baseline = scores['anchor'], scores['s032']
    frozen = anchor <= .105
    active = ~frozen
    if int(frozen.sum()) != 31498:
        raise ValueError('Frozen prefix count differs')
    base_ranks = rankdata(baseline)
    if not np.array_equal(base_ranks[frozen], rankdata(anchor)[frozen]):
        raise ValueError('Measured baseline frozen prefix differs')
    model = json.loads(model_path.read_text())
    xgb = np.load(paths['xgb_test'], allow_pickle=False)
    lm = np.load(paths['lm_test'], allow_pickle=False)
    if xgb.dtype != np.float32 or lm.dtype != np.float64:
        raise ValueError('Frozen XGB/LM jitter precision differs')
    meta = predict_component_meta(model, xgb, lm)
    replay, replay_info = agreement_rank_prediction(anchor, scores['old94'], meta, extra=.19)
    replay_mismatch = int(np.count_nonzero(rankdata(replay) != rankdata(scores['agreement_ref'])))
    if replay_mismatch:
        raise ValueError(f'Source agreement reference differs: {replay_mismatch} ranks')
    agreement, agreement_info = agreement_rank_prediction(anchor, scores['old94'], meta, extra=.35)

    # Reuse a previously successful increment, not the entire weaker old ranker.
    base_l = logit(u(baseline[active]))
    plateau = logit(u(scores['s064'][active])) - base_l
    step = logit(u(scores['rate100'][active])) - logit(u(scores['rate050'][active]))
    cap = float(np.quantile(np.abs(step), .985))
    clipped = np.clip(step, -cap, cap)
    denominator = float(plateau @ plateau)
    if denominator <= 0:
        raise ValueError('Plateau tangent is identical')
    beta = float((clipped @ plateau) / denominator)
    residual = clipped - beta * plateau
    rate = baseline.copy()
    rate[active] = (rankdata(base_l + .50 * residual) - .5 + int(frozen.sum())) / len(sample)

    out = ROOT / 'outputs/round11/final'
    out.mkdir(parents=True, exist_ok=True)
    result = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'two_fixed_conditional_agreement_and_prior_successful_increment_trials',
        'user_measured_baseline': {'s032_public': .95799, 's064_public': .95799,
                                   'date_asia_shanghai': '2026-11-30', 'precision': 'five-decimal display'},
        'source_agreement_reference': {'author': 'areebbb', 'version': 34, 'run_id': 375927806,
            'extra_strength': .19, 'public_score': None, 'rank_mismatch_rows': replay_mismatch,
            'url': 'https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375927806',
            'note': 'Published unscored probe used to check formula, not a claimed scored winner.'},
        'component_provenance': {'xgb': 'cartoonistbeard/ps6e11-eda-xgb-blend-do-not-copy, public run375151627; numerical file pinned',
            'lm34': 'monya1/s6e11-34m-lm-oof-pack; numerical file and fitted model provenance retained',
            'calibration': 'Five source-matched isotonic calibration models; JSON interpolation replay, no training during this build.'},
        'input_sha256': {relative: expected for relative, expected in INPUTS.values()},
        'code_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in (Path(__file__), helper, exporter)},
        'calibration_model': {'path': model_path.relative_to(ROOT).as_posix(), 'sha256': CALIBRATION_MODEL_SHA256},
        'frozen_prefix': {'reference_threshold': .105, 'rows': int(frozen.sum()),
                          'membership_and_complete_order_preserved': True},
        'agreement_parameters': {'extra_strength': .35, 'source_replay_extra': .19,
                                  'reference_diagnostic': replay_info, 'candidate_diagnostic': agreement_info},
        'rate_parameters': {'fixed_weight': .50, 'clip_quantile': .985, 'cap': cap,
            'projection_beta': beta, 'base': 'Submitted s032',
            'step': 'logit(U(rate100[active]))-logit(U(rate050[active]))',
            'plateau': 'logit(U(s064[active]))-logit(U(s032[active]))',
            'raw': 'logit(U(s032[active]))+.50*(clip(step)-beta*plateau)',
            'orthogonal_dot_before_reranking': float(residual @ plateau)},
        'selection_note': 'Two fixed different directions. No new Public score, full-chain OOF score or score forecast is available. Component calibration OOF is not full-chain validation.',
        'new_public_score': None, 'new_cv_score': None,
        'training_labels_read_during_build': False, 'external_predictions_used': True,
        'new_base_model_training_performed': False, 'automatic_submission_performed': False,
        'candidates': [],
    }
    for stem, prediction in zip(STEMS, (agreement, rate)):
        ranks = rankdata(prediction)
        if not np.array_equal(ranks[frozen], base_ranks[frozen]):
            raise ValueError(f'Frozen prefix ranking differs: {stem}')
        if not prediction[frozen].max() < prediction[active].min():
            raise ValueError(f'Frozen prefix crosses active rows: {stem}')
        validation = export_submission(sample.id, prediction, out / (stem + '.csv'), rank_encode=True)
        entry = {'name': stem, 'new_public_score': None, 'new_cv_score': None,
                 'rank_changes_vs_user_s032': geometry(prediction, baseline),
                 'frozen_rank_mismatch_rows': 0, 'validation': validation}
        result['candidates'].append(entry)
        print(json.dumps({'candidate': stem, 'rows': validation['rows'], 'zip': validation['zip'],
                          'csv_sha256': validation['csv_sha256']}, allow_nan=False), flush=True)
    (out / 'recipe.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    (out / 'validation.json').write_text(json.dumps({'passed': True,
        'source_agreement_reference_rank_mismatch_rows': replay_mismatch,
        'candidates': {entry['name']: entry['validation'] for entry in result['candidates']},
        'new_public_score': None, 'new_cv_score': None}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
