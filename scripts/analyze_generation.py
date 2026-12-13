"""Third-round structure audit; label-led discovery restricted to development fit."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), '/tmp/fraud-competition-deps']
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import chi2, ks_2samp
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, log_loss
import joblib
from fraud_boosting import predict_boosting


def main():
    out = ROOT / 'outputs/round3/audit'
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    y = train.is_fraud.to_numpy(dtype='int8')
    dev, outer = train_test_split(np.arange(len(train)), test_size=.2, stratify=y, random_state=42)
    fit, sel = train_test_split(dev, test_size=.2, stratify=y[dev], random_state=43)
    a = train.iloc[fit].copy()
    b = train.iloc[sel].copy()
    features = [c for c in test if c != 'id']
    counts = []
    quantiles = []
    for c in features:
        vc = train[c].value_counts(dropna=False)
        rec = {'feature': c, 'dtype': str(train[c].dtype), 'n_unique_train': len(vc),
               'train_unique_fraction': len(vc) / len(train), 'largest_value_count': int(vc.iloc[0]),
               'top10_mass': float(vc.head(10).sum() / len(train)),
               'unseen_test_fraction': float((~test[c].isin(vc.index)).mean()),
               'singleton_train_mass': float((vc == 1).sum() / len(train))}
        if train[c].dtype.kind in 'fi':
            xx = train[c].to_numpy(float)
            rec.update({'minimum': float(xx.min()), 'maximum': float(xx.max()),
                        'integer_fraction': float(np.isclose(xx, np.rint(xx), atol=1e-7, rtol=0).mean()),
                        'one_decimal_fraction': float(np.isclose(xx*10, np.rint(xx*10), atol=1e-6, rtol=0).mean()),
                        'two_decimal_fraction': float(np.isclose(xx*100, np.rint(xx*100), atol=1e-5, rtol=0).mean()),
                        'train_test_ks': float(ks_2samp(train[c],test[c]).statistic)})
            for label in [0,1]:
                qq = a.loc[a.is_fraud == label,c].quantile([0,.01,.1,.25,.5,.75,.9,.99,1])
                quantiles.append({'feature':c, 'label':label, **{str(k):float(v) for k,v in qq.items()}})
        counts.append(rec)
    pd.DataFrame(counts).to_csv(out/'support_precision.csv', index=False)
    pd.DataFrame(quantiles).to_csv(out/'fit_class_quantiles.csv', index=False)

    # Fixed ID partitions: exploratory evidence only, never proposed as a deployable ID feature.
    id_checks = []
    for name, g in [('id_decile', a.id // 70000), ('id_mod_10', a.id % 10), ('id_mod_32', a.id % 32),
                    ('id_mod_100', a.id % 100), ('id_blocks_10000', a.id // 10000)]:
        tab = a.assign(group=g).groupby('group').is_fraud.agg(['size','sum','mean'])
        p = a.is_fraud.mean()
        statistic = float(((tab['sum']-tab['size']*p)**2/(tab['size']*p*(1-p))).sum())
        id_checks.append({'partition':name,'groups':len(tab),'chi_square':statistic,
                          'chi_square_p':float(chi2.sf(statistic,len(tab)-1)),
                          'min_fraud_rate':float(tab['mean'].min()),'max_fraud_rate':float(tab['mean'].max())})
        tab.to_csv(out/(name+'.csv'))

    model = joblib.load(ROOT/'outputs/optimization/experiments/ebm_interactions/model.joblib')
    print('Predicting fit model for fit-only residual discovery', flush=True)
    pf = predict_boosting('ebm', model, a)
    psdf = pd.read_csv(ROOT/'outputs/optimization/experiments/ebm_interactions/selection_predictions.csv')
    ps = psdf.set_index('id').loc[b.id,'y_pred'].to_numpy()
    assert np.array_equal(psdf.set_index('id').loc[b.id,'y_true'], b.is_fraud)
    a['_p'] = pf
    a['_resid'] = a.is_fraud-pf
    base = roc_auc_score(b.is_fraud,ps)
    flags = [c for c in features if train[c].dtype.kind == 'b']
    aa = a[features].copy()
    bb = b[features].copy()
    aa['risk_mask'] = aa[flags].astype('int64').to_numpy() @ (1 << np.arange(len(flags)))
    bb['risk_mask'] = bb[flags].astype('int64').to_numpy() @ (1 << np.arange(len(flags)))
    aa['risk_count'] = aa[flags].sum(axis=1)
    bb['risk_count'] = bb[flags].sum(axis=1)
    for c in features:
        if a[c].nunique() > 100:
            edges = np.unique(a[c].quantile(np.linspace(0,1,11)).to_numpy())
            aa[c+'_bin10'] = np.searchsorted(edges[1:-1],aa[c].to_numpy())
            bb[c+'_bin10'] = np.searchsorted(edges[1:-1],bb[c].to_numpy())
    groups = [('risk_mask',),('risk_count',),('risk_mask','customer_age'),('risk_mask','merchant_category'),
              ('risk_count','merchant_risk_score_bin10'),('risk_count','velocity_score_bin10'),
              ('risk_count','amount_usd_bin10'),('merchant_category','auth_method'),
              ('merchant_category','channel'),('channel','device_type'),('card_type','auth_method'),
              ('merchant_category','merchant_risk_score_bin10'),('merchant_category','amount_usd_bin10'),
              ('amount_usd_bin10','velocity_score_bin10'),('customer_age','merchant_risk_score_bin10')]
    corrections = []
    for group in groups:
        ka = aa[group[0]].astype(str)
        kb = bb[group[0]].astype(str)
        for column in group[1:]:
            ka = ka.str.cat(aa[column].astype(str), sep='|')
            kb = kb.str.cat(bb[column].astype(str), sep='|')
        tab = a.assign(key=ka.to_numpy()).groupby('key').agg(n=('is_fraud','size'),positive=('is_fraud','sum'),
                    expected=('_p','sum'),residual=('_resid','sum'))
        # Shrink raw fit residual odds ratios. Selection only evaluates predeclared amplitudes.
        tab['offset'] = np.log((tab.positive+10)/(tab.expected+10))
        offset = kb.map(tab.offset).fillna(0).to_numpy()
        tab.to_csv(out/('residual_'+'_'.join(group)+'.csv'))
        for scale in [.25,.5,1.]:
            pp = expit(logit(np.clip(ps,1e-8,1-1e-8))+scale*offset)
            corrections.append({'groups':'+'.join(group),'scale':scale,'selection_auc':float(roc_auc_score(b.is_fraud,pp)),
                                'delta_auc':float(roc_auc_score(b.is_fraud,pp)-base),
                                'selection_log_loss':float(log_loss(b.is_fraud,pp)),
                                'n_levels':len(tab),'unseen_selection_fraction':float((~kb.isin(tab.index)).mean())})
    pd.DataFrame(corrections).sort_values('selection_auc',ascending=False).to_csv(out/'residual_corrections.csv',index=False)
    # Core high-risk subgroup errors: rates and expected counts from fit only.
    masktab = a.assign(risk_mask=aa.risk_mask).groupby('risk_mask').agg(n=('is_fraud','size'),positive=('is_fraud','sum'),
                  predicted_positive=('_p','sum'),residual=('_resid','sum'))
    masktab['fraud_rate'] = masktab.positive / masktab.n
    masktab.to_csv(out/'fit_risk_mask_residuals.csv')
    terms = [{'term':name,'importance':float(imp)} for name,imp in zip(model.term_names_,model.term_importances())]
    result = {'fit_rows':len(a),'selection_rows':len(b),'old_outer_excluded_rows':len(outer),
              'baseline_selection_auc':float(base),'id_partition_checks':id_checks,
              'ebm_terms':sorted(terms,key=lambda d:d['importance'],reverse=True),
              'best_residual_corrections':sorted(corrections,key=lambda d:d['selection_auc'],reverse=True)[:10],
              'validation_note':'Class distributions and residual offsets discovered on fit rows only. Fixed corrections repeatedly evaluated on reused selection. No old outer rescore.'}
    (out/'generation_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2), flush=True)


if __name__ == '__main__':
    main()
