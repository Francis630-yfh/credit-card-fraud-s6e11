"""A fixed ablation adding fold-fitted support frequencies to the previous EBM."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',default='frequency_ebm12')
    parser.add_argument('--n-jobs',type=int,default=8)
    args=parser.parse_args()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
        os.environ[key]=str(args.n_jobs)
    sys.path[:0]=[str(ROOT/'src'),'/tmp/fraud-competition-deps']
    import numpy as np
    import pandas as pd
    import joblib
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_frequency import fit_frequency_ebm
    from fraud_pipeline import score_predictions
    params={'interactions':12,'outer_bags':4,'max_bins':256,'max_interaction_bins':32,
            'max_rounds':4000,'learning_rate':.03,'min_samples_leaf':20,'reg_lambda':5.}
    output=ROOT/'outputs/round3/experiments'/args.candidate
    output.mkdir(parents=True,exist_ok=True)
    if (output/'metrics.json').exists():
        raise FileExistsError(output/'metrics.json')
    train=pd.read_csv(ROOT/'data/train.csv')
    test=pd.read_csv(ROOT/'data/test.csv')
    sample=pd.read_csv(ROOT/'data/sample_submission.csv')
    y=train.is_fraud.to_numpy(dtype=np.int8)
    development,_=train_test_split(np.arange(len(train)),test_size=.2,stratify=y,random_state=42)
    fit,selection=train_test_split(development,test_size=.2,stratify=y[development],random_state=43)
    print('REAL candidate',args.candidate,'fit',len(fit),'selection',len(selection),flush=True)
    start=time.perf_counter()
    with threadpool_limits(limits=args.n_jobs):
        model,info=fit_frequency_ebm(train.iloc[fit],y[fit],params,args.n_jobs)
        prediction=model.predict_proba(train.iloc[selection])
        prediction_test=model.predict_proba(test)
    pd.DataFrame({'id':train.iloc[selection].id,'y_true':y[selection],'y_pred':prediction}).to_csv(output/'selection_predictions.csv',index=False)
    sample.is_fraud=sample.id.map(pd.Series(prediction_test,index=test.id))
    assert sample.notna().all().all()
    sample.to_csv(output/'test_predictions.csv',index=False)
    joblib.dump(model,output/'model.joblib',compress=3)
    record={'candidate':args.candidate,'kind':'frequency_ebm','params':params,
            'fit_info':info,'selection_metrics':score_predictions(y[selection],prediction),
            'fit_rows':len(fit),'selection_rows':len(selection),'seconds':time.perf_counter()-start,
            'selection_id_hash':hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest(),
            'holdout_metrics':None,'evaluation_note':'Repeated-development diagnostic; no old outer evaluation.'}
    (output/'metrics.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    main()
