"""Train-free numerical inference for credited public calibration/rank rules.

Requires serialized isotonic thresholds and two test probability vectors.
No labels, OOF files, fitted sklearn objects, or filesystem access are used.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logit
from scipy.stats import rankdata


def _probability_vector(value):
    array = np.asarray(value)
    if array.ndim != 1 or not np.isfinite(array).all() or not ((array>=0)&(array<=1)).all():
        raise ValueError("Expected finite one-dimensional probability vector")
    return array


def unit_rank(score):
    return (rankdata(score,method="average")-.5)/len(score)


def predict_component_meta(model, xgb_test, lm_test):
    """Reproduce the source's five-fold isotonic test inference from JSON."""
    xgb_test, lm_test = _probability_vector(xgb_test), _probability_vector(lm_test)
    if len(xgb_test) != len(lm_test) or len(model["folds"]) != model["n_splits"]:
        raise ValueError("Component lengths or fold count differ")
    # Source kept XGB np.load float32, hence jitter multiplication is float32.
    # Source explicitly cast LM stored test_prob to float64 before inference.
    inputs = {"xgb": np.asarray(xgb_test,dtype=np.float32),
              "lm34": np.asarray(lm_test,dtype=np.float64)}
    result = np.zeros(len(xgb_test),dtype=np.float64)
    for fold in model["folds"]:
        calibrated = {}
        for name,values in inputs.items():
            curve = fold["calibrators"][name]
            xp = np.asarray(curve["x_thresholds"],dtype=np.float64)
            yp = np.asarray(curve["y_thresholds"],dtype=np.float64)
            if xp.ndim != 1 or xp.shape != yp.shape or not np.all(np.diff(xp)>0):
                raise ValueError("Invalid isotonic thresholds")
            if not np.isfinite(xp).all() or not np.isfinite(yp).all():
                raise ValueError("Nonfinite isotonic thresholds")
            calibrated[name] = np.interp(values,xp,yp)+model["jitter"]*values
        alpha = fold["selected_lm_weight"]
        result += ((1-alpha)*calibrated["xgb"]+alpha*calibrated["lm34"])/model["n_splits"]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite calibrated component output")
    return result


def agreement_rank_prediction(anchor, old94, meta_test, extra=.19):
    """Gate the fixed middle-shrink rule using calibrated component agreement.

    `extra=.19` reproduces areebbb v34's published unscored probe. A new extra
    coefficient is an unscored extension; this function makes no quality claim.
    """
    anchor,old94 = _probability_vector(anchor),_probability_vector(old94)
    meta_test = np.asarray(meta_test,dtype=np.float64)
    if anchor.shape != old94.shape or anchor.shape != meta_test.shape or not np.isfinite(meta_test).all():
        raise ValueError("Agreement input shapes or values differ")
    frozen = anchor <= .105
    active = ~frozen
    if not frozen.any() or not active.any():
        raise ValueError("Empty frozen or active partition")
    active_rank = unit_rank(anchor[active])
    active_logit = logit(active_rank)
    gap = active_logit-logit(unit_rank(old94[active]))
    cap = np.quantile(np.abs(gap),.985)
    clipped = np.clip(gap,-cap,cap)
    middle = np.interp(anchor[active],[.105,.30,.78,.96,1.],[0.,.4,1.,.3,0.])
    move = unit_rank(meta_test[active])-active_rank
    agreement = move*clipped < 0
    scale = np.quantile(np.abs(move),.70)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid agreement confidence scale")
    confidence = np.clip(np.abs(move)/scale,0,1)*agreement
    score = active_logit-(.16+extra*confidence)*middle*clipped
    result = anchor.copy()
    result[active] = (rankdata(score,method="average")-.5+int(frozen.sum()))/len(anchor)
    if not result[frozen].max() < result[active].min():
        raise ValueError("Frozen prefix crossed the active region")
    return result,{"frozen_rows":int(frozen.sum()),"active_rows":int(active.sum()),
        "gap_clip_cap":float(cap),"confidence_scale":float(scale),
        "agreement_rows":int(agreement.sum()),"nonzero_confidence_rows":int(np.count_nonzero(confidence))}
