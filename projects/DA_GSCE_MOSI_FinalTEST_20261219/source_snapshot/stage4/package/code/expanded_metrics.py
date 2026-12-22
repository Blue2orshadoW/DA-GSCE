"""Explicit secondary metrics for frozen DA-GSCE predictions.

API: compute_metrics(y_true, y_pred, dataset) -> JSON-safe dict.
All metric values are fractions (not percentages). MAE/Corr use the original
unclipped continuous predictions. This module never selects a checkpoint.
"""
from __future__ import annotations
import numpy as np

PROTOCOL = {
    "schema": "DA_GSCE_expanded_metrics_v1",
    "input_arithmetic": "float64; nonempty finite numeric arrays of equal length",
    "MAE": "mean(abs(y_pred-y_true)); native score units; no clipping",
    "Corr": "Pearson correlation of native scores; None for a constant array",
    "classification_units": "fractions in [0,1], not percentages",
    "F1": "support-weighted class F1, weights from y_true; zero divisions contribute zero",
    "Legacy_F1": "support-weighted F1 with arguments reversed; compatibility only",
    "Chinese": {
        "Acc2": "y>0 versus y<=0, including zero as negative; all records",
        "Acc3": "clip [-1,1]; right-closed thresholds [-0.1,0.1]",
        "Acc5": "clip [-1,1]; right-closed thresholds [-0.7,-0.1,0.1,0.7]",
        "Acc7": None,
        "boundary_arithmetic": "float64, matching the current locked DA-GSCE scoring code",
    },
    "MOSI": {
        "Acc2_F1_primary": "Non0: exclude records with y_true==0; positive iff score>0",
        "Has0": "all records; positive iff score>=0",
        "Acc3": "clip both scores to [-1,1], then numpy.rint (ties to even)",
        "Acc5": "clip both scores to [-2,2], then numpy.rint (ties to even)",
        "Acc7": "clip both scores to [-3,3], then numpy.rint (ties to even)",
        "different_N": "MAE/Corr/Acc3/Acc5/Acc7 use N; primary Acc2/F1 use Non0_N",
    },
    "selection": "secondary reporting only; all metrics from the same already selected checkpoint",
}

_ALIASES = {
    "CHSIMS": "CH_SIMS", "SIMS": "CH_SIMS",
    "CHSIMSV2": "CH_SIMSV2", "CHSIMS2": "CH_SIMSV2",
    "SIMSV2": "CH_SIMSV2", "SIMS2": "CH_SIMSV2",
    "MOSI": "MOSI", "CMUMOSI": "MOSI",
}

def _array(values, name):
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError(name + " must contain real numeric values")
    arr = raw.astype(np.float64, copy=False).reshape(-1)
    if arr.size == 0:
        raise ValueError(name + " must be nonempty")
    if not np.isfinite(arr).all():
        raise ValueError(name + " must be finite")
    return arr

def _dataset(dataset):
    if not isinstance(dataset, str):
        raise ValueError("dataset must be a supported dataset name")
    key = dataset.upper().replace("-", "").replace("_", "").replace(" ", "")
    if key not in _ALIASES:
        raise ValueError("unsupported dataset: " + dataset)
    return _ALIASES[key]

def _weighted_f1(truth, pred):
    """Correct truth-support weighted F1, independent of scikit-learn."""
    if len(truth) == 0:
        return None
    total = 0.0
    for label in np.union1d(truth, pred):
        tp = int(np.sum((truth == label) & (pred == label)))
        true_count = int(np.sum(truth == label))
        pred_count = int(np.sum(pred == label))
        den = true_count + pred_count
        class_f1 = 2.0 * tp / den if den else 0.0
        total += true_count * class_f1
    return float(total / len(truth))

def _correlation(truth, pred):
    if len(truth) < 2 or np.ptp(truth) == 0 or np.ptp(pred) == 0:
        return None
    # Center first and scale each centered vector to avoid avoidable overflow.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        a = truth - np.mean(truth)
        b = pred - np.mean(pred)
        sa = np.max(np.abs(a))
        sb = np.max(np.abs(b))
        if sa == 0 or sb == 0 or not np.isfinite(sa + sb):
            return None
        a, b = a / sa, b / sb
        value = float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))
    return float(np.clip(value, -1.0, 1.0)) if np.isfinite(value) else None

def _accuracy(truth, pred):
    return float(np.mean(truth == pred)) if len(truth) else None

def _continuous(truth, pred):
    with np.errstate(over="ignore", invalid="ignore"):
        value = float(np.mean(np.abs(pred - truth)))
    if not np.isfinite(value):
        raise ValueError("native MAE exceeds finite float64 range")
    return value, _correlation(truth, pred)

def compute_metrics(y_true, y_pred, dataset):
    """Score one selected model on one complete split without changing outputs.

    Main MOSI Acc2/F1 are Non0. Chinese Acc7 is None because its continuous
    labels have no seven-class protocol. Legacy F1 is disclosed separately;
    it is never substituted for the correct main F1. Undefined correlations
    or empty MOSI Non0 subsets return None, never NaN/Infinity.
    """
    ds = _dataset(dataset)
    truth, pred = _array(y_true, "y_true"), _array(y_pred, "y_pred")
    if truth.shape != pred.shape:
        raise ValueError("y_true and y_pred must have equal lengths")
    mae, corr = _continuous(truth, pred)
    result = {
        "dataset": ds, "protocol": PROTOCOL["schema"], "N": int(len(truth)),
        "MAE": mae, "Corr": corr, "Acc2": None, "F1": None,
        "Acc3": None, "Acc5": None, "Acc7": None,
    }
    if ds == "MOSI":
        mask = truth != 0.0
        t, p = truth[mask] > 0.0, pred[mask] > 0.0
        result.update({
            "Non0_N": int(mask.sum()),
            "Acc2": _accuracy(t, p), "F1": _weighted_f1(t, p),
            "Non0_Acc2": _accuracy(t, p), "Non0_F1": _weighted_f1(t, p),
            "Legacy_Non0_F1": _weighted_f1(p, t),
            "Has0_N": int(len(truth)),
            "Has0_Acc2": _accuracy(truth >= 0.0, pred >= 0.0),
            "Has0_F1": _weighted_f1(truth >= 0.0, pred >= 0.0),
            "Legacy_Has0_F1": _weighted_f1(pred >= 0.0, truth >= 0.0),
        })
        result["Legacy_F1"] = result["Legacy_Non0_F1"]
        for k, limit in ((3, 1.0), (5, 2.0), (7, 3.0)):
            result["Acc" + str(k)] = _accuracy(
                np.rint(np.clip(truth, -limit, limit)),
                np.rint(np.clip(pred, -limit, limit)),
            )
    else:
        tc, pc = np.clip(truth, -1.0, 1.0), np.clip(pred, -1.0, 1.0)
        t, p = truth > 0.0, pred > 0.0
        result["Acc2"], result["F1"] = _accuracy(t, p), _weighted_f1(t, p)
        result["Legacy_F1"] = _weighted_f1(p, t)
        for k, cuts in ((3, [-0.1, 0.1]), (5, [-0.7, -0.1, 0.1, 0.7])):
            result["Acc" + str(k)] = _accuracy(
                np.searchsorted(cuts, tc, side="left"),
                np.searchsorted(cuts, pc, side="left"),
            )
        result["Clipped_MAE"], result["Clipped_Corr"] = _continuous(tc, pc)
    result["Standard_weighted_F1"] = result["F1"]
    return result
