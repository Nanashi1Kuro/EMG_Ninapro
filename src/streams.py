"""Classical streams on the same windows: TD, ACC, SPD, stacking."""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .ninapro import hudgins_td
from .protocol import load_preds, metrics, prepared_group, save_preds, slice_split


def _xgb(n_classes: int, seed: int = 0) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=80,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=4,
        random_state=seed,
        objective="multi:softprob",
        eval_metric="mlogloss",
        verbosity=0,
    )


def log_spd_vech(windows: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Log-Euclidean tangent features of per-window covariance. windows (n, C, T)."""
    x = windows - windows.mean(axis=2, keepdims=True)
    t = max(windows.shape[2] - 1, 1)
    cov = np.matmul(x, np.transpose(x, (0, 2, 1))) / t
    c = windows.shape[1]
    cov = cov + ridge * np.eye(c, dtype=np.float32)
    evals, evecs = np.linalg.eigh(cov.astype(np.float64))
    evals = np.clip(evals, 1e-8, None)
    log_cov = np.einsum("nij,nj,nkj->nik", evecs, np.log(evals), evecs)
    i, j = np.triu_indices(c)
    vech = log_cov[:, i, j]
    off = i != j
    vech = vech.copy()
    vech[:, off] *= np.sqrt(2.0)
    return vech.astype(np.float32)


def _fit_predict_proba(clf, x_fit, y_fit, x_val, x_te, is_xgb: bool):
    clf.fit(x_fit, y_fit)
    if is_xgb:
        p_val = clf.predict_proba(x_val) if len(x_val) else np.zeros((0, clf.n_classes_), np.float32)
        p_te = clf.predict_proba(x_te)
    else:
        if hasattr(clf, "predict_proba"):
            p_val = clf.predict_proba(x_val) if len(x_val) else np.zeros((0, len(np.unique(y_fit))), np.float32)
            p_te = clf.predict_proba(x_te)
        else:
            d_val = clf.decision_function(x_val) if len(x_val) else np.zeros((0, 1))
            d_te = clf.decision_function(x_te)
            p_val = _softmax(np.atleast_2d(d_val))
            p_te = _softmax(np.atleast_2d(d_te))
    return p_val.astype(np.float32), p_te.astype(np.float32)


def _softmax(z: np.ndarray) -> np.ndarray:
    if z.ndim == 1:
        z = np.stack([-z, z], axis=1)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)


def _row(subject, group, method, data, y_te_raw, pred, n_fit, extra=None):
    scores = metrics(y_te_raw, pred)
    row = {
        "subject": subject,
        "group": group,
        "method": method,
        "n_classes": data["n_classes"],
        "n_fit": n_fit,
        "n_val": int(data["masks"]["val"].sum()),
        "n_test": int(len(y_te_raw)),
        "n_time": 0,
        "epochs_ran": 0,
        "val_balanced_acc": np.nan,
        "n_dead": int(data["dead"].sum()),
        "accuracy": scores["accuracy"],
        "balanced_acc": scores["balanced_acc"],
        "accuracy_vote": scores["accuracy_vote"],
        "balanced_acc_vote": scores["balanced_acc_vote"],
    }
    if extra:
        row.update(extra)
    return row


def _dump(subject, group, method, data, y_val, y_te, p_val, p_te, y_te_raw):
    save_preds(
        subject,
        group,
        method,
        {
            "method": np.array(method),
            "classes": data["classes"],
            "y_test": y_te_raw,
            "y_test_idx": y_te,
            "proba_test": p_te,
            "y_val": data["y"][data["masks"]["val"]],
            "y_val_idx": y_val,
            "proba_val": p_val,
            "dead": data["dead"].astype(np.uint8),
        },
    )


def run_td_xgb(subject: int, group: str, seed: int = 0, full_train: bool = False) -> dict:
    data = prepared_group(subject, group)
    split = "train" if full_train else "fit"
    method = "td_xgb_full" if full_train else "td_xgb"
    x_raw, y_fit, _ = slice_split(data, split, zscored=False)
    x_val, y_val, _ = slice_split(data, "val", zscored=False)
    x_te, y_te, y_te_raw = slice_split(data, "test", zscored=False)
    f_fit = hudgins_td(np.transpose(x_raw, (0, 2, 1)))
    f_val = hudgins_td(np.transpose(x_val, (0, 2, 1))) if len(x_val) else np.empty((0, f_fit.shape[1]), np.float32)
    f_te = hudgins_td(np.transpose(x_te, (0, 2, 1)))
    clf = _xgb(data["n_classes"], seed)
    p_val, p_te = _fit_predict_proba(clf, f_fit, y_fit, f_val, f_te, is_xgb=True)
    pred = data["classes"][p_te.argmax(1)]
    _dump(subject, group, method, data, y_val, y_te, p_val, p_te, y_te_raw)
    return _row(subject, group, method, data, y_te_raw, pred, len(y_fit))


def run_acc_xgb(subject: int, group: str, seed: int = 0) -> dict:
    data = prepared_group(subject, group)
    if "acc" not in data:
        raise RuntimeError(f"No ACC for S{subject}")
    m = data["masks"]
    acc = data["acc"]
    y_fit = data["y_idx"][m["fit"]]
    y_val = data["y_idx"][m["val"]]
    y_te = data["y_idx"][m["test"]]
    y_te_raw = data["y"][m["test"]]
    f_fit = hudgins_td(np.transpose(acc[m["fit"]], (0, 2, 1)))
    f_val = hudgins_td(np.transpose(acc[m["val"]], (0, 2, 1))) if m["val"].any() else np.empty((0, f_fit.shape[1]), np.float32)
    f_te = hudgins_td(np.transpose(acc[m["test"]], (0, 2, 1)))
    clf = _xgb(data["n_classes"], seed)
    p_val, p_te = _fit_predict_proba(clf, f_fit, y_fit, f_val, f_te, is_xgb=True)
    pred = data["classes"][p_te.argmax(1)]
    _dump(subject, group, "acc_xgb", data, y_val, y_te, p_val, p_te, y_te_raw)
    return _row(subject, group, "acc_xgb", data, y_te_raw, pred, int(m["fit"].sum()))


def run_spd(subject: int, group: str, kind: str = "lda") -> dict:
    data = prepared_group(subject, group)
    x_fit, y_fit, _ = slice_split(data, "fit", zscored=False)
    x_val, y_val, _ = slice_split(data, "val", zscored=False)
    x_te, y_te, y_te_raw = slice_split(data, "test", zscored=False)
    f_fit = log_spd_vech(x_fit)
    f_val = log_spd_vech(x_val) if len(x_val) else np.empty((0, f_fit.shape[1]), np.float32)
    f_te = log_spd_vech(x_te)
    method = f"spd_{kind}"
    if kind == "mdm":
        clf = make_pipeline(StandardScaler(with_mean=True), NearestCentroid())
        clf.fit(f_fit, y_fit)
        pred_idx = clf.predict(f_te)
        # distances → pseudo-proba via softmax of negative distance to class means
        from sklearn.metrics.pairwise import euclidean_distances

        xs = clf.named_steps["standardscaler"].transform(f_te)
        means = clf.named_steps["nearestcentroid"].centroids_
        p_te = _softmax(-euclidean_distances(xs, means))
        if len(f_val):
            xv = clf.named_steps["standardscaler"].transform(f_val)
            p_val = _softmax(-euclidean_distances(xv, means))
        else:
            p_val = np.empty((0, data["n_classes"]), np.float32)
        pred = data["classes"][pred_idx]
    else:
        clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
        p_val, p_te = _fit_predict_proba(clf, f_fit, y_fit, f_val, f_te, is_xgb=False)
        pred = data["classes"][p_te.argmax(1)]
    _dump(subject, group, method, data, y_val, y_te, p_val, p_te, y_te_raw)
    return _row(subject, group, method, data, y_te_raw, pred, len(y_fit))


def run_stack(subject: int, group: str, methods: list[str], name: str | None = None) -> dict:
    """Logistic blender on val probabilities of already-saved streams."""
    data = prepared_group(subject, group)
    blobs = []
    for m in methods:
        blob = load_preds(subject, group, m)
        if blob is None:
            raise RuntimeError(f"Missing preds for S{subject} {group} {m}")
        blobs.append(blob)
    p_val = np.hstack([b["proba_val"] for b in blobs])
    p_te = np.hstack([b["proba_test"] for b in blobs])
    y_val = blobs[0]["y_val_idx"]
    y_te = blobs[0]["y_test_idx"]
    y_te_raw = blobs[0]["y_test"]
    if len(y_val) == 0 or len(np.unique(y_val)) < 2:
        pred_idx = p_te.reshape(len(p_te), len(methods), -1).mean(axis=1).argmax(1)
    else:
        clf = LogisticRegression(max_iter=400, C=1.0, solver="lbfgs")
        clf.fit(p_val, y_val)
        pred_idx = clf.predict(p_te)
        p_te_blend = clf.predict_proba(p_te).astype(np.float32)
        p_val_blend = clf.predict_proba(p_val).astype(np.float32)
        method = name or ("stack_" + "+".join(methods))
        _dump(subject, group, method, data, y_val, y_te, p_val_blend, p_te_blend, y_te_raw)
        pred = data["classes"][np.asarray(pred_idx, dtype=int)]
        return _row(subject, group, method, data, y_te_raw, pred, int(data["masks"]["fit"].sum()))
    method = name or ("stack_" + "+".join(methods))
    pred = data["classes"][np.asarray(pred_idx, dtype=int)]
    _dump(subject, group, method, data, y_val, y_te, p_val, p_te, y_te_raw)
    return _row(subject, group, method, data, y_te_raw, pred, int(data["masks"]["fit"].sum()))
