"""Vote, LDA, RF, XGB on synergy/TD. Same split as the rest."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .clustering import feature_columns
from .templates import GROUPS, SYN_COLS, slice_group


def majority_vote(pred: np.ndarray, k: int = 9) -> np.ndarray:
    """Causal majority vote over the last k decisions (Englehart post-processing)."""
    pred = np.asarray(pred)
    out = np.empty_like(pred)
    for i in range(len(pred)):
        sl = pred[max(0, i - k + 1) : i + 1]
        out[i] = Counter(sl.tolist()).most_common(1)[0][0]
    return out


def _xy(df: pd.DataFrame, subject: int, labels: list[int]):
    sub = slice_group(df[(df["subject"] == subject) & (df["split"].isin(["train", "test"]))], labels)
    train, test = sub[sub["split"] == "train"], sub[sub["split"] == "test"]
    syn_cols = [c for c in SYN_COLS if c in df.columns]
    feat_cols = syn_cols if syn_cols else feature_columns(df)
    xtr = train[feat_cols].to_numpy(np.float32)
    xte = test[feat_cols].to_numpy(np.float32)
    return xtr, train["label"].to_numpy(np.int16), xte, test["label"].to_numpy(np.int16)


def _remap(y_train, y_test):
    """XGBoost needs 0..K-1 labels."""
    classes = np.unique(np.concatenate([y_train, y_test]))
    mapping = {int(c): i for i, c in enumerate(classes)}
    inv = {i: int(c) for c, i in mapping.items()}
    return (
        np.array([mapping[int(v)] for v in y_train], dtype=np.int32),
        np.array([mapping[int(v)] for v in y_test], dtype=np.int32),
        inv,
    )


def make_models(n_classes: int, random_state: int = 0) -> dict:
    return {
        "centroid": NearestCentroid(),
        "lda": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
        "linearsvc": make_pipeline(
            StandardScaler(), LinearSVC(C=0.5, max_iter=3000, dual=False, random_state=random_state)
        ),
        "rf": RandomForestClassifier(
            n_estimators=120, max_depth=16, n_jobs=4, random_state=random_state
        ),
        "xgb": XGBClassifier(
            n_estimators=80,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=4,
            random_state=random_state,
            objective="multi:softprob",
            eval_metric="mlogloss",
            verbosity=0,
        ),
    }


def eval_models(
    df: pd.DataFrame,
    groups: dict[str, list[int]] | None = None,
    vote_k: int = 9,
    subjects=range(1, 12),
) -> pd.DataFrame:
    groups = groups or {k: GROUPS[k] for k in ("wrist4", "isometric8", "exercise1")}
    rows = []
    for group_name, labels in groups.items():
        for subject in subjects:
            try:
                xtr, ytr, xte, yte = _xy(df, subject, labels)
            except Exception:
                continue
            if len(np.unique(ytr)) < 2 or len(yte) == 0:
                continue
            models = make_models(len(np.unique(ytr)))
            if len(np.unique(ytr)) > 20:
                models.pop("xgb", None)
            ytr_x, yte_x, inv = _remap(ytr, yte)
            for name, clf in models.items():
                if name == "xgb":
                    clf.fit(xtr, ytr_x)
                    pred = np.array([inv[int(p)] for p in clf.predict(xte)], dtype=np.int16)
                else:
                    clf.fit(xtr, ytr)
                    pred = np.asarray(clf.predict(xte), dtype=np.int16)
                voted = majority_vote(pred, k=vote_k)
                for tag, yhat in (("", pred), (f"_vote{vote_k}", voted)):
                    rows.append(
                        {
                            "subject": subject,
                            "group": group_name,
                            "n_classes": int(len(np.unique(ytr))),
                            "method": name + tag,
                            "accuracy": float(accuracy_score(yte, yhat)),
                            "balanced_acc": float(balanced_accuracy_score(yte, yhat)),
                            "n_train": int(len(ytr)),
                            "n_test": int(len(yte)),
                        }
                    )
            chunk = [r for r in rows if r["subject"] == subject and r["group"] == group_name]
            bits = [
                f"{r['method']}={r['balanced_acc']:.2f}"
                for r in chunk
                if r["method"] in ("centroid", "lda", "xgb", "xgb_vote9")
            ]
            print(f"S{subject:02d} {group_name:11s} " + "  ".join(bits), flush=True)
    return pd.DataFrame(rows)
