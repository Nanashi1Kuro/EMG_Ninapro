"""Per-class K-means templates (Zheng-style synergy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

from scipy.signal import butter, sosfiltfilt

from .ninapro import CHANNEL_NAMES, FS, load_subject, window_emg

RMS_COLS = [f"rms_{c}" for c in CHANNEL_NAMES]
MAV_COLS = [f"mav_{c}" for c in CHANNEL_NAMES]

# Zheng 2022 groups, mapped to DB3
GROUPS = {
    "wrist4": [13, 14, 15, 16],  # wrist DOF
    "isometric8": list(range(1, 9)),
    "hand_wrist12": list(range(1, 9)) + [13, 14, 15, 16],  # 12 daily
    "exercise1": list(range(1, 18)),
    "grasps": list(range(18, 41)),
    "all49": list(range(1, 50)),
    "all50": list(range(0, 50)),
}


def envelope(emg: np.ndarray, cutoff: float = 1.0, order: int = 3) -> np.ndarray:
    """Full-wave rectify + Butterworth low-pass (Zheng et al. 2022)."""
    sos = butter(order, cutoff, btype="lowpass", fs=FS, output="sos")
    return sosfiltfilt(sos, np.abs(emg), axis=0).astype(np.float32, copy=False)


def minmax_rows(x: np.ndarray) -> np.ndarray:
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    return (x - lo) / np.clip(hi - lo, 1e-12, None)


def window_synergy(
    emg: np.ndarray,
    labels: np.ndarray,
    repetitions: np.ndarray,
    window_ms: int = 200,
    step_ms: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NMF r=1 synergy ≈ min-max of per-channel mean envelope in the window."""
    env = envelope(emg)
    windows, y, reps = window_emg(env, labels, repetitions, window_ms=window_ms, step_ms=step_ms)
    if windows.size == 0:
        return (
            np.empty((0, emg.shape[1]), dtype=np.float32),
            y,
            reps,
        )
    syn = windows.mean(axis=1)
    return minmax_rows(syn).astype(np.float32), y, reps


def build_synergy_table(subjects=range(1, 12), window_ms: int = 200, step_ms: int = 50) -> pd.DataFrame:
    from .ninapro import TEST_REPETITIONS, TRAIN_REPETITIONS, movement_name

    frames = []
    for subject in subjects:
        for rec in load_subject(subject):
            syn, y, reps = window_synergy(rec.emg, rec.labels, rec.rerepetition, window_ms, step_ms)
            if syn.shape[0] == 0:
                continue
            split = np.full(y.shape[0], "other", dtype=object)
            split[np.isin(reps, TRAIN_REPETITIONS)] = "train"
            split[np.isin(reps, TEST_REPETITIONS)] = "test"
            frame = pd.DataFrame(syn, columns=[f"syn_{c}" for c in CHANNEL_NAMES[: syn.shape[1]]])
            frame.insert(0, "subject", np.int8(rec.subject))
            frame.insert(1, "exercise", np.int8(rec.exercise))
            frame.insert(2, "label", y)
            frame.insert(3, "repetition", reps)
            frame.insert(4, "split", split)
            frames.append(frame)
            print(f"  S{rec.subject} E{rec.exercise} synergy windows={len(frame)}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out["label_name"] = out["label"].map(movement_name)
    return out


def synergy_from_rms(df: pd.DataFrame, cols: list[str] | None = None) -> np.ndarray:
    """Per-window min-max of the RMS spatial pattern (~ NMF r=1)."""
    cols = cols or [c for c in RMS_COLS if c in df.columns]
    x = df[cols].to_numpy(dtype=np.float64)
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    return (x - lo) / np.clip(hi - lo, 1e-12, None)


def l2_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, 1e-12, None)


def fit_class_templates(x: np.ndarray, y: np.ndarray, k_per_class: int = 1, random_state: int = 0):
    """K-means inside each class. k=1 is the class mean (Zheng's init/centroid)."""
    centers, labels = [], []
    for lab in np.unique(y):
        xi = x[y == lab]
        k = int(min(max(1, k_per_class), len(xi)))
        if k == 1:
            centers.append(xi.mean(axis=0))
            labels.append(int(lab))
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        km.fit(xi)
        for c in km.cluster_centers_:
            centers.append(c)
            labels.append(int(lab))
    return np.vstack(centers), np.asarray(labels, dtype=np.int16)


def nearest_representatives(x: np.ndarray, y: np.ndarray, n_per_class: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """Keep the n samples closest to the class mean (Zheng et al.)."""
    xs, ys = [], []
    for lab in np.unique(y):
        xi = x[y == lab]
        mu = xi.mean(axis=0)
        d = np.linalg.norm(xi - mu, axis=1)
        idx = np.argsort(d)[: min(n_per_class, len(xi))]
        xs.append(xi[idx])
        ys.append(np.full(len(idx), lab, dtype=np.int16))
    return np.vstack(xs), np.concatenate(ys)


@dataclass
class TemplateResult:
    subject: int
    group: str
    n_classes: int
    method: str
    accuracy: float
    balanced_accuracy: float
    n_train: int
    n_test: int
    pred: np.ndarray
    y_test: np.ndarray


def _metrics(y_true, y_pred, **meta) -> TemplateResult:
    return TemplateResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
        pred=np.asarray(y_pred),
        y_test=np.asarray(y_true),
        **meta,
    )


def run_nearest_centroid(x_train, y_train, x_test, y_test, metric: str = "euclidean", **meta) -> TemplateResult:
    clf = NearestCentroid(metric=metric)
    clf.fit(x_train, y_train)
    return _metrics(y_test, clf.predict(x_test), method=f"centroid_{metric}", **meta)


def run_class_kmeans(x_train, y_train, x_test, y_test, k_per_class: int = 3, **meta) -> TemplateResult:
    templates, tlabels = fit_class_templates(x_train, y_train, k_per_class=k_per_class)
    d = np.linalg.norm(x_test[:, None, :] - templates[None, :, :], axis=2)
    pred = tlabels[d.argmin(axis=1)]
    return _metrics(y_test, pred, method=f"kmeans_{k_per_class}proto", **meta)


def run_knn_representatives(
    x_train, y_train, x_test, y_test, n_per_class: int = 30, n_neighbors: int = 5, **meta
) -> TemplateResult:
    xr, yr = nearest_representatives(x_train, y_train, n_per_class=n_per_class)
    k = min(n_neighbors, len(xr))
    clf = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean")
    clf.fit(xr, yr)
    return _metrics(y_test, clf.predict(x_test), method=f"knn{k}_rep{n_per_class}", **meta)


def slice_group(df: pd.DataFrame, labels: list[int]) -> pd.DataFrame:
    return df[df["label"].isin(labels)].copy()


SYN_COLS = [f"syn_{c}" for c in CHANNEL_NAMES]


def subject_xy(df: pd.DataFrame, subject: int, labels: list[int], feature: str = "auto"):
    sub = slice_group(df[(df["subject"] == subject) & (df["split"].isin(["train", "test"]))], labels)
    train, test = sub[sub["split"] == "train"], sub[sub["split"] == "test"]
    syn_cols = [c for c in SYN_COLS if c in df.columns]
    if feature == "auto":
        feature = "envelope" if syn_cols else "synergy"
    if feature == "envelope":
        xtr = train[syn_cols].to_numpy(np.float64)
        xte = test[syn_cols].to_numpy(np.float64)
    elif feature == "synergy":
        xtr, xte = synergy_from_rms(train), synergy_from_rms(test)
    elif feature == "rms":
        cols = [c for c in RMS_COLS if c in train.columns]
        xtr = l2_rows(train[cols].to_numpy(np.float64))
        xte = l2_rows(test[cols].to_numpy(np.float64))
    else:
        raise ValueError(feature)
    return xtr, train["label"].to_numpy(np.int16), xte, test["label"].to_numpy(np.int16)


def result_row(res: TemplateResult) -> dict:
    return {
        "subject": res.subject,
        "group": res.group,
        "n_classes": res.n_classes,
        "method": res.method,
        "accuracy": res.accuracy,
        "balanced_acc": res.balanced_accuracy,
        "n_train": res.n_train,
        "n_test": res.n_test,
    }
