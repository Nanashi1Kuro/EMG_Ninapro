"""Shared DB3 split: train 1,3,4,6  test 2,5. Don't peek at test."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from .boost import majority_vote
from .ninapro import (
    TEST_REPETITIONS,
    load_subject,
    preprocess_emg,
    processed_dir,
    window_emg,
)
from .templates import GROUPS, minmax_rows

FIT_REPETITIONS = (1, 3, 4)
VAL_REPETITIONS = (6,)
WINDOW_MS = 200
STEP_MS = 50


def windows_dir() -> Path:
    d = processed_dir() / "windows"
    d.mkdir(parents=True, exist_ok=True)
    return d


def preds_dir() -> Path:
    d = processed_dir() / "preds"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cache_path(subject: int, group: str) -> Path:
    return windows_dir() / f"s{subject:02d}_{group}_w{WINDOW_MS}_s{STEP_MS}.npz"


def extract_group(
    subject: int,
    labels: list[int],
    group: str,
    *,
    include_acc: bool = True,
) -> dict:
    """Windows (n, C, T) plus aligned labels, reps, optional acc (n, A, T)."""
    path = cache_path(subject, group)
    if path.exists():
        z = np.load(path, allow_pickle=False)
        out = {k: z[k] for k in z.files}
        return out

    xs, ys, rs, accs = [], [], [], []
    have_acc = False
    for rec in load_subject(subject):
        emg = preprocess_emg(rec.emg)
        windows, y, reps = window_emg(emg, rec.labels, rec.rerepetition, WINDOW_MS, STEP_MS)
        keep = np.isin(y, labels)
        if not np.any(keep):
            continue
        windows = np.transpose(windows[keep], (0, 2, 1))  # (n, C, T)
        y, reps = y[keep], reps[keep]
        xs.append(windows)
        ys.append(y)
        rs.append(reps)
        if include_acc and rec.acc is not None:
            acc_w, _, _ = window_emg(rec.acc, rec.labels, rec.rerepetition, WINDOW_MS, STEP_MS)
            acc_w = np.transpose(acc_w[keep], (0, 2, 1))
            accs.append(acc_w)
            have_acc = True

    if not xs:
        raise RuntimeError(f"No windows for subject {subject} group={group}")
    out = {
        "x": np.concatenate(xs).astype(np.float32),
        "y": np.concatenate(ys).astype(np.int16),
        "reps": np.concatenate(rs).astype(np.int16),
    }
    if have_acc and accs:
        out["acc"] = np.concatenate(accs).astype(np.float32)
    np.savez_compressed(path, **out)
    return out


def split_masks(reps: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "fit": np.isin(reps, FIT_REPETITIONS),
        "val": np.isin(reps, VAL_REPETITIONS),
        "test": np.isin(reps, TEST_REPETITIONS),
        "train": np.isin(reps, FIT_REPETITIONS + VAL_REPETITIONS),
    }


def remap_labels(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    classes = np.unique(y)
    mapping = {int(c): i for i, c in enumerate(classes)}
    y_idx = np.array([mapping[int(v)] for v in y], dtype=np.int64)
    return y_idx, classes.astype(np.int16)


def dead_channels(x_fit: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """x_fit: (n, C, T) -> (C,) bool."""
    return x_fit.std(axis=(0, 2)) < eps


def standardize_channels(x: np.ndarray, x_fit: np.ndarray, dead: np.ndarray | None = None):
    """Per-channel z-score from fit split. Dead channels stay zero."""
    if dead is None:
        dead = dead_channels(x_fit)
    live = ~dead
    mean = np.zeros((1, x.shape[1], 1), dtype=np.float32)
    std = np.ones((1, x.shape[1], 1), dtype=np.float32)
    if np.any(live):
        xf = x_fit[:, live, :]
        mean[:, live, :] = xf.mean(axis=(0, 2), keepdims=True)
        std[:, live, :] = np.clip(xf.std(axis=(0, 2), keepdims=True), 1e-6, None)
    out = (x - mean) / std
    out[:, dead, :] = 0
    return out.astype(np.float32), mean, std, dead


def synergy_from_windows(x: np.ndarray) -> np.ndarray:
    """NMF r=1 ≈ min-max of per-channel RMS. x: (n, C, T)."""
    rms = np.sqrt(np.mean(x * x, axis=2))
    return minmax_rows(rms).astype(np.float32)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, vote_k: int = 5) -> dict:
    voted = majority_vote(y_pred, k=vote_k)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy_vote": float(accuracy_score(y_true, voted)),
        "balanced_acc_vote": float(balanced_accuracy_score(y_true, voted)),
        "pred": np.asarray(y_pred),
        "pred_vote": voted,
    }


def prepared_group(subject: int, group: str) -> dict:
    """Cached windows + splits + remapped labels + EMG z-score from fit."""
    labels = GROUPS[group]
    raw = extract_group(subject, labels, group)
    masks = split_masks(raw["reps"])
    if not masks["fit"].any() or not masks["test"].any():
        raise RuntimeError(f"Empty fit/test for S{subject} {group}")
    y_idx, classes = remap_labels(raw["y"])
    x = raw["x"]
    x_z, mean, std, dead = standardize_channels(x, x[masks["fit"]])
    out = {
        "x": x,
        "x_z": x_z,
        "y": raw["y"],
        "y_idx": y_idx,
        "classes": classes,
        "reps": raw["reps"],
        "masks": masks,
        "dead": dead,
        "mean": mean,
        "std": std,
        "n_classes": int(len(classes)),
        "synergy": synergy_from_windows(x),
    }
    if "acc" in raw:
        acc = raw["acc"]
        acc_z, *_ = standardize_channels(acc, acc[masks["fit"]])
        out["acc"] = acc
        out["acc_z"] = acc_z
    return out


def slice_split(data: dict, split: str, zscored: bool = True):
    m = data["masks"][split]
    x = data["x_z"] if zscored else data["x"]
    return x[m], data["y_idx"][m], data["y"][m]


def save_preds(subject: int, group: str, method: str, payload: dict) -> Path:
    path = preds_dir() / f"s{subject:02d}_{group}_{method}.npz"
    np.savez_compressed(path, **payload)
    return path


def load_preds(subject: int, group: str, method: str) -> dict | None:
    path = preds_dir() / f"s{subject:02d}_{group}_{method}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def stratified_holdout(y: np.ndarray, frac: float = 0.15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Boolean (fit, val) masks over `y`. Val is stratified, never empty per class."""
    rng = np.random.RandomState(seed)
    val = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = max(1, int(round(len(idx) * frac)))
        n = min(n, len(idx) - 1) if len(idx) > 1 else 0
        if n:
            val[rng.choice(idx, n, replace=False)] = True
    return ~val, val


def parse_subjects(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))
