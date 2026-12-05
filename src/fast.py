"""Fast models: LDA/MLP/tiny CNN, EMA, reject, cascade."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .ninapro import hudgins_td
from .protocol import load_preds, metrics, prepared_group, save_preds


def ema_proba(proba: np.ndarray, alpha: float = 0.7) -> np.ndarray:
    """Causal exponential smoothing of class probabilities. alpha=weight on history."""
    out = np.empty_like(proba)
    out[0] = proba[0]
    for i in range(1, len(proba)):
        out[i] = alpha * out[i - 1] + (1.0 - alpha) * proba[i]
    return out


def hold_previous(pred: np.ndarray, hold: np.ndarray) -> np.ndarray:
    """Where `hold` is True, copy the last emitted label (first sample stays)."""
    out = pred.copy()
    for i in range(1, len(out)):
        if hold[i]:
            out[i] = out[i - 1]
    return out


def reject_mask(proba: np.ndarray, tau: float = 0.5) -> np.ndarray:
    return proba.max(axis=1) < tau


def cascade_proba(p_fast: np.ndarray, p_slow: np.ndarray, margin: float = 0.15) -> np.ndarray:
    """Use fast model when top-1 − top-2 ≥ margin, else slow."""
    part = np.partition(p_fast, -2, axis=1)
    gap = part[:, -1] - part[:, -2]
    use_fast = gap >= margin
    out = p_slow.copy()
    out[use_fast] = p_fast[use_fast]
    return out, use_fast


def imu_sensor_rms(acc: np.ndarray) -> np.ndarray:
    """Per-sensor RMS of 3-axis IMU. acc (n, 36, T) or (n, 36) → (n, 12)."""
    if acc.ndim == 3:
        rms = np.sqrt(np.mean(acc * acc, axis=2))
    else:
        rms = acc
    n, d = rms.shape
    if d % 3:
        return rms.astype(np.float32)
    axes = rms.reshape(n, d // 3, 3)
    return np.sqrt(np.mean(axes * axes, axis=2)).astype(np.float32)


def window_mav(x: np.ndarray) -> np.ndarray:
    """Mean absolute value over channels and time. x (n, C, T)."""
    return np.mean(np.abs(x), axis=(1, 2)).astype(np.float32)


def td_imu_features(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TD EMG + 12-D IMU RMS + window MAV. Returns (n, F), y_idx, raw labels."""
    emg = data["x"]
    td = hudgins_td(np.transpose(emg, (0, 2, 1)))
    if "acc" not in data:
        raise RuntimeError("No ACC")
    imu = imu_sensor_rms(data["acc"])
    mav = window_mav(emg)[:, None]
    feats = np.concatenate([td, imu, mav], axis=1).astype(np.float32)
    return feats, data["y_idx"], data["y"]


def _row(subject, group, method, data, y_true, pred, n_fit, extra=None):
    scores = metrics(y_true, pred, vote_k=9)
    row = {
        "subject": subject,
        "group": group,
        "method": method,
        "n_classes": data["n_classes"],
        "n_fit": n_fit,
        "n_val": 0,
        "n_test": int(len(y_true)),
        "n_time": 0,
        "epochs_ran": extra.pop("epochs_ran", 0) if extra else 0,
        "val_balanced_acc": extra.pop("val_balanced_acc", np.nan) if extra else np.nan,
        "n_dead": int(data["dead"].sum()),
        "accuracy": scores["accuracy"],
        "balanced_acc": scores["balanced_acc"],
        "accuracy_vote": scores["accuracy_vote"],
        "balanced_acc_vote": scores["balanced_acc_vote"],
    }
    if extra:
        row.update(extra)
    return row


def _dump(subject, group, method, data, y_te, p_te, y_te_raw):
    save_preds(
        subject,
        group,
        method,
        {
            "method": np.array(method),
            "classes": data["classes"],
            "y_test": y_te_raw,
            "y_test_idx": y_te,
            "proba_test": p_te.astype(np.float32),
            "dead": data["dead"].astype(np.uint8),
        },
    )


def run_lda_td_imu(subject: int, group: str) -> dict:
    data = prepared_group(subject, group)
    feats, y, y_raw = td_imu_features(data)
    m_tr, m_te = data["masks"]["train"], data["masks"]["test"]
    clf = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())
    clf.fit(feats[m_tr], y[m_tr])
    p_te = clf.predict_proba(feats[m_te]).astype(np.float32)
    pred = data["classes"][p_te.argmax(1)]
    _dump(subject, group, "lda_td_imu", data, y[m_te], p_te, y_raw[m_te])
    return _row(subject, group, "lda_td_imu", data, y_raw[m_te], pred, int(m_tr.sum()))


def run_mlp_td_imu(subject: int, group: str, seed: int = 0) -> dict:
    data = prepared_group(subject, group)
    feats, y, y_raw = td_imu_features(data)
    m_tr, m_te = data["masks"]["train"], data["masks"]["test"]
    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            max_iter=250,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.15,
        ),
    )
    clf.fit(feats[m_tr], y[m_tr])
    p_te = clf.predict_proba(feats[m_te]).astype(np.float32)
    pred = data["classes"][p_te.argmax(1)]
    _dump(subject, group, "mlp_td_imu", data, y[m_te], p_te, y_raw[m_te])
    return _row(subject, group, "mlp_td_imu", data, y_raw[m_te], pred, int(m_tr.sum()))


class TinySENet(nn.Module):
    """Depthwise-cheap 1D CNN + squeeze-excite + 12 IMU tokens. No Transformer."""

    def __init__(self, n_emg: int = 12, n_classes: int = 4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_emg, 32, kernel_size=21, stride=4, padding=10),
            nn.GELU(),
            nn.Conv1d(32, 32, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
        )
        self.se = nn.Sequential(
            nn.Linear(32, 8),
            nn.GELU(),
            nn.Linear(8, 32),
            nn.Sigmoid(),
        )
        self.imu = nn.Linear(12, 16)
        self.head = nn.Sequential(
            nn.Linear(32 + 16, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, n_classes),
        )

    def forward(self, emg: torch.Tensor, imu12: torch.Tensor) -> torch.Tensor:
        h = self.conv(emg)
        w = self.se(h.mean(dim=-1))
        h = (h * w.unsqueeze(-1)).mean(dim=-1)
        z = torch.cat([h, self.imu(imu12)], dim=1)
        return self.head(z)


def run_tiny_cnn(
    subject: int,
    group: str,
    *,
    device: str = "cuda",
    epochs: int = 20,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    data = prepared_group(subject, group)
    m_tr, m_te = data["masks"]["train"], data["masks"]["test"]
    emg, acc = data["x_z"], data["acc_z"]
    imu = imu_sensor_rms(acc)
    y = data["y_idx"]
    model = TinySENet(n_emg=emg.shape[1], n_classes=data["n_classes"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-2)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(emg[m_tr]),
            torch.from_numpy(imu[m_tr]),
            torch.from_numpy(y[m_tr]),
        ),
        batch_size=128,
        shuffle=True,
        drop_last=False,
    )
    model.train()
    for _ in range(epochs):
        for xb, ib, yb in loader:
            xb, ib, yb = xb.to(device), ib.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb, ib), yb)
            loss.backward()
            opt.step()

    def _proba(emg_np, imu_np):
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(emg_np), 256):
                logits = model(
                    torch.from_numpy(emg_np[i : i + 256]).to(device),
                    torch.from_numpy(imu_np[i : i + 256]).to(device),
                )
                outs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    p_tr = _proba(emg[m_tr], imu[m_tr])
    p_te = _proba(emg[m_te], imu[m_te])
    pred = data["classes"][p_te.argmax(1)]
    save_preds(
        subject,
        group,
        "tiny_cnn",
        {
            "method": np.array("tiny_cnn"),
            "classes": data["classes"],
            "y_test": data["y"][m_te],
            "y_test_idx": y[m_te],
            "proba_test": p_te,
            "proba_train": p_tr,
            "y_train_idx": y[m_tr],
            "dead": data["dead"].astype(np.uint8),
        },
    )
    return _row(
        subject,
        group,
        "tiny_cnn",
        data,
        data["y"][m_te],
        pred,
        int(m_tr.sum()),
        extra={"epochs_ran": epochs},
    )


def run_distill_mlp(subject: int, group: str, teacher: str = "tiny_cnn", seed: int = 0) -> dict:
    """MLP on TD+IMU distilled from teacher train probabilities."""
    data = prepared_group(subject, group)
    blob = load_preds(subject, group, teacher)
    if blob is None or "proba_train" not in blob:
        raise RuntimeError(f"Need {teacher} train proba for distill")
    feats, y, y_raw = td_imu_features(data)
    m_tr, m_te = data["masks"]["train"], data["masks"]["test"]
    p_tr = blob["proba_train"]
    soft = (y[m_tr] + 0)  # hard labels; mix via sample_weight on teacher argmax? use stacked features
    # sklearn MLP has no KL; train on teacher hard labels if confident, else true labels
    conf = p_tr.max(axis=1)
    y_dist = np.where(conf >= 0.45, p_tr.argmax(1), y[m_tr])
    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=250,
            random_state=seed,
            early_stopping=True,
            validation_fraction=0.12,
        ),
    )
    clf.fit(feats[m_tr], y_dist)
    p_te = clf.predict_proba(feats[m_te]).astype(np.float32)
    method = f"mlp_distill_{teacher}"
    pred = data["classes"][p_te.argmax(1)]
    _dump(subject, group, method, data, y[m_te], p_te, y_raw[m_te])
    _ = soft
    return _row(subject, group, method, data, y_raw[m_te], pred, int(m_tr.sum()))


def postprocess_from_preds(
    subject: int,
    group: str,
    method: str,
    *,
    alpha: float = 0.75,
    tau: float = 0.5,
    mav_frac: float = 0.25,
) -> list[dict]:
    """EMA, reject-hold, onset-hold on an already saved method."""
    data = prepared_group(subject, group)
    blob = load_preds(subject, group, method)
    if blob is None:
        raise RuntimeError(f"missing preds {method}")
    p = blob["proba_test"]
    y_raw = blob["y_test"]
    classes = blob["classes"]
    m_tr, m_te = data["masks"]["train"], data["masks"]["test"]
    n_fit = int(m_tr.sum())
    rows = []

    p_ema = ema_proba(p, alpha=alpha)
    pred_ema = classes[p_ema.argmax(1)]
    save_preds(
        subject,
        group,
        f"{method}_ema",
        {**{k: blob[k] for k in blob if k != "proba_test"}, "method": np.array(f"{method}_ema"), "proba_test": p_ema},
    )
    rows.append(_row(subject, group, f"{method}_ema", data, y_raw, pred_ema, n_fit))

    pred_raw = classes[p.argmax(1)]
    pred_rej = hold_previous(pred_raw, reject_mask(p, tau=tau))
    rows.append(_row(subject, group, f"{method}_reject", data, y_raw, pred_rej, n_fit))

    mav = window_mav(data["x"])
    thresh = float(np.median(mav[m_tr]) * mav_frac)
    pred_on = hold_previous(pred_raw, mav[m_te] < thresh)
    rows.append(
        _row(
            subject,
            group,
            f"{method}_onset",
            data,
            y_raw,
            pred_on,
            n_fit,
            extra={"val_balanced_acc": thresh},
        )
    )
    pred_combo = hold_previous(classes[p_ema.argmax(1)], reject_mask(p_ema, tau=tau) | (mav[m_te] < thresh))
    rows.append(_row(subject, group, f"{method}_ema_rej", data, y_raw, pred_combo, n_fit))
    return rows


def run_cascade(subject: int, group: str, fast: str, slow: str, margin: float = 0.15) -> dict:
    data = prepared_group(subject, group)
    a, b = load_preds(subject, group, fast), load_preds(subject, group, slow)
    if a is None or b is None:
        raise RuntimeError(f"cascade needs {fast} and {slow}")
    p, used = cascade_proba(a["proba_test"], b["proba_test"], margin=margin)
    y_raw = b["y_test"]
    pred = b["classes"][p.argmax(1)]
    name = f"cascade_{fast}+{slow}"
    _dump(subject, group, name, data, b["y_test_idx"], p, y_raw)
    return _row(
        subject,
        group,
        name,
        data,
        y_raw,
        pred,
        int(data["masks"]["train"].sum()),
        extra={"val_balanced_acc": float(used.mean())},
    )
