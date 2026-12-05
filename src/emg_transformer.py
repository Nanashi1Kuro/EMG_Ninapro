"""sEMG Time×Channel Conv-Transformer.

Each electrode keeps several time tokens (not AdaptiveAvgPool→1).
Optional synergy channel bias and channel-dropout augmentation.
Early-stop on the validation repetition, never on test.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import balanced_accuracy_score

from .protocol import (
    metrics,
    prepared_group,
    save_preds,
    slice_split,
    standardize_channels,
    stratified_holdout,
)


class TimeChannelTransformer(nn.Module):
    def __init__(
        self,
        n_channels: int = 12,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        n_classes: int = 8,
        dropout: float = 0.2,
        n_time: int = 8,
        use_synergy: bool = False,
    ):
        super().__init__()
        self.n_time = n_time
        self.use_synergy = use_synergy
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=21, stride=4, padding=10),
            nn.GELU(),
            nn.Conv1d(32, d_model, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(n_time),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_ch = nn.Parameter(torch.randn(1, n_channels, 1, d_model) * 0.02)
        self.pos_t = nn.Parameter(torch.randn(1, 1, n_time, d_model) * 0.02)
        if use_synergy:
            self.syn_proj = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor, synergy: torch.Tensor | None = None) -> torch.Tensor:
        b, c, t = x.shape
        h = self.stem(x.reshape(b * c, 1, t))
        h = h.transpose(1, 2).reshape(b, c, self.n_time, -1)
        if self.use_synergy and synergy is not None:
            h = h + self.syn_proj(synergy.unsqueeze(-1)).unsqueeze(2)
        h = h + self.pos_ch[:, :c] + self.pos_t
        tok = h.reshape(b, c * self.n_time, -1)
        z = torch.cat([self.cls.expand(b, -1, -1), tok], dim=1)
        z = self.encoder(z)
        return self.head(z[:, 0])


def _augment(x: torch.Tensor, channel_drop: float = 0.25) -> torch.Tensor:
    scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.8, 1.25)
    noise = torch.randn_like(x) * 0.03
    x = x * scale + noise
    if channel_drop > 0:
        keep = torch.rand(x.size(0), x.size(1), 1, device=x.device) > channel_drop
        idx = torch.randint(0, x.size(1), (x.size(0), 1, 1), device=x.device)
        keep.scatter_(1, idx, True)
        x = x * keep.to(x.dtype)
    return x


def _predict_logits(model, x, synergy, device, batch=256):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i : i + batch]).to(device)
            if synergy is not None:
                sb = torch.from_numpy(synergy[i : i + batch]).to(device)
                outs.append(model(xb, sb).cpu())
            else:
                outs.append(model(xb).cpu())
    return torch.cat(outs, dim=0).numpy()


def train_subject(
    subject: int,
    group: str,
    *,
    n_time: int = 8,
    use_synergy: bool = False,
    channel_drop: float = 0.25,
    device: str | torch.device = "cuda",
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 8e-4,
    vote_k: int = 5,
    seed: int = 0,
    method: str | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    data = prepared_group(subject, group)
    method = method or (
        f"convt_t{n_time}"
        + ("_syn" if use_synergy else "")
        + ("_cdrop" if channel_drop > 0 else "")
    )

    x_fit, y_fit, _ = slice_split(data, "fit")
    x_val, y_val, _ = slice_split(data, "val")
    x_te, y_te, y_te_raw = slice_split(data, "test")
    syn = data["synergy"] if use_synergy else None
    syn_fit = data["synergy"][data["masks"]["fit"]] if use_synergy else None
    syn_val = data["synergy"][data["masks"]["val"]] if use_synergy else None
    syn_te = data["synergy"][data["masks"]["test"]] if use_synergy else None

    model = TimeChannelTransformer(
        n_channels=x_fit.shape[1],
        n_classes=data["n_classes"],
        n_time=n_time,
        use_synergy=use_synergy,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    tensors = [torch.from_numpy(x_fit), torch.from_numpy(y_fit)]
    if syn_fit is not None:
        tensors.append(torch.from_numpy(syn_fit))
    loader = DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=True)

    best_state, best_val, bad = None, -1.0, 0
    epoch = 0
    has_val = len(y_val) > 0 and len(np.unique(y_val)) >= 2
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            xb, yb = batch[0].to(device), batch[1].to(device)
            sb = batch[2].to(device) if len(batch) > 2 else None
            xb = _augment(xb, channel_drop=channel_drop)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb, sb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        if has_val:
            logits_val = _predict_logits(model, x_val, syn_val, device)
            val_score = float(balanced_accuracy_score(y_val, logits_val.argmax(1)))
        else:
            logits_fit = _predict_logits(model, x_fit, syn_fit, device)
            val_score = float(balanced_accuracy_score(y_fit, logits_fit.argmax(1)))
        if val_score > best_val:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 8:
                break

    model.load_state_dict(best_state)
    logits_te = _predict_logits(model, x_te, syn_te, device)
    pred_idx = logits_te.argmax(1)
    pred_lab = data["classes"][pred_idx]
    scores = metrics(y_te_raw, pred_lab, vote_k=vote_k)

    logits_val = _predict_logits(model, x_val, syn_val, device) if len(x_val) else np.zeros((0, data["n_classes"]))
    payload = {
        "method": np.array(method),
        "classes": data["classes"],
        "y_test": y_te_raw,
        "y_test_idx": y_te,
        "proba_test": _softmax(logits_te),
        "y_val": data["y"][data["masks"]["val"]],
        "y_val_idx": y_val,
        "proba_val": _softmax(logits_val) if len(logits_val) else np.zeros((0, data["n_classes"]), np.float32),
        "dead": data["dead"].astype(np.uint8),
    }
    save_preds(subject, group, method, payload)

    row = {
        "subject": subject,
        "group": group,
        "method": method,
        "n_classes": data["n_classes"],
        "n_fit": int(len(y_fit)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_te)),
        "n_time": n_time,
        "epochs_ran": epoch,
        "val_balanced_acc": float(best_val),
        "n_dead": int(data["dead"].sum()),
        "accuracy": scores["accuracy"],
        "balanced_acc": scores["balanced_acc"],
        "accuracy_vote": scores["accuracy_vote"],
        "balanced_acc_vote": scores["balanced_acc_vote"],
    }
    return row


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def run_pretrain_finetune(
    subject: int,
    source_group: str,
    target_group: str,
    *,
    n_time: int = 8,
    channel_drop: float = 0.25,
    device: str | torch.device = "cuda",
    seed: int = 0,
) -> dict:
    """Within-subject: pretrain encoder on `source_group`, finetune on `target_group`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    data_s = prepared_group(subject, source_group)
    encoder = TimeChannelTransformer(
        n_channels=data_s["x_z"].shape[1],
        n_classes=data_s["n_classes"],
        n_time=n_time,
        use_synergy=False,
    ).to(device)
    encoder.load_state_dict(_train_encoder(encoder, data_s, device, n_time, channel_drop, epochs=25, lr=8e-4))

    data = prepared_group(subject, target_group)
    model = TimeChannelTransformer(
        n_channels=data["x_z"].shape[1],
        n_classes=data["n_classes"],
        n_time=n_time,
        use_synergy=False,
    ).to(device)
    skipped = {"head.2.weight", "head.2.bias"}
    model.load_state_dict(
        {k: v for k, v in encoder.state_dict().items() if k not in skipped},
        strict=False,
    )
    method = f"ft_{source_group}_to_{target_group}"
    return _finetune(model, data, subject, target_group, method, device, channel_drop, epochs=25, lr=3e-4)


def _train_encoder(model, data, device, n_time, channel_drop, epochs, lr):
    x_fit, y_fit, _ = slice_split(data, "fit")
    x_val, y_val, _ = slice_split(data, "val")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit)),
        batch_size=64,
        shuffle=True,
    )
    best_state, best_val, bad = None, -1.0, 0
    has_val = len(y_val) > 0 and len(np.unique(y_val)) >= 2
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = _augment(xb, channel_drop=channel_drop)
            opt.zero_grad(set_to_none=True)
            crit(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if has_val:
            logits = _predict_logits(model, x_val, None, device)
            score = float(balanced_accuracy_score(y_val, logits.argmax(1)))
        else:
            logits = _predict_logits(model, x_fit, None, device)
            score = float(balanced_accuracy_score(y_fit, logits.argmax(1)))
        if score > best_val:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 6:
                break
    return best_state


def _finetune(model, data, subject, group, method, device, channel_drop, epochs, lr):
    x_fit, y_fit, _ = slice_split(data, "fit")
    x_val, y_val, _ = slice_split(data, "val")
    x_te, y_te, y_te_raw = slice_split(data, "test")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit)),
        batch_size=64,
        shuffle=True,
    )
    best_state, best_val, bad, epoch = None, -1.0, 0, 0
    has_val = len(y_val) > 0 and len(np.unique(y_val)) >= 2
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = _augment(xb, channel_drop=channel_drop)
            opt.zero_grad(set_to_none=True)
            crit(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if has_val:
            score = float(balanced_accuracy_score(y_val, _predict_logits(model, x_val, None, device).argmax(1)))
        else:
            score = float(balanced_accuracy_score(y_fit, _predict_logits(model, x_fit, None, device).argmax(1)))
        if score > best_val:
            best_val, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(best_state)
    logits_te = _predict_logits(model, x_te, None, device)
    pred_lab = data["classes"][logits_te.argmax(1)]
    scores = metrics(y_te_raw, pred_lab)
    logits_val = _predict_logits(model, x_val, None, device) if len(x_val) else np.zeros((0, data["n_classes"]))
    save_preds(
        subject,
        group,
        method,
        {
            "method": np.array(method),
            "classes": data["classes"],
            "y_test": y_te_raw,
            "y_test_idx": y_te,
            "proba_test": _softmax(logits_te),
            "y_val": data["y"][data["masks"]["val"]],
            "y_val_idx": y_val,
            "proba_val": _softmax(logits_val) if len(logits_val) else np.zeros((0, data["n_classes"]), np.float32),
            "dead": data["dead"].astype(np.uint8),
        },
    )
    return {
        "subject": subject,
        "group": group,
        "method": method,
        "n_classes": data["n_classes"],
        "n_fit": int(len(y_fit)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_te)),
        "n_time": model.n_time,
        "epochs_ran": epoch,
        "val_balanced_acc": float(best_val),
        "n_dead": int(data["dead"].sum()),
        "accuracy": scores["accuracy"],
        "balanced_acc": scores["balanced_acc"],
        "accuracy_vote": scores["accuracy_vote"],
        "balanced_acc_vote": scores["balanced_acc_vote"],
    }


class ConvFormer(nn.Module):
    """Factorized Conv-Transformer: temporal attention per electrode, then channel attention."""

    def __init__(
        self,
        n_channels: int = 12,
        d_model: int = 64,
        n_heads: int = 4,
        n_time_layers: int = 2,
        n_chan_layers: int = 2,
        n_classes: int = 4,
        dropout: float = 0.15,
        max_time: int = 64,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=31, stride=4, padding=15),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Conv1d(32, d_model, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        c_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward=d_model * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.chan_enc = nn.TransformerEncoder(c_layer, num_layers=n_chan_layers)
        self.time_score = nn.Linear(d_model, 1)
        self.chan_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_c = nn.Parameter(torch.randn(1, n_channels + 1, d_model) * 0.02)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t = x.shape
        h = self.stem(x.reshape(b * c, 1, t)).transpose(1, 2)
        w = torch.softmax(self.time_score(h), dim=1)
        h = (w * h).sum(dim=1).reshape(b, c, -1)
        z = torch.cat([self.chan_cls.expand(b, -1, -1), h], dim=1) + self.pos_c[:, : c + 1]
        z = self.chan_enc(z)
        return self.head(z[:, 0])


class EMGIMUFormer(nn.Module):
    """EMG channel tokens + one token per IMU axis (RMS)."""

    def __init__(self, n_emg: int = 12, n_acc: int = 36, d_model: int = 64, n_time: int = 8, n_classes: int = 4, dropout: float = 0.15):
        super().__init__()
        self.n_emg = n_emg
        self.n_time = n_time
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=21, stride=4, padding=10),
            nn.GELU(),
            nn.Conv1d(32, d_model, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(n_time),
        )
        n_tok = n_emg * n_time + n_acc
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, n_tok + 1, d_model) * 0.02)
        self.acc_proj = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, 4, dim_feedforward=d_model * 4, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emg, acc = x[:, : self.n_emg], x[:, self.n_emg :]
        b, c, t = emg.shape
        h = self.stem(emg.reshape(b * c, 1, t)).transpose(1, 2).reshape(b, c * self.n_time, -1)
        acc_tok = self.acc_proj(torch.sqrt(acc.pow(2).mean(dim=-1, keepdim=True)))
        z = torch.cat([self.cls.expand(b, -1, -1), h, acc_tok], dim=1)
        z = z + self.pos[:, : z.size(1)]
        z = self.encoder(z)
        return self.head(z[:, 0])


def _mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[idx], y, y[idx], lam


def train_convformer(
    subject: int,
    group: str,
    *,
    use_acc: bool = False,
    device: str | torch.device = "cuda",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    vote_k: int = 9,
    seed: int = 0,
    channel_drop: float = 0.1,
    mixup_alpha: float = 0.2,
    method: str | None = None,
) -> dict:
    """Train on official train reps 1,3,4,6 for a fixed epoch budget. No test-set model selection."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    data = prepared_group(subject, group)
    method = method or ("t8_full_imu" if use_acc else "t8_full")
    m_tr, m_te = data["masks"]["train"], data["masks"]["test"]
    x = data["x"]
    n_time = 8
    if use_acc:
        if "acc" not in data:
            raise RuntimeError(f"No ACC for S{subject}")
        x = np.concatenate([data["x"], data["acc"]], axis=1)
    x_z, _, _, dead = standardize_channels(x, x[m_tr])
    y = data["y_idx"]
    x_fit, y_fit = x_z[m_tr], y[m_tr]
    x_te, y_te = x_z[m_te], y[m_te]
    y_te_raw = data["y"][m_te]

    if use_acc:
        model = EMGIMUFormer(n_classes=data["n_classes"], n_time=8).to(device)
        n_time = 8
    else:
        model = TimeChannelTransformer(
            n_channels=x_fit.shape[1],
            n_classes=data["n_classes"],
            n_time=n_time,
            use_synergy=False,
            dropout=0.15,
        ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit)),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(y_fit) > batch_size,
    )

    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = _augment(xb, channel_drop=channel_drop)
            xb, y1, y2, lam = _mixup(xb, yb, mixup_alpha)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = lam * crit(logits, y1) + (1.0 - lam) * crit(logits, y2)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

    logits_te = _predict_logits(model, x_te, None, device)
    pred_lab = data["classes"][logits_te.argmax(1)]
    scores = metrics(y_te_raw, pred_lab, vote_k=vote_k)
    save_preds(
        subject,
        group,
        method,
        {
            "method": np.array(method),
            "classes": data["classes"],
            "y_test": y_te_raw,
            "y_test_idx": y_te,
            "proba_test": _softmax(logits_te),
            "dead": dead.astype(np.uint8),
        },
    )
    return {
        "subject": subject,
        "group": group,
        "method": method,
        "n_classes": data["n_classes"],
        "n_fit": int(len(y_fit)),
        "n_val": 0,
        "n_test": int(len(y_te)),
        "n_time": n_time,
        "epochs_ran": epoch,
        "val_balanced_acc": float("nan"),
        "n_dead": int(dead.sum()),
        "accuracy": scores["accuracy"],
        "balanced_acc": scores["balanced_acc"],
        "accuracy_vote": scores["accuracy_vote"],
        "balanced_acc_vote": scores["balanced_acc_vote"],
    }
