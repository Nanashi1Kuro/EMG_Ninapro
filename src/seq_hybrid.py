"""Two-path net: raw |EMG| + cluster synergy, then GRU and channel TF."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .fast import ema_proba, imu_sensor_rms
from .protocol import metrics, prepared_group, save_preds, standardize_channels
from .templates import fit_class_templates, minmax_rows


N_TEMPLATES_PER_CLASS = 2
MAX_TEMPLATES = 12 * N_TEMPLATES_PER_CLASS


def synergy_from_amp(x: np.ndarray) -> np.ndarray:
    """Spatial amplitude profile ≈ NMF r=1: min-max of per-channel mean |x|."""
    return minmax_rows(np.mean(np.abs(x), axis=2)).astype(np.float32)


def cluster_features(syn: np.ndarray, y: np.ndarray, train_mask: np.ndarray, k: int = 2):
    """Distances to per-class templates. Templates from train synergy only."""
    centers, _ = fit_class_templates(syn[train_mask], y[train_mask], k_per_class=k)
    d = np.linalg.norm(syn[:, None, :] - centers[None, :, :], axis=2)
    out = np.full((len(syn), MAX_TEMPLATES), 10.0, dtype=np.float32)
    n = min(centers.shape[0], MAX_TEMPLATES)
    out[:, :n] = d[:, :n]
    return out, centers


class DualSeqNet(nn.Module):
    def __init__(
        self,
        n_emg: int = 12,
        n_imu: int = 12,
        n_cluster: int = MAX_TEMPLATES,
        n_classes: int = 12,
        d_model: int = 64,
        n_gru: int = 2,
        n_tf: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_emg = n_emg
        self.stem = nn.Sequential(
            nn.Conv1d(n_emg * 2, 48, kernel_size=21, stride=4, padding=10),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(48, d_model, kernel_size=15, stride=2, padding=7),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            d_model,
            d_model,
            num_layers=n_gru,
            batch_first=True,
            dropout=dropout if n_gru > 1 else 0.0,
        )
        self.ch_stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=21, stride=4, padding=10),
            nn.GELU(),
            nn.Conv1d(32, d_model, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.syn_proj = nn.Linear(1, d_model)
        self.imu_proj = nn.Linear(1, d_model)
        self.clu_proj = nn.Linear(n_cluster, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        n_tok = 1 + n_emg + n_imu + 1
        self.pos = nn.Parameter(torch.randn(1, n_tok, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tf = nn.TransformerEncoder(layer, num_layers=n_tf)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_classes),
        )

    def forward(self, emg: torch.Tensor, syn: torch.Tensor, clu: torch.Tensor, imu: torch.Tensor):
        b, c, t = emg.shape
        raw_amp = torch.cat([emg, emg.abs()], dim=1)
        h = self.stem(raw_amp).transpose(1, 2)
        _, h_n = self.gru(h)
        gru_vec = h_n[-1]
        ch = self.ch_stem(emg.reshape(b * c, 1, t)).squeeze(-1).reshape(b, c, -1)
        ch = ch + self.syn_proj(syn.unsqueeze(-1))
        imu_tok = self.imu_proj(imu.unsqueeze(-1))
        clu_tok = self.clu_proj(clu).unsqueeze(1)
        z = torch.cat([self.cls.expand(b, -1, -1), ch, imu_tok, clu_tok], dim=1)
        z = z + self.pos[:, : z.size(1)]
        z = self.tf(z)[:, 0]
        return self.head(torch.cat([gru_vec, z], dim=-1))


def _mixup(emg, syn, clu, imu, y, alpha: float = 0.2):
    if alpha <= 0:
        return emg, syn, clu, imu, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(emg.size(0), device=emg.device)
    return (
        lam * emg + (1.0 - lam) * emg[idx],
        lam * syn + (1.0 - lam) * syn[idx],
        lam * clu + (1.0 - lam) * clu[idx],
        lam * imu + (1.0 - lam) * imu[idx],
        y,
        y[idx],
        lam,
    )


def _predict(model, emg, syn, clu, imu, device, batch=64):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(emg), batch):
            logits = model(
                torch.from_numpy(emg[i : i + batch]).to(device),
                torch.from_numpy(syn[i : i + batch]).to(device),
                torch.from_numpy(clu[i : i + batch]).to(device),
                torch.from_numpy(imu[i : i + batch]).to(device),
            )
            outs.append(logits.float().cpu())
    return torch.cat(outs, dim=0).numpy()


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def train_dual_seq(
    subject: int,
    group: str = "hand_wrist12",
    *,
    device: str = "cuda",
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 0,
    method: str = "dual_gru_tf",
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    data = prepared_group(subject, group)
    m_tr, m_te = data["masks"]["train"], data["masks"]["test"]
    x = data["x"]
    x_z, _, _, dead = standardize_channels(x, x[m_tr])
    syn = data.get("synergy")
    if syn is None:
        syn = synergy_from_amp(x)
    clu, _ = cluster_features(syn, data["y_idx"], m_tr, k=N_TEMPLATES_PER_CLASS)
    if "acc" in data:
        imu = imu_sensor_rms(data["acc"])
        mu = imu[m_tr].mean(axis=0, keepdims=True)
        sd = np.clip(imu[m_tr].std(axis=0, keepdims=True), 1e-6, None)
        imu = ((imu - mu) / sd).astype(np.float32)
    else:
        imu = np.zeros((len(x), 12), dtype=np.float32)

    y = data["y_idx"]
    emg_tr, syn_tr, clu_tr, imu_tr, y_tr = x_z[m_tr], syn[m_tr], clu[m_tr], imu[m_tr], y[m_tr]
    emg_te, syn_te, clu_te, imu_te, y_te = x_z[m_te], syn[m_te], clu[m_te], imu[m_te], y[m_te]
    y_raw = data["y"][m_te]

    model = DualSeqNet(
        n_emg=x_z.shape[1],
        n_imu=imu.shape[1],
        n_cluster=clu.shape[1],
        n_classes=data["n_classes"],
        n_gru=2,
        n_tf=2,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    use_amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(emg_tr),
            torch.from_numpy(syn_tr),
            torch.from_numpy(clu_tr),
            torch.from_numpy(imu_tr),
            torch.from_numpy(y_tr),
        ),
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(y_tr) > batch_size,
    )

    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for emg, sy, cl, im, yb in loader:
            emg, sy, cl, im, yb = (
                emg.to(device),
                sy.to(device),
                cl.to(device),
                im.to(device),
                yb.to(device),
            )
            emg, sy, cl, im, y1, y2, lam = _mixup(emg, sy, cl, im, yb)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(emg, sy, cl, im)
                loss = lam * crit(logits, y1) + (1.0 - lam) * crit(logits, y2)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

    logits = _predict(model, emg_te, syn_te, clu_te, imu_te, device)
    proba = _softmax(logits)
    pred = data["classes"][proba.argmax(1)]
    scores = metrics(y_raw, pred, vote_k=9)
    p_ema = ema_proba(proba, alpha=0.75)
    pred_ema = data["classes"][p_ema.argmax(1)]
    ema_scores = metrics(y_raw, pred_ema, vote_k=9)
    payload = {
        "method": np.array(method),
        "classes": data["classes"],
        "y_test": y_raw,
        "y_test_idx": y_te,
        "proba_test": proba,
        "dead": dead.astype(np.uint8),
    }
    save_preds(subject, group, method, payload)
    save_preds(
        subject,
        group,
        f"{method}_ema",
        {**payload, "method": np.array(f"{method}_ema"), "proba_test": p_ema},
    )
    base = {
        "subject": subject,
        "group": group,
        "n_classes": data["n_classes"],
        "n_fit": int(m_tr.sum()),
        "n_val": 0,
        "n_test": int(m_te.sum()),
        "n_time": int(x_z.shape[2]),
        "epochs_ran": epoch,
        "val_balanced_acc": float("nan"),
        "n_dead": int(dead.sum()),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    row = {
        **base,
        "method": method,
        "accuracy": scores["accuracy"],
        "balanced_acc": scores["balanced_acc"],
        "accuracy_vote": scores["accuracy_vote"],
        "balanced_acc_vote": scores["balanced_acc_vote"],
    }
    row_ema = {
        **base,
        "method": f"{method}_ema",
        "accuracy": ema_scores["accuracy"],
        "balanced_acc": ema_scores["balanced_acc"],
        "accuracy_vote": ema_scores["accuracy_vote"],
        "balanced_acc_vote": ema_scores["balanced_acc_vote"],
    }
    return [row, row_ema]
