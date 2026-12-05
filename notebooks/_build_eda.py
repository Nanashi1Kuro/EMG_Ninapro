#!/usr/bin/env python3
"""Generate notebooks/01_eda_ninapro_db3.ipynb."""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}


def md(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def code(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


nb.cells = [
    md(
        """
# Ninapro DB3 — EDA и подготовка к обучению

[Ninapro DB3](https://ninapro.hevs.ch/instructions/DB3.html) — sEMG, акселерометры, перчатка и сила **11 транрадиалных ампутантов**, до **49 движений + rest**.

Источник: Atzori et al., *Electromyography data for non-invasive naturally-controlled robotic hand prostheses*, Scientific Data, 2014.

Этот ноутбук:

1. Смотрит клинические метаданные и покрытие протокола.
2. Проверяет качество каналов и разметки.
3. Собирает окна 200 мс и признаки Hudgins TD + RMS.
4. Делает split по повторениям 2 и 5 (как в статье) и лёгкий baseline.
"""
    ),
    md("## 0. Импорты и пути"),
    code(
        """
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

%matplotlib inline
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.ninapro import (
    CHANNEL_NAMES,
    FS,
    INCOMPLETE_SUBJECTS,
    SUBJECTS,
    TEN_ELECTRODE_SUBJECTS,
    TEST_REPETITIONS,
    TRAIN_REPETITIONS,
    build_feature_table,
    class_counts,
    data_dir,
    dead_channel_mask,
    feature_names,
    inventory,
    load_exercise,
    load_subject,
    movement_name,
    preprocess_emg,
    processed_dir,
    window_emg,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["savefig.bbox"] = "tight"

DATA = data_dir(ROOT)
PROC = processed_dir(ROOT)
PROC.mkdir(parents=True, exist_ok=True)
print("ROOT", ROOT)
print("DATA", DATA)
print("n_mat", len(list(DATA.rglob("*.mat"))))
"""
    ),
    md(
        """
## 1. Что в DB3

| Параметр | Значение |
|---|---|
| Субъекты | 11 транрадиалных ампутантов (все мужчины) |
| Электроды | до 12 Delsys Trigno, 2 кГц |
| Повтор | 6 повторений, движение 5 с + rest 3 с |
| Exercise 1 (B) | 17 поз кисти/запястья |
| Exercise 2 (C) | 23 хвата и ADL |
| Exercise 3 (D) | 9 силовых паттернов |
| Метка для обучения | `restimulus` (сдвинутые границы) |
| Split статьи | test = повторения **2 и 5** |

Особые случаи из статьи и самих файлов:

- **S7, S8** — 10 электродов из‑за короткой культи (у S7 нули в flexor/extensor).
- **S1, S3, S10** — прервали протокол из‑за усталости/боли.
- **S3_E3** — в `.mat` поле `exercise=102`; берём номер из имени файла.
"""
    ),
    md("## 2. Клинические метаданные"),
    code(
        """
meta = SUBJECTS.copy()
meta["bmi"] = meta["weight_kg"] / (meta["height_cm"] / 100) ** 2
display(meta)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
sns.histplot(meta, x="age", bins=8, ax=axes[0], color="#3b6ea5")
axes[0].set_title("Возраст")
sns.barplot(meta, x="subject", y="remaining_forearm_pct", ax=axes[1], color="#3b6ea5")
axes[1].set_title("Остаток предплечья, %")
sns.scatterplot(
    meta, x="years_since_amputation", y="dash",
    size="remaining_forearm_pct", hue="amputated_hand", ax=axes[2], legend="brief",
)
axes[2].set_title("DASH vs годы после ампутации")
plt.tight_layout()
plt.show()
"""
    ),
    md("## 3. Инвентаризация файлов"),
    code(
        """
inv_path = PROC / "inventory.parquet"
if inv_path.exists():
    inv = pd.read_parquet(inv_path)
else:
    inv = inventory(ROOT)
    inv.to_parquet(inv_path, index=False)

inv["duration_min"] = inv["duration_s"] / 60
display(
    inv[["subject", "exercise", "file", "duration_min", "n_channels", "n_movements",
         "n_repetitions", "rest_frac", "dead_channels", "emg_rms_mean"]]
    .round(3)
)

pivot = inv.pivot(index="subject", columns="exercise", values="duration_min")
fig, ax = plt.subplots(figsize=(6, 4.2))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Blues", ax=ax)
ax.set_title("Длительность записи, мин")
ax.set_xlabel("exercise")
plt.show()
"""
    ),
    md(
        """
## 4. Покрытие движений

Глобальные классы: `0` rest, `1–17` exercise 1, `18–40` exercise 2, `41–49` exercise 3.
В части `.mat` `restimulus` уже в этой нумерации — загрузчик это учитывает.
"""
    ),
    code(
        """
counts_path = PROC / "class_counts.parquet"
if counts_path.exists():
    counts = pd.read_parquet(counts_path)
else:
    counts = class_counts(ROOT)
    counts.to_parquet(counts_path, index=False)

cov = (
    counts[counts["label"] > 0]
    .pivot_table(index="subject", columns="label", values="duration_s", aggfunc="sum", fill_value=0)
)
fig, ax = plt.subplots(figsize=(14, 4.2))
sns.heatmap(cov > 0, cbar=False, cmap="Blues", ax=ax)
ax.set_title("Есть ли класс у субъекта (без rest)")
ax.set_xlabel("global label")
plt.show()

missing = []
for subject in range(1, 12):
    have = set(counts.loc[(counts.subject == subject) & (counts.label > 0), "label"])
    miss = sorted(set(range(1, 50)) - have)
    if miss:
        missing.append({"subject": subject, "n_missing": len(miss), "missing": miss})
pd.DataFrame(missing)
"""
    ),
    code(
        """
rest = counts[counts.label == 0].groupby("subject")["duration_s"].sum()
move = counts[counts.label > 0].groupby("subject")["duration_s"].sum()
balance = pd.DataFrame({"rest_min": rest / 60, "move_min": move / 60})
balance["rest_frac"] = balance["rest_min"] / (balance["rest_min"] + balance["move_min"])
display(balance.round(2))

fig, ax = plt.subplots(figsize=(8, 3.6))
balance[["rest_min", "move_min"]].plot(kind="bar", stacked=True, ax=ax, color=["#9aa7b5", "#3b6ea5"])
ax.set_ylabel("минуты")
ax.set_title("Rest vs движение по субъектам")
ax.tick_params(axis="x", rotation=0)
plt.show()
"""
    ),
    md("## 5. Качество каналов"),
    code(
        """
ch_path = PROC / "channel_stats.parquet"
if ch_path.exists():
    ch = pd.read_parquet(ch_path)
else:
    rows = []
    for subject in range(1, 12):
        for rec in load_subject(subject, ROOT):
            dead = dead_channel_mask(rec.emg)
            rms = np.sqrt(np.mean(rec.emg ** 2, axis=0))
            for i, name in enumerate(CHANNEL_NAMES[: rec.n_channels]):
                rows.append(
                    dict(subject=rec.subject, exercise=rec.exercise, channel=i,
                         channel_name=name, rms=float(rms[i]), dead=bool(dead[i]))
                )
    ch = pd.DataFrame(rows)
    ch.to_parquet(ch_path, index=False)

dead_tbl = (
    ch.groupby(["subject", "channel_name"])["dead"].max()
    .unstack()
    .reindex(columns=CHANNEL_NAMES)
)
display(dead_tbl)

fig, ax = plt.subplots(figsize=(10, 4.2))
rms_med = ch.groupby(["subject", "channel_name"])["rms"].median().unstack().reindex(columns=CHANNEL_NAMES)
sns.heatmap(np.log10(rms_med.replace(0, np.nan)), ax=ax, cmap="mako")
ax.set_title("log10 RMS по каналам")
plt.show()
"""
    ),
    md(
        """
Мёртвые каналы лучше не «выбрасывать столбец у всех», а держать тензор 12 каналов
и маскировать нули. Иначе сломается единый input shape.
"""
    ),
    md("## 6. Сырой сигнал: rest vs движение"),
    code(
        """
def segment(rec, label, repetition=1, max_s=2.5):
    y = rec.labels
    r = rec.rerepetition
    idx = np.flatnonzero((y == label) & (r == repetition))
    if idx.size == 0:
        idx = np.flatnonzero(y == label)
    n = min(idx.size, int(max_s * FS))
    sl = slice(int(idx[0]), int(idx[0] + n))
    return rec.emg[sl], rec.stimulus[sl], rec.restimulus[sl]


rec = load_exercise(next(DATA.rglob("S2_E1_A1.mat")))
emg_bp = preprocess_emg(rec.emg)
examples = [(0, "Rest"), (6, "Fist"), (7, "Pointing index"), (13, "Wrist flexion")]

fig, axes = plt.subplots(len(examples), 1, figsize=(12, 8), sharex=False)
t0 = None
for ax, (lab, title) in zip(axes, examples):
    y = rec.labels
    r = rec.rerepetition
    idx = np.flatnonzero((y == lab) & (r == 1))
    if idx.size == 0:
        idx = np.flatnonzero(y == lab)
    sl = slice(int(idx[0]), int(idx[0] + 2 * FS))
    x = emg_bp[sl]
    t = np.arange(x.shape[0]) / FS
    for ch in range(min(8, x.shape[1])):
        ax.plot(t, x[:, ch] * 1e3 + ch * 0.15, lw=0.7, color=plt.cm.tab10(ch % 10))
    ax.set_title(f"S2 E1 — {title} (label={lab})")
    ax.set_ylabel("смещ. мВ")
axes[-1].set_xlabel("время, с")
plt.tight_layout()
plt.show()
"""
    ),
    md("## 7. Спектр и фильтрация"),
    code(
        """
from scipy.signal import welch

raw = rec.emg
filt = emg_bp
alive = np.flatnonzero(~dead_channel_mask(raw))
ch_i = int(alive[0])
f_raw, p_raw = welch(raw[:, ch_i], fs=FS, nperseg=FS)
f_f, p_f = welch(filt[:, ch_i], fs=FS, nperseg=FS)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].semilogy(f_raw, p_raw, label="preprocessed DB3", lw=1)
axes[0].semilogy(f_f, p_f, label="20–450 Hz + notch 50", lw=1)
axes[0].set_xlim(0, 500)
axes[0].set_xlabel("Hz")
axes[0].set_title(f"PSD, S2 E1, {CHANNEL_NAMES[ch_i]}")
axes[0].legend()

# envelope: rectified + 5 Hz lowpass-ish moving RMS
win = int(0.2 * FS)
rms_env = np.sqrt(pd.Series(filt[:, ch_i] ** 2).rolling(win, center=True, min_periods=1).mean()).to_numpy()
t = np.arange(min(len(rms_env), 30 * FS)) / FS
axes[1].plot(t, filt[: len(t), ch_i] * 1e3, lw=0.4, alpha=0.5, label="EMG")
axes[1].plot(t, rms_env[: len(t)] * 1e3, lw=1.4, label="RMS 200 ms")
axes[1].set_xlabel("с")
axes[1].set_ylabel("мВ")
axes[1].set_title("Огибающая")
axes[1].legend()
plt.tight_layout()
plt.show()
"""
    ),
    md("## 8. Stimulus vs restimulus"),
    code(
        """
n = min(rec.n_samples, 90 * FS)
t = np.arange(n) / FS
fig, ax = plt.subplots(figsize=(12, 3.2))
ax.plot(t, rec.stimulus[:n], lw=1.2, label="stimulus", drawstyle="steps-post")
ax.plot(t, rec.restimulus[:n], lw=1.0, label="restimulus", drawstyle="steps-post", alpha=0.85)
ax.set_xlabel("с")
ax.set_ylabel("локальный класс")
ax.set_title("S2 E1, первые 90 с: исходная и уточнённая разметка")
ax.legend()
plt.show()

disagree = float(np.mean(rec.stimulus != rec.restimulus))
print(f"доля сэмплов stimulus != restimulus: {disagree:.3f}")
"""
    ),
    md(
        """
## 9. Подготовка к обучению

Практичный протокол для классификации жестов:

1. Берём `restimulus` → глобальные классы 0..49.
2. Доп. полоса **20–450 Hz** (в репозитории уже есть Hampel по 50 Hz).
3. Окна **200 мс**, шаг **100 мс**, выкидываем окна со смешанной меткой.
4. Признаки на окно: **MAV, WL, ZC, SSC, RMS** × 12 каналов = 60 чисел.
5. Split: train = повторения `{1,3,4,6}`, test = `{2,5}`.
6. Rest доминирует по времени — для классификатора его обычно субдискретируют.

Не смешиваем субъектов в один iid-split, если цель — обобщение на нового ампутанта:
тогда нужен leave-one-subject-out. Ниже — within-subject split статьи.
"""
    ),
    code(
        """
feat_path = PROC / "features_td.parquet"
if feat_path.exists():
    feats = pd.read_parquet(feat_path)
    print("loaded", feat_path)
else:
    print("считаем признаки по всем субъектам...")
    feats = build_feature_table(ROOT, window_ms=200, step_ms=100, include_rest=True)
    feats.to_parquet(feat_path, index=False)

print(feats.shape)
display(feats[["subject", "exercise", "label", "label_name", "repetition", "split"]].head())
print(feats["split"].value_counts())
print("subjects", sorted(feats.subject.unique().tolist()))
print("n_classes", feats.label.nunique())
"""
    ),
    code(
        """
win_counts = feats.groupby(["subject", "split"]).size().unstack(fill_value=0)
display(win_counts)

cls = (
    feats[feats["split"].isin(["train", "test"])]
    .groupby(["label", "label_name", "split"])
    .size()
    .unstack(fill_value=0)
    .sort_index()
)
fig, ax = plt.subplots(figsize=(14, 3.8))
cls.plot(kind="bar", ax=ax, width=0.9, color=["#3b6ea5", "#d08a20"])
ax.set_title("Число окон по классам (train vs test)")
ax.set_xlabel("label")
ax.tick_params(axis="x", labelsize=7)
plt.show()
"""
    ),
    md("## 10. Распределение признаков (S2, без rest)"),
    code(
        """
s2 = feats[(feats.subject == 2) & (feats.label != 0) & (feats["split"].isin(["train", "test"]))]
feat_cols = feature_names()
sample_feats = ["mav_forearm_1", "rms_forearm_1", "wl_flexor_digitorum", "zc_extensor_digitorum"]

fig, axes = plt.subplots(2, 2, figsize=(10, 6))
for ax, col in zip(axes.ravel(), sample_feats):
    sns.kdeplot(data=s2, x=col, hue="split", common_norm=False, ax=ax)
    ax.set_title(col)
plt.tight_layout()
plt.show()

corr = s2[feat_cols].corr().abs()
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr, ax=ax, cmap="mako", xticklabels=False, yticklabels=False)
ax.set_title("Корреляции TD-признаков, S2")
plt.show()
"""
    ),
    md("## 11. Baseline: Linear SVM на S2, все 49 классов + rest с даунсемплом"),
    code(
        """
rng = np.random.default_rng(0)

def downsample_rest(df, factor=3):
    rest = df[df.label == 0]
    move = df[df.label != 0]
    n = min(len(rest), factor * max(1, move.label.value_counts().median().astype(int)))
    rest = rest.sample(n=n, random_state=0) if len(rest) > n else rest
    return pd.concat([move, rest], ignore_index=True)

s2_all = feats[(feats.subject == 2) & (feats["split"].isin(["train", "test"]))]
train = downsample_rest(s2_all[s2_all["split"] == "train"])
test = s2_all[s2_all["split"] == "test"]
Xtr, ytr = train[feat_cols].to_numpy(), train["label"].to_numpy()
Xte, yte = test[feat_cols].to_numpy(), test["label"].to_numpy()

clf = make_pipeline(
    StandardScaler(),
    LinearSVC(C=0.5, max_iter=4000, dual=False, random_state=0),
)
clf.fit(Xtr, ytr)
pred = clf.predict(Xte)
print("windows train/test", len(train), len(test))
print("accuracy", round(accuracy_score(yte, pred), 3))
print("balanced acc", round(balanced_accuracy_score(yte, pred), 3))
print(classification_report(yte, pred, zero_division=0)[:1500])
"""
    ),
    md("## 12. Что сохранено для обучения"),
    code(
        """
print("processed files:")
for p in sorted(PROC.glob("*")):
    print(f"  {p.name:28s} {p.stat().st_size/1e6:7.1f} MB")

print("\\nРекомендуемый вход модели:")
print("  features_td.parquet")
print("  X = колонки", feat_cols[:5], "...")
print("  y = label  (0 rest, 1-49 movements)")
print("  groups = subject   # для LOSO")
print("  split = train/test по repetition", TRAIN_REPETITIONS, TEST_REPETITIONS)
print("\\nСледующий шаг: классификатор / сеть на окнах, LOSO и анализ S1/S3/S10.")
"""
    ),
    md(
        """
### Замечания перед обучением

- Не используйте `stimulus` как основную метку — берите `restimulus`.
- S1 не доделал хваты (есть только 18–29), S10 почти без exercise 3, S7 имеет нулевые каналы 9–10.
- Acc (36 осей) можно добавить как вторую модальность; glove в exercise 3 нет.
- Для DL удобнее сырые окна `(N, 400, 12)` вместо TD, но их лучше генерировать на лету, не хранить все в RAM.
"""
    ),
]

out = Path(__file__).with_name("01_eda_ninapro_db3.ipynb")
nbf.write(nb, out)
print("wrote", out)
