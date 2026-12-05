#!/usr/bin/env python3
"""Generate notebooks/03_template_clustering.ipynb."""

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
        r"""
# Правильная кластеризация sEMG: шаблоны по классам

Прошлый ноутбук смешивал все жесты в один K-Means и потом вешал majority vote. Так в рабочих китайских пайплайнах **не делают**.

Рабочая схема (Zheng, Li, Zhang, Du — Fuzhou University, *Front. Neurosci.* 2022; плюс NMF-синергии *Sensors/PMC* 2019):

1. Выкинуть rest, взять **активный сегмент**.
2. Окно 200 мс → огибающая → **NMF r=1** = пространственный профиль каналов (это почти RMS/MAV по каналам, min-max на окно).
3. **K-Means внутри каждого жеста** (центроид инициализируют средним класса) → шаблон + 30 ближайших окон.
4. Классификация: ближайший шаблон или KNN по представителям.
5. В статьях не 49 классов, а **4 / 8 / 12** повседневных жестов. На этом и получают 68–83%.

GMM «как классификатор» у Chan & Englehart — тоже per-class, не одна смесь на все жесты.
"""
    ),
    md("## 0. Данные"),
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
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score

%matplotlib inline
warnings.filterwarnings("ignore")

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.ninapro import processed_dir, movement_name
from src.templates import (
    GROUPS,
    result_row,
    run_class_kmeans,
    run_knn_representatives,
    run_nearest_centroid,
    subject_xy,
    synergy_from_rms,
    SYN_COLS,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

PROC = processed_dir(ROOT)
syn_path = PROC / "synergy.parquet"
if syn_path.exists():
    feats = pd.read_parquet(syn_path)
    print("loaded envelope synergy", syn_path)
else:
    from src.templates import build_synergy_table
    print("считаем огибающую + NMF r=1 synergy...")
    feats = build_synergy_table()
    feats.to_parquet(syn_path, index=False)
feats = feats[feats["split"].isin(["train", "test"])].copy()
print(feats.shape, feats.columns[:8].tolist())
print({k: len(v) for k, v in GROUPS.items()})
"""
    ),
    md(
        """
## 1. Почему прошлый K-Means не взлетел

Синергия (12 чисел RMS) у разных жестов **разделена по классам**. Если кластеризовать всё сразу на 50 сферических сгустков, жесты перекрываются и центроиды едут в кашу. Китайский трюк: один (или несколько) центроид **на жест**, метка известна с train.
"""
    ),
    code(
        """
s2 = feats[(feats.subject == 2) & (feats.label.isin(GROUPS["isometric8"])) & (feats.split == "train")]
syn_cols = [c for c in SYN_COLS if c in s2.columns]
syn = s2[syn_cols].to_numpy() if syn_cols else synergy_from_rms(s2)
z = PCA(n_components=2, random_state=0).fit_transform(syn)
mu = []
lab_mu = []
for lab in GROUPS["isometric8"]:
    m = syn[s2.label.to_numpy() == lab].mean(0)
    mu.append(m)
    lab_mu.append(lab)
z_mu = PCA(n_components=2, random_state=0).fit(syn).transform(np.vstack(mu))

fig, ax = plt.subplots(figsize=(7.2, 5.2))
sc = ax.scatter(z[:, 0], z[:, 1], c=s2.label, s=8, cmap="tab10", alpha=0.7, linewidths=0)
ax.scatter(z_mu[:, 0], z_mu[:, 1], c=lab_mu, s=140, cmap="tab10", marker="X", edgecolors="k", linewidths=0.6)
ax.set_title("S2, 8 isometric: synergy PCA, X = шаблон класса")
plt.colorbar(sc, ax=ax, label="label")
plt.show()
"""
    ),
    md("## 2. Протокол Zheng: synergy + шаблон класса, все субъекты"),
    code(
        """
rows = []
examples = {}
methods = [
    ("centroid", lambda *a, **k: run_nearest_centroid(*a, metric="euclidean", **k)),
    ("kmeans3", lambda *a, **k: run_class_kmeans(*a, k_per_class=3, **k)),
    ("knn30", lambda *a, **k: run_knn_representatives(*a, n_per_class=30, n_neighbors=5, **k)),
]

for group_name, labels in GROUPS.items():
    for subject in range(1, 12):
        try:
            xtr, ytr, xte, yte = subject_xy(feats, subject, labels)
        except ValueError:
            continue
        if len(np.unique(ytr)) < 2 or len(yte) == 0:
            continue
        meta = dict(subject=subject, group=group_name, n_classes=len(np.unique(ytr)), n_train=len(ytr), n_test=len(yte))
        for name, fn in methods:
            res = fn(xtr, ytr, xte, yte, **meta)
            rows.append(result_row(res))
            if subject == 2 and group_name == "isometric8" and name == "centroid":
                examples["s2_iso"] = res

results = pd.DataFrame(rows)
results.to_parquet(PROC / "template_results.parquet", index=False)
pivot = results[results.method == "centroid_euclidean"].pivot_table(
    index="subject", columns="group", values="balanced_acc"
)
display(pivot.round(3))
print("mean balanced acc by group / method")
display(results.groupby(["group", "method"])[["accuracy", "balanced_acc"]].mean().round(3))
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(10, 4.2))
plot = results[results.method == "centroid_euclidean"]
sns.barplot(data=plot, x="group", y="balanced_acc", ax=ax, color="#3b6ea5", errorbar="sd")
ax.set_ylim(0, 1)
ax.set_title("Nearest class template (synergy RMS), balanced acc, mean±sd по субъектам")
ax.axhline(0.25, ls="--", c="gray", lw=0.8, label="шанс для 4 классов")
plt.xticks(rotation=15)
plt.show()

fig, ax = plt.subplots(figsize=(9, 4.2))
sns.barplot(
    data=results[results.group.isin(["wrist4", "isometric8", "exercise1"])],
    x="group", y="balanced_acc", hue="method", ax=ax,
)
ax.set_ylim(0, 1)
ax.set_title("Шаблон vs 3 прототипа vs KNN-30")
plt.show()
"""
    ),
    md("## 3. Confusion: S2, 8 isometric — то, на чём в статьях и получают ~70–80%"),
    code(
        """
res = examples["s2_iso"]
labs = np.unique(np.concatenate([res.y_test, res.pred]))
cm = confusion_matrix(res.y_test, res.pred, labels=labs)
cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
names = [movement_name(int(l)) for l in labs]
fig, ax = plt.subplots(figsize=(7.2, 6.2))
sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=range(1, 9), yticklabels=range(1, 9), ax=ax, vmin=0, vmax=1)
ax.set_title(f"S2 isometric8  acc={res.accuracy:.3f}  bacc={res.balanced_accuracy:.3f}")
ax.set_xlabel("pred")
ax.set_ylabel("true")
plt.show()
pd.DataFrame({"label": labs, "name": names, "recall": cmn.diagonal()}).round(3)
"""
    ),
    md("## 4. Тот же протокол vs Linear SVM на synergy"),
    code(
        """
cmp_rows = []
for group_name, labels in [("wrist4", GROUPS["wrist4"]), ("isometric8", GROUPS["isometric8"]), ("exercise1", GROUPS["exercise1"]), ("all49", GROUPS["all49"])]:
    for subject in range(1, 12):
        xtr, ytr, xte, yte = subject_xy(feats, subject, labels)
        if len(np.unique(ytr)) < 2:
            continue
        clf = make_pipeline(StandardScaler(), LinearSVC(C=0.5, max_iter=4000, dual=False, random_state=0))
        clf.fit(xtr, ytr)
        pred = clf.predict(xte)
        tmpl = results[(results.subject == subject) & (results.group == group_name) & (results.method == "centroid_euclidean")]
        cmp_rows.append({
            "subject": subject, "group": group_name,
            "template": float(tmpl.balanced_acc.iloc[0]) if len(tmpl) else np.nan,
            "svm": balanced_accuracy_score(yte, pred),
        })
cmp = pd.DataFrame(cmp_rows)
display(cmp.groupby("group")[["template", "svm"]].mean().round(3))

fig, ax = plt.subplots(figsize=(8.5, 3.8))
long = cmp.melt(id_vars=["subject", "group"], value_vars=["template", "svm"], var_name="model", value_name="balanced_acc")
sns.barplot(data=long, x="group", y="balanced_acc", hue="model", ax=ax)
ax.set_ylim(0, 1)
ax.set_title("Class template vs Linear SVM на той же synergy")
plt.show()
"""
    ),
    md(
        r"""
## Что из этого следует

| Как делали мы вчера | Как делают Zheng et al. / NMF-синергии |
|---|---|
| K-Means на **всех** классах сразу | K-Means **внутри класса**, метка уже есть |
| 60 TD-признаков + PCA | 12-D synergy (NMF r=1 / RMS-профиль) |
| 50 классов ампутанта | 4–12 повседневных жестов |
| majority vote после кластеризации | nearest template / KNN |

На DB3 (ампутанты) 4 запястных и 8 isometric шаблоны уже рабочие. На всех 49 жестах шаблонный метод всё равно слабее SVM — в китайских статьях такой постановки просто нет.

Дальше логично сузить набор жестов под протез (8–12) и уже на нём крутить адаптивный KNN Zheng (обновление шаблонов qualified-семплами).
"""
    ),
]

out = Path(__file__).with_name("03_template_clustering.ipynb")
nbf.write(nb, out)
print("wrote", out)
