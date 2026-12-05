#!/usr/bin/env python3
# Generate notebooks/03_template_clustering.ipynb.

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
# Proper sEMG clustering: per-class templates

The last notebook mixed all gestures into one K-Means and then majority-voted. Working Chinese pipelines **do not do that**.

Working scheme (Zheng, Li, Zhang, Du, Fuzhou University, *Front. Neurosci.* 2022; plus NMF synergies *Sensors/PMC* 2019):

1. Drop rest, keep the **active segment**.
2. 200 ms window -> envelope -> **NMF r=1** = spatial channel profile (almost RMS/MAV per channel, min-max per window).
3. **K-Means inside each gesture** (centroid init = class mean) -> template + 30 nearest windows.
4. Classify: nearest template or KNN on representatives.
5. Papers do not use 49 classes. They use **4 / 8 / 12** daily gestures and get 68-83%.

GMM "as a classifier" in Chan & Englehart is also per-class, not one mixture over all gestures.
"""
    ),
    md("## 0. Data"),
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
    print("computing envelope + NMF r=1 synergy...")
    feats = build_synergy_table()
    feats.to_parquet(syn_path, index=False)
feats = feats[feats["split"].isin(["train", "test"])].copy()
print(feats.shape, feats.columns[:8].tolist())
print({k: len(v) for k, v in GROUPS.items()})
"""
    ),
    md(
        """
## 1. Why the last K-Means failed

Synergy (12 RMS numbers) is **separated by class**. If you cluster everything into 50 spherical blobs, gestures overlap and centroids collapse. The Chinese trick: one (or a few) centroid **per gesture**. The label is known from train.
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
ax.set_title("S2, 8 isometric: synergy PCA, X = class template")
plt.colorbar(sc, ax=ax, label="label")
plt.show()
"""
    ),
    md("## 2. Zheng protocol: synergy + class template, all subjects"),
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
ax.set_title("Nearest class template (synergy RMS), balanced acc, mean+/-sd over subjects")
ax.axhline(0.25, ls="--", c="gray", lw=0.8, label="chance for 4 classes")
plt.xticks(rotation=15)
plt.show()

fig, ax = plt.subplots(figsize=(9, 4.2))
sns.barplot(
    data=results[results.group.isin(["wrist4", "isometric8", "exercise1"])],
    x="group", y="balanced_acc", hue="method", ax=ax,
)
ax.set_ylim(0, 1)
ax.set_title("Template vs 3 prototypes vs KNN-30")
plt.show()
"""
    ),
    md("## 3. Confusion: S2, 8 isometric (this is where papers report ~70-80%)"),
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
    md("## 4. Same protocol vs Linear SVM on synergy"),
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
ax.set_title("Class template vs Linear SVM on the same synergy")
plt.show()
"""
    ),
    md(
        r"""
## What this means

| What we did yesterday | What Zheng et al. / NMF synergy do |
|---|---|
| K-Means on **all** classes at once | K-Means **inside the class**, label already known |
| 60 TD features + PCA | 12-D synergy (NMF r=1 / RMS profile) |
| 50 amputee classes | 4-12 daily gestures |
| majority vote after clustering | nearest template / KNN |

On DB3 (amputees) 4 wrist and 8 isometric templates already work. On all 49 gestures the template method is still weaker than SVM. Chinese papers simply do not use that setup.

Next: cut the set to a prosthesis-sized 8-12 gestures and run Zheng's adaptive KNN (update templates with qualified samples).
"""
    ),
]

out = Path(__file__).with_name("03_template_clustering.ipynb")
nbf.write(nb, out)
print("wrote", out)
