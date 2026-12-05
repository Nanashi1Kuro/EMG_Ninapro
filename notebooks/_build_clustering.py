#!/usr/bin/env python3
# Generate notebooks/02_clustering_ninapro_db3.ipynb.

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
# Ninapro DB3: gesture clustering

Do not train a classifier first. Check if TD features even have **gesture geometry**.

Method (within-subject codebook):

1. Windows from `features_td.parquet`.
2. Downsample rest to the class median (else it eats K-Means).
3. `StandardScaler` -> PCA (95% variance).
4. **K-Means** (and GMM) with \(k = C\) or \(k = 3C\) prototypes.
5. Each cluster gets a gesture label by majority vote on train.
6. Test: nearest cluster -> label. Paper split: repetitions 2 and 5.

This is the LVQ / bag-of-prototypes cousin, a typical unsupervised-learning myoelectric baseline.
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
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score

%matplotlib inline
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.clustering import (
    downsample_rest,
    feature_columns,
    k_sweep,
    majority_map,
    matrices,
    result_row,
    run_subject,
)
from src.ninapro import processed_dir

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

PROC = processed_dir(ROOT)
feats = pd.read_parquet(PROC / "features_td.parquet")
feats = feats[feats["split"].isin(["train", "test"])].copy()
feat_cols = feature_columns(feats)
print(feats.shape, "features", len(feat_cols))
print(feats.groupby(["subject", "split"]).size().unstack(fill_value=0).head())
"""
    ),
    md(
        """
## 1. Feature geometry, subject 2

If gestures cluster, PCA/t-SNE should show groups, not mush.
Rest is downsampled here, else the rest cloud covers everything.
"""
    ),
    code(
        """
s2 = feats[feats.subject == 2]
s2_tr = downsample_rest(s2[s2["split"] == "train"], random_state=0)
x, y = matrices(s2_tr)
z = make_pipeline(StandardScaler(), PCA(n_components=2, random_state=0)).fit_transform(x)

fig, ax = plt.subplots(figsize=(7.2, 5.4))
sc = ax.scatter(z[:, 0], z[:, 1], c=y, s=6, cmap="tab20", alpha=0.75, linewidths=0)
ax.set_title("S2 train, PCA-2, color = gesture (rest downsampled)")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
plt.colorbar(sc, ax=ax, label="label")
plt.show()

rng = np.random.default_rng(0)
idx = rng.choice(len(x), size=min(3500, len(x)), replace=False)
z_tsne = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(
    StandardScaler().fit_transform(x[idx])
)
fig, ax = plt.subplots(figsize=(7.2, 5.4))
sc = ax.scatter(z_tsne[:, 0], z_tsne[:, 1], c=y[idx], s=8, cmap="tab20", alpha=0.8, linewidths=0)
ax.set_title("S2 train, t-SNE, color = gesture")
plt.colorbar(sc, ax=ax, label="label")
plt.show()
"""
    ),
    md("## 2. How many clusters? Sweep \(k\) on S2"),
    code(
        """
ks = [8, 16, 25, 40, 50, 75, 100, 150]
sweep = k_sweep(x, y, ks, random_state=0)
display(sweep.round(3))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
axes[0].plot(sweep.k, sweep.inertia, marker="o")
axes[0].set_title("Inertia")
axes[1].plot(sweep.k, sweep.silhouette, marker="o", color="#d08a20")
axes[1].set_title("Silhouette")
axes[2].plot(sweep.k, sweep.ARI, marker="o", label="ARI")
axes[2].plot(sweep.k, sweep.NMI, marker="o", label="NMI")
axes[2].legend()
axes[2].set_title("Agreement with labels")
for ax in axes:
    ax.set_xlabel("k")
plt.tight_layout()
plt.show()
"""
    ),
    md(
        """
## 3. K-Means codebook on all subjects

- `k = C`: one prototype per gesture (rest included after downsample).
- `k = 3C`: a few prototypes per gesture. Usually better, one gesture is not one Gaussian blob.
"""
    ),
    code(
        """
rows = []
examples = {}
for subject in range(1, 12):
    for method, proto, name in [
        ("kmeans", 1, "kmeans_C"),
        ("kmeans", 3, "kmeans_3C"),
        ("gmm", 1, "gmm_C"),
    ]:
        res = run_subject(
            feats, subject, method=method, prototypes=proto,
            drop_rest=False, downsample_rest_cls=True, map_mode="majority",
        )
        row = result_row(res)
        row["setting"] = name
        rows.append(row)
        if subject == 2 and name == "kmeans_3C":
            examples["s2_kmeans_3C"] = res
        print(f"S{subject:02d} {name:11s}  acc={res.accuracy:.3f}  bacc={res.balanced_accuracy:.3f}  ARI={res.train_ari:.3f}  k={res.k}  pca={res.pca_dims}")

results = pd.DataFrame(rows)
results_path = PROC / "clustering_results.parquet"
results.to_parquet(results_path, index=False)
display(results.pivot_table(index="subject", columns="setting", values=["accuracy", "balanced_acc"]).round(3))
"""
    ),
    code(
        """
fig, ax = plt.subplots(figsize=(9, 4.2))
plot_df = results.melt(
    id_vars=["subject", "setting"],
    value_vars=["accuracy", "balanced_acc"],
    var_name="metric",
    value_name="score",
)
sns.barplot(data=plot_df[plot_df.metric == "balanced_acc"], x="subject", y="score", hue="setting", ax=ax)
ax.set_ylim(0, 1)
ax.set_ylabel("balanced accuracy")
ax.set_title("Within-subject clustering -> gesture, test = reps 2,5")
plt.show()

summary = results.groupby("setting")[["accuracy", "balanced_acc", "train_ARI", "train_NMI"]].mean()
display(summary.round(3))
"""
    ),
    md(
        """
## 4. Cluster confusion, S2, K-Means \(k=3C\)

Rows are true gesture, columns are prediction after the majority map.
"""
    ),
    code(
        """
res = examples["s2_kmeans_3C"]
labels = np.unique(np.concatenate([res.y_test, res.pred]))
cm = confusion_matrix(res.y_test, res.pred, labels=labels)
cmn = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

fig, ax = plt.subplots(figsize=(8.5, 7.2))
sns.heatmap(cmn, ax=ax, cmap="Blues", vmin=0, vmax=1, xticklabels=4, yticklabels=4)
ax.set_xlabel("pred")
ax.set_ylabel("true")
ax.set_title(f"S2 K-Means 3C  acc={res.accuracy:.3f}  bacc={res.balanced_accuracy:.3f}")
plt.show()

# which gestures are easiest
from src.ninapro import movement_name
per_class = pd.DataFrame({
    "label": labels,
    "name": [movement_name(int(l)) for l in labels],
    "recall": cmn.diagonal(),
    "n": cm.sum(axis=1),
}).sort_values("recall", ascending=False)
display(per_class.head(8).round(3))
display(per_class.tail(8).round(3))
"""
    ),
    md(
        """
## 5. No rest: movements only

Rest is a huge separate mode. Check that it is not carrying all the accuracy.
"""
    ),
    code(
        """
rows_nr = []
for subject in range(1, 12):
    res = run_subject(
        feats, subject, method="kmeans", prototypes=3,
        drop_rest=True, downsample_rest_cls=False, map_mode="majority",
    )
    row = result_row(res)
    row["setting"] = "kmeans_3C_no_rest"
    rows_nr.append(row)
    print(f"S{subject:02d} no-rest  acc={res.accuracy:.3f}  bacc={res.balanced_accuracy:.3f}  C={res.n_classes}")

no_rest = pd.DataFrame(rows_nr)
cmp = pd.concat([
    results[results.setting == "kmeans_3C"][["subject", "balanced_acc"]].assign(setting="with rest"),
    no_rest[["subject", "balanced_acc"]].assign(setting="no rest"),
])
fig, ax = plt.subplots(figsize=(8.5, 3.8))
sns.barplot(data=cmp, x="subject", y="balanced_acc", hue="setting", ax=ax)
ax.set_ylim(0, 1)
ax.set_title("K-Means 3C: with rest (downsampled) vs movements only")
plt.show()
display(cmp.groupby("setting")["balanced_acc"].mean().round(3))
"""
    ),
    md(
        """
## 6. Linear SVM on the same features

Clustering is not a replacement for SVM. It asks if spherical prototypes are enough.
SVM cuts with hyperplanes and is usually stronger on overlapping gestures.
"""
    ),
    code(
        """
svm_rows = []
for subject in range(1, 12):
    sub = feats[feats.subject == subject]
    train = downsample_rest(sub[sub["split"] == "train"], random_state=0)
    test = sub[sub["split"] == "test"]
    xtr, ytr = matrices(train)
    xte, yte = matrices(test)
    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(C=0.5, max_iter=4000, dual=False, random_state=0),
    )
    clf.fit(xtr, ytr)
    pred = clf.predict(xte)
    svm_rows.append({
        "subject": subject,
        "setting": "linearsvc",
        "accuracy": accuracy_score(yte, pred),
        "balanced_acc": balanced_accuracy_score(yte, pred),
    })
    print(f"S{subject:02d} SVM  acc={svm_rows[-1]['accuracy']:.3f}  bacc={svm_rows[-1]['balanced_acc']:.3f}")

svm = pd.DataFrame(svm_rows)
both = pd.concat([
    results[results.setting == "kmeans_3C"][["subject", "balanced_acc"]].assign(setting="kmeans_3C"),
    svm[["subject", "balanced_acc"]].assign(setting="linearsvc"),
], ignore_index=True)
fig, ax = plt.subplots(figsize=(8.5, 3.8))
sns.barplot(data=both, x="subject", y="balanced_acc", hue="setting", ax=ax)
ax.set_ylim(0, 1)
ax.set_title("K-Means 3C vs Linear SVM, balanced accuracy")
plt.show()
display(both.groupby("setting")["balanced_acc"].mean().round(3))
"""
    ),
    md(
        """
## Takeaway

- **Within-subject** clustering on TD is a working first method: gestures are not random, ARI/NMI > 0, test accuracy is above chance (`1/C ~ 0.02`).
- One prototype per class is usually weak: the gesture stretches with force/rep. Prefer \(k \\approx 3C\).
- Between subjects the spread is large (stump, electrode count, incomplete protocol on S1/S10).
- Linear SVM on the same windows is an upper mark for linear separability. If clusters are close to SVM, next change features/windows, not just the model.

If clusters look ok: reuse prototypes as init, or train a supervised model (SVM/RF/net) on raw windows.
"""
    ),
]

out = Path(__file__).with_name("02_clustering_ninapro_db3.ipynb")
nbf.write(nb, out)
print("wrote", out)
