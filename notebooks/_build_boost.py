#!/usr/bin/env python3
# Generate notebooks/04_boost_literature.ipynb.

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
# How papers boost sEMG, and what actually works on DB3

Nearest centroid is the base. Papers then turn the same few knobs.

| Knob | Source | Claimed effect |
|---|---|---|
| **Majority vote** over 5-11 windows | Englehart, Scheme; prosthesis default | fewer edge errors, +5-15 pp |
| **LDA** on TD | Hudgins / Englehart pipeline | often beats SVM on TD |
| **AdaBoost / bagging / XGBoost** | Sun et al. 2019 (GMM+AdaBoost MLP, DB1 89.5%); bagged TD-PSD DB2 ~85-91% | +4-6 pp over a weak classifier |
| **Better features, not more K-Means** | TD-PSD (Khushaba), VMD-SVD, KDE-TMD (Frontiers 2022, DB3 ~92% LDA) | the real jump |
| **Channel space** | covariance / ICC + TD + wavelet, MDPI 2023 | +2-5 pp |
| **Narrow gesture set** | Zheng 2022: 4/8/12, not 49 | from 20% to 70%+ |
| **Transfer DB2->DB3** | channel-wise transformer, 0.77->0.84 | for amputees |
| **Windows 150/25 instead of 200/100** | Sensors 2022 CNN+TD-PSD2, DB3 74%->90% | debated, but overlap really helps vote |

90%+ numbers on DB3 often use a **different split/window/subset** or a CNN. Honest Atzori baseline on all 50 amputee classes is about **46-55%**. Our field: templates 20-56% depending on \(C\).
"""
    ),
    md("## 0. Data: synergy envelope (Zheng) + the same gesture groups"),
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

%matplotlib inline
warnings.filterwarnings("ignore")

ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.boost import eval_models, majority_vote
from src.ninapro import processed_dir
from src.templates import GROUPS

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
PROC = processed_dir(ROOT)

syn = pd.read_parquet(PROC / "synergy.parquet")
syn = syn[syn["split"].isin(["train", "test"])].copy()
td = pd.read_parquet(PROC / "features_td.parquet")
td = td[td["split"].isin(["train", "test"])].copy()
print("synergy", syn.shape, "td", td.shape)
"""
    ),
    md(
        """
## 1. Boost on synergy: LDA / RF / XGB + majority vote

One pass over subjects. Vote is causal, last 9 decisions (~400 ms at 50 ms step), like an online prosthesis.
"""
    ),
    code(
        """
boost_path = PROC / "boost_synergy.parquet"
if boost_path.exists():
    res_syn = pd.read_parquet(boost_path)
    print("loaded", boost_path)
else:
    res_syn = eval_models(syn, vote_k=9)
    res_syn.to_parquet(boost_path, index=False)

summary = res_syn.groupby(["group", "method"])[["accuracy", "balanced_acc"]].mean().unstack()
display(res_syn.groupby(["group", "method"])["balanced_acc"].mean().unstack().round(3))
"""
    ),
    code(
        """
order = ["centroid", "lda", "linearsvc", "rf", "xgb", "xgb_vote9"]
plot = res_syn[res_syn.method.isin(order)].copy()
plot["method"] = pd.Categorical(plot["method"], order, ordered=True)

fig, ax = plt.subplots(figsize=(11, 4.4))
sns.barplot(data=plot, x="group", y="balanced_acc", hue="method", ax=ax)
ax.set_ylim(0, 1)
ax.set_title("Synergy features: classifiers + majority vote, balanced acc")
plt.show()

base = res_syn[res_syn.method == "centroid"].groupby("group")["balanced_acc"].mean()
best = res_syn.groupby(["group", "method"])["balanced_acc"].mean().groupby("group").max()
delta = (best - base).rename("delta_vs_template")
display(pd.concat([base.rename("template"), best.rename("best"), delta], axis=1).round(3))
"""
    ),
    md("## 2. Same models on Hudgins TD (60 features), Englehart classic"),
    code(
        """
td_path = PROC / "boost_td.parquet"
if td_path.exists():
    res_td = pd.read_parquet(td_path)
    print("loaded", td_path)
else:
    res_td = eval_models(td, vote_k=9)
    res_td.to_parquet(td_path, index=False)

display(res_td.groupby(["group", "method"])["balanced_acc"].mean().unstack().round(3))
"""
    ),
    code(
        """
cmp = pd.concat([
    res_syn.assign(features="synergy"),
    res_td.assign(features="td60"),
], ignore_index=True)
keep = cmp[cmp.method.isin(["centroid", "lda", "xgb", "xgb_vote9"])]
fig, ax = plt.subplots(figsize=(11, 4.4))
sns.barplot(data=keep, x="group", y="balanced_acc", hue="method", ax=ax)
ax.set_ylim(0, 1)
ax.set_title("TD-60 vs synergy: what actually boosts")
plt.show()

show = (
    cmp[cmp.method.isin(["centroid", "lda", "rf", "xgb", "xgb_vote9"])]
    .groupby(["features", "group", "method"])["balanced_acc"].mean()
    .unstack("method")
    .round(3)
)
display(show)
"""
    ),
    md(
        r"""
## What is worth doing next

1. **Majority vote is required**. Cheap prosthesis post-process, not a new model.
2. **LDA / XGB on TD** usually beats a raw template. Synergy is a good 12-D spatial feature, not a Hudgins replacement.
3. The next jump in papers is **TD-PSD / TMD (KDE) / VMD-SVD** and spatial covariance, not another K-Means.
4. For a prosthesis keep **8-12 gestures** (wrist + grasp subset), vote, LDA/XGB. 49 classes on a stump is a benchmark, not a product.
5. If you need 80%+ on DB3 all 50 classes, that is CNN/spectrogram or DB2 pretrain, not tree boosting on RMS.
"""
    ),
]

out = Path(__file__).with_name("04_boost_literature.ipynb")
nbf.write(nb, out)
print("wrote", out)
