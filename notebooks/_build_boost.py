#!/usr/bin/env python3
"""Generate notebooks/04_boost_literature.ipynb."""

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
# Чем в статьях бустят sEMG — и что из этого работает на DB3

Шаблон (nearest centroid) — база. Дальше в литературе почти всегда крутят одни и те же рычаги.

| Рычаг | Откуда | Заявленный эффект |
|---|---|---|
| **Majority vote** по 5–11 окнам | Englehart, Scheme; стандарт протезов | −ошибки на границах, +5–15 п.п. |
| **LDA** на TD | Hudgins / Englehart pipeline | часто бьёт SVM на TD |
| **AdaBoost / bagging / XGBoost** | Sun et al. 2019 (GMM+AdaBoost MLP, DB1 89.5%); bagged TD-PSD DB2 ~85–91% | +4–6 п.п. к слабому классификатору |
| **Лучшие признаки, не больше K-Means** | TD-PSD (Khushaba), VMD-SVD, KDE-TMD (Frontiers 2022, DB3 ~92% LDA) | главный скачок |
| **Пространство каналов** | covariance / ICC + TD + wavelet, MDPI 2023 | +2–5 п.п. |
| **Узкий набор жестов** | Zheng 2022: 4/8/12, не 49 | с 20% до 70%+ |
| **Transfer DB2→DB3** | channel-wise transformer, 0.77→0.84 | для ампутантов |
| **Окна 150/25 вместо 200/100** | Sensors 2022 CNN+TD-PSD2, DB3 74%→90% | спорно, но overlap реально помогает vote |

Цифры 90%+ на DB3 часто на **другом split/окне/подмножестве** или с CNN. Честный Atzori baseline на всех 50 классах ампутанта — порядка **46–55%**. Наше поле: шаблоны 20–56% в зависимости от \(C\).
"""
    ),
    md("## 0. Данные: synergy-огибающая (Zheng) + те же группы жестов"),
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
## 1. Boost на synergy: LDA / RF / XGB + majority vote

Один проход по субъектам. Vote — причинный, последние 9 решений (≈ 400 мс при шаге 50 мс), как в онлайн-протезе.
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
    md("## 2. Те же модели на Hudgins TD (60 признаков) — классика Englehart"),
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
ax.set_title("TD-60 vs synergy: что реально бустит")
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
## Что имеет смысл делать дальше

1. **Majority vote обязателен** — это дешёвый постпроцессинг из учебника протезов, не новая модель.
2. **LDA / XGB на TD** обычно сильнее голого шаблона; synergy хорошо как 12-D пространственный признак, но не замена Hudgins.
3. Следующий скачок по статьям — **TD-PSD / TMD (KDE) / VMD-SVD** и spatial covariance, не ещё один K-Means.
4. Для протеза оставить **8–12 жестов** (wrist + grasp subset), vote, LDA/XGB. 49 классов на культе — постановка бенчмарка, не изделия.
5. Если понадобится 80%+ на DB3 всех 50 классов — это уже CNN/spectrogram или pretrain с DB2, не бустинг деревьев на RMS.
"""
    ),
]

out = Path(__file__).with_name("04_boost_literature.ipynb")
nbf.write(nb, out)
print("wrote", out)
