#!/usr/bin/env python3
"""Generate notebooks/05_transformer.ipynb."""

from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3",
}
nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}


def md(s):
    return nbf.v4.new_markdown_cell(s.strip() + "\n")


def code(s):
    return nbf.v4.new_code_cell(s.strip() + "\n")


nb.cells = [
    md(
        r"""
# Channel Conv-Transformer на Ninapro DB3

XGB+vote давал ~0.73 на 4 запястьях. В статьях на DB3 лучше заходит **Transformer по каналам**, не по времени:

- Zhang et al., *Methods* 2023: channel-wise Transformer, DB3 **0.77**, после pretrain на DB2 **0.84**
- TEMGNet / TMC-ViT: conv по сырому окну, потом attention
- LST-EMG-Net: channel attention + fusion

Наша модель (GPU):

1. окно 200 мс, шаг 50 мс, bandpass 20–450 Hz
2. на каждый из 12 каналов — 1D conv → токен
3. CLS + positional encoding канала
4. TransformerEncoder (3 слоя, d=64, 4 головы)
5. majority vote по 5 окнам

Within-subject, test = повторения 2 и 5, как раньше.
"""
    ),
    code(
        """
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display

%matplotlib inline
warnings.filterwarnings("ignore")
ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from src.ninapro import processed_dir

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
PROC = processed_dir(ROOT)

tr = pd.read_parquet(PROC / "transformer_results.parquet")
xgb = pd.read_parquet(PROC / "boost_td.parquet")
xgb = xgb[xgb.method.isin(["xgb", "xgb_vote9"])]
display(tr.groupby("group")[["balanced_acc", "balanced_acc_vote"]].mean().round(3))
display(tr.pivot_table(index="subject", columns="group", values="balanced_acc_vote").round(3))
"""
    ),
    code(
        """
cmp_rows = []
for group in ["wrist4", "isometric8", "exercise1"]:
    t = tr[tr.group == group][["subject", "balanced_acc_vote"]].rename(columns={"balanced_acc_vote": "score"}).assign(model="transformer_vote")
    x = xgb[(xgb.group == group) & (xgb.method == "xgb_vote9")][["subject", "balanced_acc"]].rename(columns={"balanced_acc": "score"}).assign(model="xgb_vote9")
    cmp_rows += [t.assign(group=group), x.assign(group=group)]
cmp = pd.concat(cmp_rows, ignore_index=True)

fig, ax = plt.subplots(figsize=(8.8, 4.0))
sns.barplot(data=cmp, x="group", y="score", hue="model", ax=ax)
ax.set_ylim(0, 1)
ax.set_ylabel("balanced accuracy")
ax.set_title("Channel Conv-Transformer vs XGB+vote, DB3 within-subject")
plt.show()
display(cmp.groupby(["group", "model"])["score"].mean().unstack().round(3))
"""
    ),
    md(
        """
Transformer бьёт деревья, когда есть сырая форма волны и внимание по электродам. Следующий скачок в статье Zhang — **pretrain на DB2 (здоровые, тот же Delsys 12ch / 2 кГц), finetune на DB3**.
"""
    ),
]

nbf.write(nb, Path(__file__).with_name("05_transformer.ipynb"))
print("wrote notebook")
