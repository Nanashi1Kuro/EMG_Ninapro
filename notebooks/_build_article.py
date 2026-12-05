#!/usr/bin/env python3
"""Build notebooks/00_article.ipynb (English paper notebook)."""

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
UDC: 004.852, 004.93, 612.743, 615.477.2

# Everyday gesture classification from surface EMG in transradial amputees

**EMG_Ninapro · Ninapro DB3 · within-subject (test reps 2 and 5)**

Print version: `paper/EMGpro_article.docx`. This notebook rebuilds Tables 5-6 and Figs. 2-4 from `stage_results.parquet`.
"""
    ),
    md(
        r"""
## Setup and protocol

Ninapro DB3: 11 transradial amputees, 12 Delsys @ 2 kHz, `restimulus` [1]. Train reps 1,3,4,6. Test 2,5. Windows 200/50 ms. **hand_wrist12** = labels 1-8 + 13-16 (chance 8.3%).
"""
    ),
    md("## Load results"),
    code(
        """
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path.cwd().resolve()
if not (ROOT / "src").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from src.ninapro import SUBJECTS, processed_dir
from src.templates import GROUPS

sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({"figure.dpi": 120, "savefig.bbox": "tight", "font.size": 10})
FIG = ROOT / "notebooks" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

OUT = processed_dir(ROOT) / "stage_results.parquet"
df = pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()
print("parquet", OUT.exists(), "rows", len(df))
print("hand_wrist12", GROUPS["hand_wrist12"])
display(SUBJECTS[["subject", "remaining_forearm_pct", "years_since_amputation", "n_electrodes", "complete"]])
"""
    ),
    md(
        r"""
## Results

ACC-XGB+EMA 0.820, MLP+EMA 0.797, LDA+EMA 0.778, DualSeq+EMA 0.771 on 12 classes. Chance is 8.3%. DualSeq does not beat LDA+EMA. Mixed K-means over all classes (~0.24) is not Zheng's method [13].
"""
    ),
    code(
        """
FOCUS = [
    "acc_xgb_ema", "mlp_td_imu_ema", "lda_td_imu_ema",
    "dual_gru_tf_ema", "dual_gru_tf", "td_xgb_full", "tiny_cnn_ema",
]
LABEL = {
    "acc_xgb_ema": "ACC-XGB+EMA",
    "mlp_td_imu_ema": "MLP TD+IMU+EMA",
    "lda_td_imu_ema": "LDA TD+IMU+EMA",
    "dual_gru_tf_ema": "DualSeq+EMA",
    "dual_gru_tf": "DualSeq",
    "td_xgb_full": "TD-XGB",
    "tiny_cnn_ema": "Tiny CNN+EMA",
}

def summary(group: str, drop7: bool = False) -> pd.DataFrame:
    sub = df[(df.group == group) & (df.method.isin(FOCUS))].copy()
    if drop7:
        sub = sub[sub.subject != 7]
    g = sub.groupby("method")[["balanced_acc", "balanced_acc_vote"]].agg(["mean", "std"])
    g.columns = ["bacc", "bacc_std", "vote", "vote_std"]
    g = g.reindex([m for m in FOCUS if m in g.index])
    g.insert(0, "method", [LABEL[m] for m in g.index])
    return g.reset_index(drop=True)

assert not df.empty, "no stage_results.parquet, run scripts/run_fast.py and train_seq_hybrid.py first"
tab = summary("hand_wrist12")
tab7 = summary("hand_wrist12", drop7=True)
print("hand_wrist12, all 11 subjects")
display(tab.round(3))
print("no S7")
display(tab7.round(3))
"""
    ),
    md("### Fig. 2. Methods on 12 gestures"),
    code(
        """
fig, ax = plt.subplots(figsize=(7.2, 3.6))
plot_df = df[(df.group == "hand_wrist12") & (df.method.isin(FOCUS))].copy()
plot_df["label"] = plot_df["method"].map(LABEL)
order = [LABEL[m] for m in FOCUS if m in set(plot_df.method)]
sns.barplot(
    data=plot_df, x="label", y="balanced_acc", order=order,
    errorbar="sd", color="#3b6d99", ax=ax,
)
ax.axhline(1 / 12, color="0.4", ls="--", lw=1, label="chance 8.3%")
ax.set_ylabel("balanced accuracy")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.legend(frameon=False, loc="upper right")
for tick in ax.get_xticklabels():
    tick.set_rotation(25)
    tick.set_ha("right")
fig.tight_layout()
fig.savefig(FIG / "fig1_methods_hand_wrist12.png")
plt.show()
"""
    ),
    md("### Fig. 3. Per subject"),
    code(
        """
piv = (
    df[(df.group == "hand_wrist12") & (df.method.isin(["dual_gru_tf_ema", "lda_td_imu_ema", "acc_xgb_ema"]))]
    .pivot_table(index="subject", columns="method", values="balanced_acc")
    .rename(columns=LABEL)
)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
piv.plot(kind="bar", ax=ax, color=["#c45c26", "#3b6d99", "#2a9d8f"], width=0.8)
ax.axhline(1 / 12, color="0.4", ls="--", lw=1)
ax.set_ylabel("balanced accuracy")
ax.set_xlabel("DB3 subject")
ax.set_ylim(0, 1)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14))
fig.tight_layout()
fig.savefig(FIG / "fig2_per_subject.png")
plt.show()
display(piv.round(3))
"""
    ),
    md("### Fig. 4. Remaining forearm vs LDA+EMA"),
    code(
        """
lda = df[(df.group == "hand_wrist12") & (df.method == "lda_td_imu_ema")][["subject", "balanced_acc"]]
meta = SUBJECTS.merge(lda, on="subject")
fig, ax = plt.subplots(figsize=(5.6, 3.6))
sns.scatterplot(
    data=meta, x="remaining_forearm_pct", y="balanced_acc",
    hue="complete", s=80, ax=ax, palette=["#c45c26", "#3b6d99"],
)
for _, r in meta.iterrows():
    ax.annotate(f"S{int(r.subject)}", (r.remaining_forearm_pct, r.balanced_acc),
                textcoords="offset points", xytext=(5, 4), fontsize=8)
ax.set_xlabel("remaining forearm, %")
ax.set_ylabel("LDA+IMU+EMA, balanced accuracy")
ax.set_ylim(0.4, 1.0)
ax.legend(title="complete protocol", frameon=False)
fig.tight_layout()
fig.savefig(FIG / "fig3_forearm.png")
plt.show()
"""
    ),
    md(
        r"""
## DualSeq

Same window, two paths. Raw EMG + |EMG| -> conv stem -> 2-layer GRU. Cluster path: Zheng synergy and k=2 per-class distances (train only) plus IMU, then 2-layer channel Transformer. Head: GRU last state + CLS. DualSeq+EMA 0.771 vs LDA+EMA 0.778. About 0.15 ms/window in batch 64 on RTX 3050 (~224k params).
"""
    ),
    md(
        r"""
## Takeaway

For 12 daily gestures on DB3, LDA or MLP on TD+IMU with causal EMA is the reproducible baseline (0.78-0.80). DualSeq matches it, does not beat it. IMU is the big gain and also leaves pure myoelectric control [15]. Next useful step: DB2 pretrain [4, 17], not a deeper net on 11 subjects.
"""
    ),
]

out = Path(__file__).with_name("00_article.ipynb")
nbf.write(nb, out)
print("wrote", out)
