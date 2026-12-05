#!/usr/bin/env python3
# Generate notebooks/05_transformer.ipynb.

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
# Channel Conv-Transformer on Ninapro DB3

XGB+vote was about 0.73 on 4 wrist gestures. Papers on DB3 do better with a **channel Transformer**, not a time Transformer:

- Zhang et al., *Methods* 2023: channel-wise Transformer, DB3 **0.77**, after DB2 pretrain **0.84**
- TEMGNet / TMC-ViT: conv on the raw window, then attention
- LST-EMG-Net: channel attention + fusion

Our GPU model:

1. window 200 ms, step 50 ms, bandpass 20-450 Hz
2. 1D conv per channel -> one token
3. CLS + channel positional encoding
4. TransformerEncoder (3 layers, d=64, 4 heads)
5. majority vote over 5 windows

Within-subject, test = repetitions 2 and 5. The run below is **wrist4** only (4 wrist DOF). That is the split we actually trained.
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

# saved stage table, not a separate transformer file
st = pd.read_parquet(PROC / "stage_results.parquet")
keep = ["td_xgb", "convt_t8_cdrop", "t8_full_imu"]
wrist = st[(st.group == "wrist4") & (st.method.isin(keep))].copy()
display(wrist.groupby("method")[["balanced_acc", "balanced_acc_vote"]].mean().round(3))
display(wrist.pivot_table(index="subject", columns="method", values="balanced_acc_vote").round(3))
"""
    ),
    code(
        """
plot = wrist.copy()
plot["score"] = plot["balanced_acc_vote"]
plot["model"] = plot["method"].map({
    "convt_t8_cdrop": "Conv-T",
    "td_xgb": "TD-XGB",
    "t8_full_imu": "TF + IMU",
})
fig, ax = plt.subplots(figsize=(7.2, 4.0))
sns.barplot(data=plot, x="model", y="score", ax=ax, color="#3b6ea5", errorbar="sd")
ax.set_xlabel("")
ax.set_ylim(0, 1)
ax.set_ylabel("balanced accuracy")
ax.set_title("wrist4, test reps 2 and 5, vote")
plt.show()
"""
    ),
    md(
        """
On 4 wrist gestures the channel model is in the same range as TD-XGB. It does not replace LDA+IMU. Zhang's next jump is **pretrain on DB2 (intact, same Delsys 12ch / 2 kHz), then finetune on DB3**.
"""
    ),
]

nbf.write(nb, Path(__file__).with_name("05_transformer.ipynb"))
print("wrote notebook")
