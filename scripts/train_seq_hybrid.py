#!/usr/bin/env python3
"""Train dual-preprocess Conv-GRU + channel Transformer (cluster + |EMG|)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.ninapro import processed_dir
from src.protocol import parse_subjects
from src.seq_hybrid import train_dual_seq

OUT = processed_dir() / "stage_results.parquet"


def load_results() -> pd.DataFrame:
    return pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()


def save_row(row: dict) -> None:
    df = load_results()
    new = pd.DataFrame([row])
    if not df.empty:
        mask = ~(
            (df.subject == row["subject"])
            & (df.group == row["group"])
            & (df.method == row["method"])
        )
        df = pd.concat([df[mask], new], ignore_index=True)
    else:
        df = new
    df.to_parquet(OUT, index=False)


def already(df: pd.DataFrame, subject: int, group: str, method: str) -> bool:
    if df.empty:
        return False
    return bool(((df.subject == subject) & (df.group == group) & (df.method == method)).any())


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", default="hand_wrist12")
    p.add_argument("--subjects", default="1-11")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    subjects = parse_subjects(args.subjects)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    method = "dual_gru_tf"

    for group in groups:
        for subject in subjects:
            print(f"S{subject:02d} {group}", flush=True)
            df = load_results()
            if not args.force and already(df, subject, group, method):
                print("  skip (exists)", flush=True)
                continue
            try:
                rows = train_dual_seq(
                    subject, group, device=args.device, epochs=args.epochs, method=method
                )
            except Exception as exc:
                print(f"  FAIL: {exc}", flush=True)
                continue
            for row in rows:
                print(
                    f"  {row['method']:28s}  bacc={row['balanced_acc']:.3f}  "
                    f"vote={row['balanced_acc_vote']:.3f}  "
                    f"n={row['n_fit']}/{row['n_test']}  ep={row['epochs_ran']}",
                    flush=True,
                )
                save_row(row)

    df = load_results()
    if not df.empty:
        keep = df[df.group.isin(groups)]
        print("\n=== mean vote / raw bacc ===")
        g = keep.groupby("method")[["balanced_acc", "balanced_acc_vote"]].mean().round(3)
        print(g.sort_values("balanced_acc_vote", ascending=False).head(20).to_string())
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
