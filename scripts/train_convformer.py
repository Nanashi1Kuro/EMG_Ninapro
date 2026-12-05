#!/usr/bin/env python3
"""Train factorized ConvFormer on DB3 (all 4 train reps, window holdout val)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.emg_transformer import train_convformer
from src.ninapro import processed_dir
from src.protocol import parse_subjects

OUT = processed_dir() / "stage_results.parquet"


def load_results() -> pd.DataFrame:
    return pd.read_parquet(OUT) if OUT.exists() else pd.DataFrame()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", default="wrist4")
    p.add_argument("--subjects", default="1-11")
    p.add_argument("--imu", action="store_true")
    p.add_argument("--both", action="store_true", help="EMG then EMG+IMU")
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    subjects = parse_subjects(args.subjects)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    jobs = [("t8_full", False), ("t8_full_imu", True)] if args.both else [
        ("t8_full_imu" if args.imu else "t8_full", args.imu)
    ]
    for method, use_acc in jobs:
        print(f"=== {method} ===", flush=True)
        for group in groups:
            for subject in subjects:
                print(f"S{subject:02d} {group}", flush=True)
                df = load_results()
                if (
                    not args.force
                    and not df.empty
                    and ((df.subject == subject) & (df.group == group) & (df.method == method)).any()
                ):
                    print("  skip (exists)", flush=True)
                    continue
                try:
                    row = train_convformer(
                        subject, group, use_acc=use_acc, device=args.device, method=method
                    )
                except Exception as exc:
                    print(f"  FAIL: {exc}", flush=True)
                    continue
                print(
                    f"  {row['method']:28s}  bacc={row['balanced_acc']:.3f}  "
                    f"vote={row['balanced_acc_vote']:.3f}  val={row['val_balanced_acc']:.3f}  "
                    f"n={row['n_fit']}/{row['n_test']}  ep={row['epochs_ran']}",
                    flush=True,
                )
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
    df = load_results()
    if not df.empty:
        print("\n=== means (balanced_acc_vote) ===")
        print(df.groupby(["group", "method"])["balanced_acc_vote"].mean().unstack(0).round(3).to_string())
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
