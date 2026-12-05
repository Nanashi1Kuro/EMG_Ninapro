#!/usr/bin/env python3
"""Fast-inference stages: LDA/MLP/tiny-CNN, EMA, reject, cascade."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.fast import (
    postprocess_from_preds,
    run_cascade,
    run_distill_mlp,
    run_lda_td_imu,
    run_mlp_td_imu,
    run_tiny_cnn,
)
from src.ninapro import processed_dir
from src.protocol import parse_subjects
from src.streams import run_acc_xgb, run_td_xgb

OUT = processed_dir() / "stage_results.parquet"

POST_ON = ("lda_td_imu", "mlp_td_imu", "tiny_cnn", "t8_full_imu", "acc_xgb")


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


def log(row: dict) -> None:
    print(
        f"  {row['method']:32s}  bacc={row['balanced_acc']:.3f}  "
        f"vote={row['balanced_acc_vote']:.3f}  n={row['n_fit']}/{row['n_test']}",
        flush=True,
    )
    save_row(row)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", default="wrist4")
    p.add_argument("--subjects", default="1-11")
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    subjects = parse_subjects(args.subjects)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]

    for group in groups:
        for subject in subjects:
            print(f"S{subject:02d} {group}", flush=True)
            df = load_results()

            for fn, name in (
                (run_lda_td_imu, "lda_td_imu"),
                (run_mlp_td_imu, "mlp_td_imu"),
                (run_acc_xgb, "acc_xgb"),
                (lambda s, g: run_td_xgb(s, g, full_train=True), "td_xgb_full"),
            ):
                if args.force or not already(df, subject, group, name):
                    try:
                        log(fn(subject, group))
                    except Exception as exc:
                        print(f"  FAIL {name}: {exc}", flush=True)
                else:
                    print(f"  skip {name}", flush=True)

            df = load_results()
            if args.force or not already(df, subject, group, "tiny_cnn"):
                try:
                    log(run_tiny_cnn(subject, group, device=args.device))
                except Exception as exc:
                    print(f"  FAIL tiny_cnn: {exc}", flush=True)
            else:
                print("  skip tiny_cnn", flush=True)

            df = load_results()
            if args.force or not already(df, subject, group, "mlp_distill_tiny_cnn"):
                try:
                    log(run_distill_mlp(subject, group, teacher="tiny_cnn"))
                except Exception as exc:
                    print(f"  FAIL distill: {exc}", flush=True)

            for src in POST_ON:
                tag = f"{src}_ema"
                df = load_results()
                if not args.force and already(df, subject, group, tag):
                    print(f"  skip post {src}", flush=True)
                    continue
                try:
                    for row in postprocess_from_preds(subject, group, src):
                        log(row)
                except Exception as exc:
                    print(f"  FAIL post {src}: {exc}", flush=True)

            for fast, slow, name in (
                ("lda_td_imu", "tiny_cnn", "cascade_lda_td_imu+tiny_cnn"),
                ("lda_td_imu", "t8_full_imu", "cascade_lda_td_imu+t8_full_imu"),
                ("lda_td_imu", "mlp_td_imu", "cascade_lda_td_imu+mlp_td_imu"),
            ):
                df = load_results()
                if args.force or not already(df, subject, group, name):
                    try:
                        log(run_cascade(subject, group, fast, slow))
                    except Exception as exc:
                        print(f"  FAIL {name}: {exc}", flush=True)
                else:
                    print(f"  skip {name}", flush=True)

    df = load_results()
    keep = df[df.group.isin(groups)]
    print("\n=== mean vote / raw bacc ===")
    g = keep.groupby("method")[["balanced_acc", "balanced_acc_vote"]].mean().round(3)
    print(g.sort_values("balanced_acc_vote", ascending=False).head(25).to_string())
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
