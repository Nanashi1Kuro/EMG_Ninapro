#!/usr/bin/env python3
"""Run the staged DB3 experiments.

  1  time×channel transformer (+ pooled ablation)
  2  TD-XGB, ACC-XGB, stacks
  3  Riemannian SPD + stacks
  4  synergy-conditioned transformer
  5  within-subject pretrain exercise1 → wrist4

Protocol: fit reps 1,3,4; val 6; test 2,5.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.emg_transformer import run_pretrain_finetune, train_subject
from src.ninapro import processed_dir
from src.protocol import parse_subjects
from src.streams import run_acc_xgb, run_spd, run_stack, run_td_xgb

OUT = processed_dir() / "stage_results.parquet"

STACK_T = "convt_t8_cdrop"
STACK_SYN = "convt_t8_syn_cdrop"


def load_results() -> pd.DataFrame:
    if OUT.exists():
        return pd.read_parquet(OUT)
    return pd.DataFrame()


def done(df: pd.DataFrame, subject: int, group: str, method: str) -> bool:
    if df.empty:
        return False
    hit = df[(df.subject == subject) & (df.group == group) & (df.method == method)]
    return len(hit) > 0


def save_row(row: dict) -> None:
    df = load_results()
    new = pd.DataFrame([row])
    if not df.empty:
        mask = ~((df.subject == row["subject"]) & (df.group == row["group"]) & (df.method == row["method"]))
        df = pd.concat([df[mask], new], ignore_index=True)
    else:
        df = new
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)


def log_row(row: dict) -> None:
    print(
        f"  {row['method']:28s}  bacc={row['balanced_acc']:.3f}  "
        f"vote={row['balanced_acc_vote']:.3f}  val={row.get('val_balanced_acc', float('nan')):.3f}  "
        f"n={row['n_fit']}/{row['n_test']}",
        flush=True,
    )
    save_row(row)


def run_one(fn, df, subject, group, method, force, **kw):
    if not force and done(df, subject, group, method):
        print(f"  skip {method} (exists)", flush=True)
        return
    try:
        row = fn(subject, group, **kw)
    except Exception as exc:
        print(f"  FAIL {method}: {exc}", flush=True)
        return
    log_row(row)
    df.drop(df.index, inplace=True)
    df = load_results()  # noqa: F841 — caller reloads


def stage1(subjects, groups, force, device):
    print("=== STAGE 1  time×channel transformer ===", flush=True)
    for group in groups:
        for subject in subjects:
            print(f"S{subject:02d} {group}", flush=True)
            df = load_results()
            if force or not done(df, subject, group, STACK_T):
                try:
                    log_row(
                        train_subject(
                            subject,
                            group,
                            n_time=8,
                            channel_drop=0.25,
                            device=device,
                            method=STACK_T,
                        )
                    )
                except Exception as exc:
                    print(f"  FAIL {STACK_T}: {exc}", flush=True)
            else:
                print(f"  skip {STACK_T} (exists)", flush=True)
            df = load_results()
            if force or not done(df, subject, group, "convt_t1"):
                try:
                    log_row(
                        train_subject(
                            subject, group, n_time=1, channel_drop=0.0, device=device, method="convt_t1"
                        )
                    )
                except Exception as exc:
                    print(f"  FAIL convt_t1: {exc}", flush=True)
            else:
                print("  skip convt_t1 (exists)", flush=True)


def stage2(subjects, groups, force):
    print("=== STAGE 2  TD / ACC / stacks ===", flush=True)
    for group in groups:
        for subject in subjects:
            print(f"S{subject:02d} {group}", flush=True)
            df = load_results()
            jobs = [
                (lambda s, g: run_td_xgb(s, g), "td_xgb"),
                (lambda s, g: run_td_xgb(s, g, full_train=True), "td_xgb_full"),
                (lambda s, g: run_acc_xgb(s, g), "acc_xgb"),
            ]
            for fn, method in jobs:
                if force or not done(df, subject, group, method):
                    try:
                        log_row(fn(subject, group))
                    except Exception as exc:
                        print(f"  FAIL {method}: {exc}", flush=True)
                else:
                    print(f"  skip {method} (exists)", flush=True)
            df = load_results()
            stacks = [
                (["td_xgb", STACK_T], "stack_td+t8"),
                (["td_xgb", "acc_xgb"], "stack_td+acc"),
                (["td_xgb", "acc_xgb", STACK_T], "stack_td+acc+t8"),
            ]
            for methods, name in stacks:
                if force or not done(df, subject, group, name):
                    try:
                        log_row(run_stack(subject, group, methods, name=name))
                    except Exception as exc:
                        print(f"  FAIL {name}: {exc}", flush=True)
                else:
                    print(f"  skip {name} (exists)", flush=True)


def stage3(subjects, groups, force):
    print("=== STAGE 3  Riemannian SPD ===", flush=True)
    for group in groups:
        for subject in subjects:
            print(f"S{subject:02d} {group}", flush=True)
            df = load_results()
            for kind, method in (("lda", "spd_lda"), ("mdm", "spd_mdm")):
                if force or not done(df, subject, group, method):
                    try:
                        log_row(run_spd(subject, group, kind=kind))
                    except Exception as exc:
                        print(f"  FAIL {method}: {exc}", flush=True)
                else:
                    print(f"  skip {method} (exists)", flush=True)
            df = load_results()
            stacks = [
                (["td_xgb", "spd_lda"], "stack_td+spd"),
                (["td_xgb", "acc_xgb", "spd_lda", STACK_T], "stack_all"),
            ]
            for methods, name in stacks:
                if force or not done(df, subject, group, name):
                    try:
                        log_row(run_stack(subject, group, methods, name=name))
                    except Exception as exc:
                        print(f"  FAIL {name}: {exc}", flush=True)
                else:
                    print(f"  skip {name} (exists)", flush=True)


def stage4(subjects, groups, force, device):
    print("=== STAGE 4  synergy-conditioned transformer ===", flush=True)
    for group in groups:
        for subject in subjects:
            print(f"S{subject:02d} {group}", flush=True)
            df = load_results()
            if force or not done(df, subject, group, STACK_SYN):
                try:
                    log_row(
                        train_subject(
                            subject,
                            group,
                            n_time=8,
                            use_synergy=True,
                            channel_drop=0.25,
                            device=device,
                            method=STACK_SYN,
                        )
                    )
                except Exception as exc:
                    print(f"  FAIL {STACK_SYN}: {exc}", flush=True)
            else:
                print(f"  skip {STACK_SYN} (exists)", flush=True)
            df = load_results()
            name = "stack_td+syn"
            if force or not done(df, subject, group, name):
                try:
                    log_row(run_stack(subject, group, ["td_xgb", STACK_SYN], name=name))
                except Exception as exc:
                    print(f"  FAIL {name}: {exc}", flush=True)


def stage5(subjects, force, device):
    print("=== STAGE 5  pretrain exercise1 → finetune wrist4 ===", flush=True)
    group = "wrist4"
    for subject in subjects:
        print(f"S{subject:02d} {group}", flush=True)
        df = load_results()
        method = "ft_exercise1_to_wrist4"
        if not force and done(df, subject, group, method):
            print(f"  skip {method} (exists)", flush=True)
            continue
        try:
            log_row(
                run_pretrain_finetune(
                    subject, "exercise1", "wrist4", device=device
                )
            )
        except Exception as exc:
            print(f"  FAIL {method}: {exc}", flush=True)


def summarize() -> None:
    df = load_results()
    if df.empty:
        print("no results yet")
        return
    print("\n=== means (balanced_acc_vote) ===")
    print(df.groupby(["group", "method"])["balanced_acc_vote"].mean().unstack(0).round(3).to_string())
    print("\nwithout S7:")
    print(
        df[df.subject != 7]
        .groupby(["group", "method"])["balanced_acc_vote"]
        .mean()
        .unstack(0)
        .round(3)
        .to_string()
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", default="all", help="1,2,3,4,5,all or 1-4")
    p.add_argument("--groups", default="wrist4", help="comma list, e.g. wrist4,isometric8")
    p.add_argument("--subjects", default="1-11")
    p.add_argument("--device", default="cuda")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    subjects = parse_subjects(args.subjects)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    stages = args.stage.replace(" ", "")
    if stages == "all":
        wanted = {1, 2, 3, 4, 5}
    elif "-" in stages:
        a, b = stages.split("-", 1)
        wanted = set(range(int(a), int(b) + 1))
    else:
        wanted = {int(s) for s in stages.split(",") if s}

    if 1 in wanted:
        stage1(subjects, groups, args.force, args.device)
    if 2 in wanted:
        stage2(subjects, groups, args.force)
    if 3 in wanted:
        stage3(subjects, groups, args.force)
    if 4 in wanted:
        stage4(subjects, groups, args.force, args.device)
    if 5 in wanted:
        stage5(subjects, args.force, args.device)
    summarize()
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
