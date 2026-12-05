#!/usr/bin/env python3
"""Build training-ready Ninapro DB3 tables in a single pass over the .mat files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ninapro import (  # noqa: E402
    CHANNEL_NAMES,
    FS,
    N_CHANNELS,
    N_SUBJECTS,
    TEST_REPETITIONS,
    TRAIN_REPETITIONS,
    data_dir,
    dead_channel_mask,
    feature_names,
    hudgins_td,
    list_subject_files,
    load_exercise,
    movement_name,
    preprocess_emg,
    processed_dir,
    window_emg,
)


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        print(f"wrote {path.name:24s} rows={len(df):,} cols={df.shape[1]}", flush=True)
    except Exception as exc:
        csv_path = path.with_suffix(".csv.gz")
        df.to_csv(csv_path, index=False, compression="gzip")
        print(f"parquet failed ({exc}); wrote {csv_path.name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-ms", type=int, default=200)
    parser.add_argument("--step-ms", type=int, default=100)
    parser.add_argument("--no-rest", action="store_true")
    args = parser.parse_args()

    raw = data_dir()
    if not any(raw.rglob("*.mat")):
        raise SystemExit(f"No .mat files in {raw}. Run scripts/download_db3.py first.")

    out = processed_dir()
    out.mkdir(parents=True, exist_ok=True)
    feat_cols = feature_names(N_CHANNELS)

    inv_rows, count_rows, ch_rows, feat_frames = [], [], [], []

    for subject in range(1, N_SUBJECTS + 1):
        paths = list_subject_files(subject)
        for path in paths:
            print(f"processing {path.name} ...", flush=True)
            rec = load_exercise(path)
            labels = rec.labels
            unique_move = [int(x) for x in np.unique(labels) if x != 0]
            unique_rep = [int(x) for x in np.unique(rec.rerepetition) if x != 0]
            dead = dead_channel_mask(rec.emg)
            rms = np.sqrt(np.mean(rec.emg.astype(np.float64) ** 2, axis=0))
            std = rec.emg.std(axis=0)

            inv_rows.append(
                {
                    "subject": rec.subject,
                    "exercise": rec.exercise,
                    "file": rec.path.name,
                    "n_samples": rec.n_samples,
                    "duration_s": rec.duration_s,
                    "n_channels": rec.n_channels,
                    "n_movements": len(unique_move),
                    "movements": unique_move,
                    "n_repetitions": len(unique_rep),
                    "repetitions": unique_rep,
                    "rest_frac": float(np.mean(labels == 0)),
                    "dead_channels": int(dead.sum()),
                    "emg_rms_mean": float(np.sqrt(np.mean(rec.emg.astype(np.float64) ** 2))),
                }
            )

            for lab in np.unique(labels):
                mask = labels == lab
                count_rows.append(
                    {
                        "subject": rec.subject,
                        "exercise": rec.exercise,
                        "label": int(lab),
                        "name": movement_name(int(lab)),
                        "n_samples": int(mask.sum()),
                        "duration_s": float(mask.sum() / FS),
                        "n_repetitions": int(len(np.unique(rec.rerepetition[mask]))),
                    }
                )

            for i, name in enumerate(CHANNEL_NAMES[: rec.n_channels]):
                ch_rows.append(
                    {
                        "subject": rec.subject,
                        "exercise": rec.exercise,
                        "channel": i,
                        "channel_name": name,
                        "rms": float(rms[i]),
                        "std": float(std[i]),
                        "dead": bool(dead[i]),
                    }
                )

            emg = preprocess_emg(rec.emg, bandpass=(20.0, 450.0), notch=True)
            windows, y, reps = window_emg(
                emg, labels, rec.rerepetition, window_ms=args.window_ms, step_ms=args.step_ms
            )
            if args.no_rest:
                keep = y != 0
                windows, y, reps = windows[keep], y[keep], reps[keep]
            if windows.shape[0] == 0:
                continue
            feats = hudgins_td(windows)
            split = np.full(y.shape[0], "other", dtype=object)
            split[np.isin(reps, TRAIN_REPETITIONS)] = "train"
            split[np.isin(reps, TEST_REPETITIONS)] = "test"
            frame = pd.DataFrame(feats, columns=feat_cols)
            frame.insert(0, "subject", np.int8(rec.subject))
            frame.insert(1, "exercise", np.int8(rec.exercise))
            frame.insert(2, "label", y)
            frame.insert(3, "repetition", reps)
            frame.insert(4, "split", split)
            feat_frames.append(frame)
            print(f"  windows={len(frame):,}  movements={len(unique_move)}  dead={int(dead.sum())}", flush=True)

    feats = pd.concat(feat_frames, ignore_index=True)
    feats["label_name"] = feats["label"].map(movement_name)

    _write(pd.DataFrame(inv_rows), out / "inventory.parquet")
    _write(pd.DataFrame(count_rows), out / "class_counts.parquet")
    _write(pd.DataFrame(ch_rows), out / "channel_stats.parquet")
    _write(feats, out / "features_td.parquet")
    print(feats.groupby("split").size().to_string(), flush=True)
    print("done.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
