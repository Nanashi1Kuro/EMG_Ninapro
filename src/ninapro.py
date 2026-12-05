"""Load Ninapro DB3 .mat files, window them, Hudgins TD features.

2 kHz, restimulus labels, test reps 2 and 5.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

FS = 2000
N_CHANNELS = 12
N_SUBJECTS = 11
TRAIN_REPETITIONS = (1, 3, 4, 6)
TEST_REPETITIONS = (2, 5)

CHANNEL_NAMES = [
    "forearm_1",
    "forearm_2",
    "forearm_3",
    "forearm_4",
    "forearm_5",
    "forearm_6",
    "forearm_7",
    "forearm_8",
    "flexor_digitorum",
    "extensor_digitorum",
    "biceps",
    "triceps",
]

# S6/S7 flexor-extensor channels are dead
TEN_ELECTRODE_SUBJECTS = {6, 7}
# stopped early (fatigue)
INCOMPLETE_SUBJECTS = {1, 3, 10}

SUBJECTS = pd.DataFrame(
    [
        dict(subject=1, amputated_hand="right", handedness="right", age=32, height_cm=172, weight_kg=86, remaining_forearm_pct=50, years_since_amputation=13, cause="accident", phantom_intensity=2, dash=1.67, cosmetic_years=0.0, kinematic_years=0.0, myoelectric_years=13.0, n_electrodes=12, complete=False),
        dict(subject=2, amputated_hand="left", handedness="right", age=35, height_cm=183, weight_kg=81, remaining_forearm_pct=70, years_since_amputation=6, cause="accident", phantom_intensity=5, dash=15.18, cosmetic_years=6.0, kinematic_years=0.0, myoelectric_years=0.0, n_electrodes=12, complete=True),
        dict(subject=3, amputated_hand="right", handedness="right", age=50, height_cm=178, weight_kg=82, remaining_forearm_pct=30, years_since_amputation=5, cause="accident", phantom_intensity=2, dash=22.5, cosmetic_years=0.0, kinematic_years=8.0, myoelectric_years=8.0, n_electrodes=12, complete=False),
        dict(subject=4, amputated_hand="right", handedness="right", age=34, height_cm=166, weight_kg=68, remaining_forearm_pct=40, years_since_amputation=1, cause="accident", phantom_intensity=1, dash=86.67, cosmetic_years=0.0, kinematic_years=0.0, myoelectric_years=0.0, n_electrodes=12, complete=True),
        dict(subject=5, amputated_hand="left", handedness="left", age=67, height_cm=175, weight_kg=75, remaining_forearm_pct=90, years_since_amputation=1, cause="accident", phantom_intensity=2, dash=11.67, cosmetic_years=0.0, kinematic_years=0.4, myoelectric_years=0.0, n_electrodes=12, complete=True),
        dict(subject=6, amputated_hand="left", handedness="right", age=32, height_cm=172, weight_kg=66, remaining_forearm_pct=40, years_since_amputation=13, cause="accident", phantom_intensity=4, dash=37.5, cosmetic_years=0.0, kinematic_years=12.0, myoelectric_years=0.0, n_electrodes=12, complete=True),
        dict(subject=7, amputated_hand="right", handedness="right", age=35, height_cm=185, weight_kg=75, remaining_forearm_pct=0, years_since_amputation=7, cause="accident", phantom_intensity=0, dash=31.67, cosmetic_years=0.0, kinematic_years=0.0, myoelectric_years=6.0, n_electrodes=10, complete=True),
        dict(subject=8, amputated_hand="right", handedness="right", age=33, height_cm=175, weight_kg=80, remaining_forearm_pct=50, years_since_amputation=5, cause="accident", phantom_intensity=2, dash=33.33, cosmetic_years=0.0, kinematic_years=0.0, myoelectric_years=4.0, n_electrodes=10, complete=True),
        dict(subject=9, amputated_hand="right", handedness="right", age=44, height_cm=180, weight_kg=95, remaining_forearm_pct=90, years_since_amputation=14, cause="accident", phantom_intensity=5, dash=3.33, cosmetic_years=0.0, kinematic_years=0.0, myoelectric_years=14.0, n_electrodes=12, complete=True),
        dict(subject=10, amputated_hand="right", handedness="right", age=59, height_cm=177, weight_kg=86, remaining_forearm_pct=50, years_since_amputation=2, cause="accident", phantom_intensity=5, dash=11.67, cosmetic_years=0.0, kinematic_years=1.66, myoelectric_years=0.0, n_electrodes=12, complete=False),
        dict(subject=11, amputated_hand="right", handedness="right", age=45, height_cm=183, weight_kg=75, remaining_forearm_pct=90, years_since_amputation=5, cause="cancer", phantom_intensity=4, dash=12.5, cosmetic_years=0.0, kinematic_years=5.0, myoelectric_years=5.0, n_electrodes=12, complete=True),
    ]
)

# DB3 E1=B, E2=C, E3=D in the paper
EXERCISE_B = [
    "Thumb up",
    "Extension of index and middle, flexion of the others",
    "Flexion of ring and little finger, extension of the others",
    "Thumb opposing base of little finger",
    "Abduction of all fingers",
    "Fingers flexed together in fist",
    "Pointing index",
    "Adduction of extended fingers",
    "Wrist supination (axis: middle finger)",
    "Wrist pronation (axis: middle finger)",
    "Wrist supination (axis: little finger)",
    "Wrist pronation (axis: little finger)",
    "Wrist flexion",
    "Wrist extension",
    "Wrist radial deviation",
    "Wrist ulnar deviation",
    "Wrist extension with closed hand",
]
EXERCISE_C = [
    "Large diameter grasp",
    "Small diameter grasp",
    "Fixed hook grasp",
    "Index finger extension grasp",
    "Medium wrap",
    "Ring grasp",
    "Prismatic 4 fingers grasp",
    "Stick grasp",
    "Writing tripod grasp",
    "Power sphere grasp",
    "Three finger sphere grasp",
    "Precision sphere grasp",
    "Tripod grasp",
    "Prismatic pinch grasp",
    "Tip pinch grasp",
    "Quadpod grasp",
    "Lateral grasp",
    "Parallel extension grasp",
    "Extension type grasp",
    "Power disk grasp",
    "Open a bottle with a tripod grasp",
    "Turn a screw",
    "Cut something",
]
EXERCISE_D = [
    "Thumb flexion/extension force",
    "Index flexion/extension force",
    "Middle flexion/extension force",
    "Ring flexion/extension force",
    "Little flexion/extension force",
    "Thumb vs index force",
    "Thumb vs middle force",
    "Thumb vs ring force",
    "Thumb vs little force",
]
EXERCISE_MOVEMENTS = {1: EXERCISE_B, 2: EXERCISE_C, 3: EXERCISE_D}
EXERCISE_OFFSET = {1: 0, 2: 17, 3: 40}
N_LOCAL_MOVEMENTS = {1: 17, 2: 23, 3: 9}
N_MOVEMENTS = 49  # rest excluded


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def data_dir(root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "ninapro_db3"


def processed_dir(root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "processed"


def to_global_labels(exercise: int, labels: np.ndarray) -> np.ndarray:
    """Map per-exercise labels (0=rest, 1..N) to dataset-wide ids 0..49.

    Some official DB3 files already store restimulus in the global numbering
    (E2: 18-40, E3: 41-49). Detect that and avoid double-offsetting.
    """
    out = np.asarray(labels, dtype=np.int16)
    if out.size == 0:
        return out
    n_local = N_LOCAL_MOVEMENTS[int(exercise)]
    if int(out.max()) <= n_local:
        nz = out != 0
        out = out.copy()
        out[nz] = out[nz] + np.int16(EXERCISE_OFFSET[int(exercise)])
    return out


def global_label(exercise: int, local_label: int) -> int:
    """Map a single per-exercise stimulus to a dataset-wide class id."""
    return int(to_global_labels(exercise, np.array([local_label], dtype=np.int16))[0])


def movement_name(label: int) -> str:
    if label == 0:
        return "Rest"
    if 1 <= label <= 17:
        return EXERCISE_B[label - 1]
    if 18 <= label <= 40:
        return EXERCISE_C[label - 18]
    if 41 <= label <= 49:
        return EXERCISE_D[label - 41]
    return f"unknown_{label}"


def list_subject_files(subject: int, root: Path | None = None) -> list[Path]:
    folder = data_dir(root) / f"s{subject}"
    files = sorted(
        p for p in folder.rglob("*.mat")
        if not p.name.startswith("._") and "__MACOSX" not in p.parts
    )
    if not files:
        raise FileNotFoundError(f"No .mat files for subject {subject} in {folder}")
    return files


def _squeeze(value):
    arr = np.asarray(value)
    while arr.ndim and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def _as_1d(value) -> np.ndarray:
    arr = np.asarray(_squeeze(value)).squeeze()
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 2 and min(arr.shape) == 1:
        return arr.reshape(-1)
    return arr


def _as_2d(value) -> np.ndarray:
    arr = np.asarray(_squeeze(value))
    if arr.ndim == 1:
        return arr[:, None]
    if arr.ndim == 2:
        return arr if arr.shape[0] >= arr.shape[1] else arr.T
    raise ValueError(f"Expected 1D/2D array, got shape {arr.shape}")


def _scalar(value) -> int:
    arr = np.asarray(_squeeze(value)).squeeze()
    return int(arr.item() if arr.ndim == 0 else arr.flat[0])


@dataclass
class ExerciseRecord:
    subject: int
    exercise: int
    emg: np.ndarray  # (n_samples, n_channels)
    acc: np.ndarray | None
    glove: np.ndarray | None
    force: np.ndarray | None
    stimulus: np.ndarray
    restimulus: np.ndarray
    repetition: np.ndarray
    rerepetition: np.ndarray
    path: Path

    @property
    def n_samples(self) -> int:
        return int(self.emg.shape[0])

    @property
    def duration_s(self) -> float:
        return self.n_samples / FS

    @property
    def n_channels(self) -> int:
        return int(self.emg.shape[1])

    @property
    def labels(self) -> np.ndarray:
        return to_global_labels(self.exercise, self.restimulus)


_FNAME_RE = re.compile(r"S(\d+)_E(\d+)_A\d+", re.IGNORECASE)


def _ids_from_path(path: Path) -> tuple[int | None, int | None]:
    match = _FNAME_RE.search(path.name)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def load_exercise(path: Path) -> ExerciseRecord:
    path = Path(path)
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = {k.lower(): k for k in mat if not k.startswith("__")}

    def get(*names: str):
        for name in names:
            if name.lower() in keys:
                return mat[keys[name.lower()]]
        return None

    emg = _as_2d(get("emg", "Emg"))
    n = emg.shape[0]
    acc = get("acc", "Acc")
    glove = get("glove", "Glove")
    force = get("force", "Force")
    stimulus = _as_1d(get("stimulus", "Stimulus"))[:n]
    restimulus = _as_1d(get("restimulus", "Restimulus"))[:n]
    repetition = _as_1d(get("repetition", "Repetition"))[:n]
    rerepetition = _as_1d(get("rerepetition", "Rerepetition"))[:n]
    file_subject, file_exercise = _ids_from_path(path)
    subject = file_subject if file_subject is not None else _scalar(get("subject", "Subject"))
    raw_exercise = get("exercise", "Exercise")
    exercise = file_exercise if file_exercise is not None else _scalar(raw_exercise)
    # S3_E3 has exercise=102, use filename instead
    if exercise not in N_LOCAL_MOVEMENTS:
        if file_exercise in N_LOCAL_MOVEMENTS:
            exercise = file_exercise
        else:
            raise ValueError(f"Unknown exercise id {exercise} in {path}")
    return ExerciseRecord(
        subject=subject,
        exercise=exercise,
        emg=emg.astype(np.float32, copy=False),
        acc=None if acc is None else _as_2d(acc).astype(np.float32, copy=False)[:n],
        glove=None if glove is None else _as_2d(glove).astype(np.float32, copy=False)[:n],
        force=None if force is None else _as_2d(force).astype(np.float32, copy=False)[:n],
        stimulus=stimulus.astype(np.int16, copy=False),
        restimulus=restimulus.astype(np.int16, copy=False),
        repetition=repetition.astype(np.int16, copy=False),
        rerepetition=rerepetition.astype(np.int16, copy=False),
        path=Path(path),
    )


def load_subject(subject: int, root: Path | None = None) -> list[ExerciseRecord]:
    records = [load_exercise(p) for p in list_subject_files(subject, root)]
    records.sort(key=lambda r: r.exercise)
    return records


def bandpass_emg(emg: np.ndarray, low: float = 20.0, high: float = 450.0, order: int = 4) -> np.ndarray:
    sos = butter(order, [low, high], btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, emg, axis=0).astype(np.float32, copy=False)


def notch_emg(emg: np.ndarray, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    b, a = iirnotch(freq, q, fs=FS)
    return filtfilt(b, a, emg, axis=0).astype(np.float32, copy=False)


def preprocess_emg(emg: np.ndarray, bandpass: tuple[float, float] = (20.0, 450.0), notch: bool = True) -> np.ndarray:
    x = emg.astype(np.float32, copy=False)
    if notch:
        x = notch_emg(x)
    if bandpass is not None:
        x = bandpass_emg(x, low=bandpass[0], high=bandpass[1])
    return x


def window_emg(
    emg: np.ndarray,
    labels: np.ndarray,
    repetitions: np.ndarray,
    window_ms: int = 200,
    step_ms: int = 100,
    drop_mixed: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice EMG into overlapping windows.

    Returns windows (n, T, C), labels (n,), repetitions (n,).
    Mixed-label windows are dropped when `drop_mixed` is True.
    """
    win = int(window_ms * FS / 1000)
    step = int(step_ms * FS / 1000)
    n = emg.shape[0]
    starts = np.arange(0, n - win + 1, step, dtype=np.int64)
    xs, ys, rs = [], [], []
    for start in starts:
        sl = slice(start, start + win)
        lab = labels[sl]
        if drop_mixed and np.any(lab != lab[0]):
            continue
        xs.append(emg[sl])
        ys.append(int(lab[0]))
        rs.append(int(repetitions[sl][win // 2]))
    if not xs:
        c = emg.shape[1]
        return (
            np.empty((0, win, c), dtype=emg.dtype),
            np.empty((0,), dtype=np.int16),
            np.empty((0,), dtype=np.int16),
        )
    return np.stack(xs), np.asarray(ys, dtype=np.int16), np.asarray(rs, dtype=np.int16)


def hudgins_td(windows: np.ndarray, zc_thresh: float = 1e-5, ssc_thresh: float = 1e-5) -> np.ndarray:
    """Hudgins time-domain features plus RMS: MAV, WL, ZC, SSC, RMS per channel.

    windows: (n, T, C) -> (n, 5*C)
    """
    if windows.size == 0:
        return np.empty((0, windows.shape[-1] * 5), dtype=np.float32)
    x = windows.astype(np.float32, copy=False)
    mav = np.mean(np.abs(x), axis=1)
    wl = np.sum(np.abs(np.diff(x, axis=1)), axis=1)
    zc = np.sum((x[:, :-1] * x[:, 1:] < 0) & (np.abs(np.diff(x, axis=1)) > zc_thresh), axis=1)
    d1 = np.diff(x, axis=1)
    ssc = np.sum((d1[:, :-1] * d1[:, 1:] < 0) & (np.abs(d1[:, 1:] - d1[:, :-1]) > ssc_thresh), axis=1)
    rms = np.sqrt(np.mean(x * x, axis=1))
    return np.concatenate([mav, wl, zc, ssc, rms], axis=1).astype(np.float32, copy=False)


FEATURE_GROUPS = ("mav", "wl", "zc", "ssc", "rms")


def feature_names(n_channels: int = N_CHANNELS) -> list[str]:
    names = []
    ch = CHANNEL_NAMES[:n_channels]
    for group in FEATURE_GROUPS:
        names.extend(f"{group}_{c}" for c in ch)
    return names


def split_by_repetition(
    repetitions: np.ndarray,
    train_reps: Sequence[int] = TRAIN_REPETITIONS,
    test_reps: Sequence[int] = TEST_REPETITIONS,
) -> tuple[np.ndarray, np.ndarray]:
    train = np.isin(repetitions, train_reps)
    test = np.isin(repetitions, test_reps)
    return train, test


def inventory(root: Path | None = None) -> pd.DataFrame:
    rows = []
    for subject in range(1, N_SUBJECTS + 1):
        for path in list_subject_files(subject, root):
            rec = load_exercise(path)
            labels = rec.labels
            unique_move = [int(x) for x in np.unique(labels) if x != 0]
            unique_rep = [int(x) for x in np.unique(rec.rerepetition) if x != 0]
            ch_std = rec.emg.std(axis=0)
            dead = int(np.sum(ch_std < 1e-8))
            rows.append(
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
                    "dead_channels": dead,
                    "emg_rms_mean": float(np.sqrt(np.mean(rec.emg**2))),
                }
            )
    return pd.DataFrame(rows)


def class_counts(root: Path | None = None, subjects: Iterable[int] | None = None) -> pd.DataFrame:
    subjects = list(subjects) if subjects is not None else list(range(1, N_SUBJECTS + 1))
    rows = []
    for subject in subjects:
        for rec in load_subject(subject, root):
            labels = rec.labels
            reps = rec.rerepetition
            for lab in np.unique(labels):
                mask = labels == lab
                rows.append(
                    {
                        "subject": subject,
                        "exercise": rec.exercise,
                        "label": int(lab),
                        "name": movement_name(int(lab)),
                        "n_samples": int(mask.sum()),
                        "duration_s": float(mask.sum() / FS),
                        "n_repetitions": int(len(np.unique(reps[mask]))),
                    }
                )
    return pd.DataFrame(rows)


def dead_channel_mask(emg: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return emg.std(axis=0) < eps


def build_feature_table(
    root: Path | None = None,
    subjects: Iterable[int] | None = None,
    window_ms: int = 200,
    step_ms: int = 100,
    bandpass: tuple[float, float] = (20.0, 450.0),
    include_rest: bool = True,
) -> pd.DataFrame:
    """Window EMG and extract Hudgins TD + RMS features for classification."""
    subjects = list(subjects) if subjects is not None else list(range(1, N_SUBJECTS + 1))
    feat_cols = feature_names(N_CHANNELS)
    frames = []
    for subject in subjects:
        for rec in load_subject(subject, root):
            emg = preprocess_emg(rec.emg, bandpass=bandpass, notch=True)
            labels = rec.labels
            windows, y, reps = window_emg(
                emg, labels, rec.rerepetition, window_ms=window_ms, step_ms=step_ms
            )
            if not include_rest:
                keep = y != 0
                windows, y, reps = windows[keep], y[keep], reps[keep]
            if windows.shape[0] == 0:
                continue
            feats = hudgins_td(windows)
            split = np.full(y.shape[0], "other", dtype=object)
            split[np.isin(reps, TRAIN_REPETITIONS)] = "train"
            split[np.isin(reps, TEST_REPETITIONS)] = "test"
            frame = pd.DataFrame(feats, columns=feat_cols)
            frame.insert(0, "subject", np.int8(subject))
            frame.insert(1, "exercise", np.int8(rec.exercise))
            frame.insert(2, "label", y)
            frame.insert(3, "repetition", reps)
            frame.insert(4, "split", split)
            frames.append(frame)
    if not frames:
        raise RuntimeError("No windows were extracted. Check that DB3 files are present.")
    out = pd.concat(frames, ignore_index=True)
    out["label_name"] = out["label"].map(movement_name)
    return out
