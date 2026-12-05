"""Mixed-class K-means/GMM baseline on TD features. Not the Zheng method."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    homogeneity_completeness_v_measure,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .ninapro import feature_names

META_COLS = {"subject", "exercise", "label", "repetition", "split", "label_name"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    known = feature_names()
    cols = [c for c in known if c in df.columns]
    if cols:
        return cols
    return [c for c in df.columns if c not in META_COLS]


def matrices(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = df[feature_columns(df)].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int16)
    return x, y


def downsample_rest(df: pd.DataFrame, random_state: int = 0) -> pd.DataFrame:
    """Cap rest windows at the median movement-class count."""
    move = df[df["label"] != 0]
    rest = df[df["label"] == 0]
    if rest.empty or move.empty:
        return df.reset_index(drop=True)
    n = int(move.groupby("label").size().median())
    n = max(1, min(n, len(rest)))
    rest = rest.sample(n=n, random_state=random_state)
    return pd.concat([move, rest], ignore_index=True)


def majority_map(y_true: np.ndarray, clusters: np.ndarray) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for cluster in np.unique(clusters):
        labels, counts = np.unique(y_true[clusters == cluster], return_counts=True)
        mapping[int(cluster)] = int(labels[int(np.argmax(counts))])
    return mapping


def hungarian_map(y_true: np.ndarray, clusters: np.ndarray) -> dict[int, int]:
    """One-to-one cluster→label assignment; leftover clusters fall back to majority."""
    cluster_ids = np.unique(clusters)
    label_ids = np.unique(y_true)
    table = np.zeros((len(cluster_ids), len(label_ids)), dtype=np.int64)
    for i, cluster in enumerate(cluster_ids):
        for j, lab in enumerate(label_ids):
            table[i, j] = np.sum((clusters == cluster) & (y_true == lab))
    ri, ci = linear_sum_assignment(-table)
    mapping = {int(cluster_ids[i]): int(label_ids[j]) for i, j in zip(ri, ci)}
    for cluster in cluster_ids:
        if int(cluster) not in mapping:
            mapping[int(cluster)] = majority_map(y_true, clusters)[int(cluster)]
    return mapping


def apply_map(clusters: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    return np.array([mapping[int(c)] for c in clusters], dtype=np.int16)


def make_embedder(pca_var: float = 0.95, random_state: int = 0) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=pca_var, svd_solver="full", random_state=random_state)),
        ]
    )


def make_clusterer(method: str, k: int, random_state: int = 0):
    method = method.lower()
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=random_state)
    if method == "minibatch":
        return MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=2048, random_state=random_state)
    if method == "gmm":
        return GaussianMixture(
            n_components=k,
            covariance_type="diag",
            n_init=1,
            max_iter=200,
            random_state=random_state,
        )
    raise ValueError(f"Unknown clustering method: {method}")


@dataclass
class ClusterResult:
    subject: int
    method: str
    k: int
    n_classes: int
    n_train: int
    n_test: int
    pca_dims: int
    train_ari: float
    train_nmi: float
    train_v: float
    accuracy: float
    balanced_accuracy: float
    pred: np.ndarray
    y_test: np.ndarray
    clusters_test: np.ndarray
    mapping: dict[int, int]


def run_subject(
    df: pd.DataFrame,
    subject: int,
    method: str = "kmeans",
    k: int | None = None,
    prototypes: int = 1,
    drop_rest: bool = False,
    downsample_rest_cls: bool = True,
    map_mode: str = "majority",
    pca_var: float = 0.95,
    random_state: int = 0,
) -> ClusterResult:
    sub = df[(df["subject"] == subject) & (df["split"].isin(["train", "test"]))].copy()
    if drop_rest:
        sub = sub[sub["label"] != 0]
    train = sub[sub["split"] == "train"]
    test = sub[sub["split"] == "test"]
    if downsample_rest_cls and not drop_rest:
        train = downsample_rest(train, random_state=random_state)

    x_train, y_train = matrices(train)
    x_test, y_test = matrices(test)
    n_classes = int(pd.unique(y_train).size)
    if k is None:
        k = max(2, n_classes * prototypes)

    embedder = make_embedder(pca_var=pca_var, random_state=random_state)
    z_train = embedder.fit_transform(x_train)
    z_test = embedder.transform(x_test)
    clusterer = make_clusterer(method, k, random_state=random_state)
    clusterer.fit(z_train)
    cl_train = clusterer.predict(z_train)
    cl_test = clusterer.predict(z_test)

    mapper = hungarian_map if map_mode == "hungarian" else majority_map
    mapping = mapper(y_train, cl_train)
    pred = apply_map(cl_test, mapping)

    h, c, v = homogeneity_completeness_v_measure(y_train, cl_train)
    return ClusterResult(
        subject=subject,
        method=method,
        k=int(k),
        n_classes=n_classes,
        n_train=int(len(y_train)),
        n_test=int(len(y_test)),
        pca_dims=int(z_train.shape[1]),
        train_ari=float(adjusted_rand_score(y_train, cl_train)),
        train_nmi=float(normalized_mutual_info_score(y_train, cl_train)),
        train_v=float(v),
        accuracy=float(accuracy_score(y_test, pred)),
        balanced_accuracy=float(balanced_accuracy_score(y_test, pred)),
        pred=pred,
        y_test=y_test,
        clusters_test=cl_test,
        mapping=mapping,
    )


def result_row(res: ClusterResult) -> dict:
    return {
        "subject": res.subject,
        "method": res.method,
        "k": res.k,
        "n_classes": res.n_classes,
        "n_train": res.n_train,
        "n_test": res.n_test,
        "pca_dims": res.pca_dims,
        "train_ARI": res.train_ari,
        "train_NMI": res.train_nmi,
        "train_V": res.train_v,
        "accuracy": res.accuracy,
        "balanced_acc": res.balanced_accuracy,
    }


def k_sweep(
    x: np.ndarray,
    y: np.ndarray,
    ks: list[int],
    random_state: int = 0,
    max_silhouette: int = 4000,
) -> pd.DataFrame:
    embedder = make_embedder(random_state=random_state)
    z = embedder.fit_transform(x)
    rng = np.random.default_rng(random_state)
    if len(z) > max_silhouette:
        idx = rng.choice(len(z), size=max_silhouette, replace=False)
        z_s, y_s = z[idx], y[idx]
    else:
        z_s, y_s = z, y
    rows = []
    for k in ks:
        model = MiniBatchKMeans(n_clusters=k, n_init=10, batch_size=2048, random_state=random_state)
        labels = model.fit_predict(z)
        labels_s = labels[idx] if len(z) > max_silhouette else labels
        rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(z_s, labels_s, metric="euclidean")),
                "ARI": float(adjusted_rand_score(y, labels)),
                "NMI": float(normalized_mutual_info_score(y, labels)),
            }
        )
    return pd.DataFrame(rows)
