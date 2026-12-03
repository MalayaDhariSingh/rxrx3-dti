"""Control-only alignment methods for RxRx3-core embeddings."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


ALIGNMENT_MODES = ("none", "center", "center_scale", "pca_control", "pca_cs")


def _control_mask(metadata: pd.DataFrame, control_key: str) -> np.ndarray:
    if "perturbation" in metadata:
        labels = metadata["perturbation"]
    elif "treatment" in metadata:
        labels = metadata["treatment"]
    else:
        raise ValueError("metadata must include 'perturbation' or 'treatment'")
    mask = labels.eq(control_key).to_numpy()
    if not mask.any():
        raise ValueError(f"No control samples found for {control_key!r}")
    return mask


def _batch_masks(metadata: pd.DataFrame, batch_col: str) -> list[tuple[object, np.ndarray]]:
    if batch_col not in metadata:
        raise ValueError(f"batch column {batch_col!r} is missing from metadata")
    values = metadata[batch_col]
    return [(batch, values.eq(batch).to_numpy()) for batch in values.drop_duplicates()]


def align_embeddings(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    mode: str = "pca_cs",
    *,
    control_key: str = "EMPTY_control",
    batch_col: str = "experiment_name",
    control_only: bool = True,
) -> np.ndarray:
    """Align profiles using control samples only for every learned statistic.

    ``pca_cs`` matches the official RxRx3-core notebook: fit a full PCA on pooled
    controls, transform all profiles, then standardize with each batch's controls.
    """
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim != 2 or len(x) != len(metadata):
        raise ValueError("embeddings must be 2D and have one row per metadata row")
    if mode not in ALIGNMENT_MODES:
        raise ValueError(f"Unknown alignment mode {mode!r}; expected one of {ALIGNMENT_MODES}")
    if mode == "none":
        return x.copy()

    controls = _control_mask(metadata, control_key)
    batches = _batch_masks(metadata, batch_col)
    if not control_only:
        raise ValueError("Only control-derived alignment statistics are supported")

    if mode == "pca_control":
        pca = PCA(n_components=min(x.shape[1], int(controls.sum())), whiten=True)
        return pca.fit(x[controls]).transform(x)
    if mode == "pca_cs":
        pca = PCA(n_components=min(x.shape[1], int(controls.sum())), whiten=False)
        x = pca.fit(x[controls]).transform(x)

    aligned = x.copy()
    for _, batch_mask in batches:
        batch_controls = batch_mask & controls
        if not batch_controls.any():
            raise ValueError("Every alignment batch must contain at least one control")
        if mode == "center":
            center = x[batch_controls].mean(axis=0)
            aligned[batch_mask] = x[batch_mask] - center
        else:
            scaler = StandardScaler().fit(x[batch_controls])
            aligned[batch_mask] = scaler.transform(x[batch_mask])
    return aligned


def cosine_scores(
    compounds: np.ndarray, genes: np.ndarray, similarity: str = "abs_cosine"
) -> np.ndarray:
    """Return pairwise cosine scores, optionally treating opposite directions alike."""
    compounds = np.asarray(compounds, dtype=float)
    genes = np.asarray(genes, dtype=float)
    if compounds.ndim != 2 or genes.ndim != 2 or compounds.shape[1] != genes.shape[1]:
        raise ValueError("compound and gene arrays must be 2D with matching feature dimensions")
    if similarity not in {"cosine", "abs_cosine", "correlation"}:
        raise ValueError("similarity must be cosine, abs_cosine, or correlation")
    if similarity == "correlation":
        compounds = compounds - compounds.mean(axis=1, keepdims=True)
        genes = genes - genes.mean(axis=1, keepdims=True)
    compound_norm = np.linalg.norm(compounds, axis=1, keepdims=True)
    gene_norm = np.linalg.norm(genes, axis=1, keepdims=True).T
    denom = compound_norm @ gene_norm
    scores = np.divide(compounds @ genes.T, denom, out=np.zeros((len(compounds), len(genes))), where=denom > 0)
    scores = np.clip(scores, -1.0, 1.0)
    return np.abs(scores) if similarity == "abs_cosine" else scores
