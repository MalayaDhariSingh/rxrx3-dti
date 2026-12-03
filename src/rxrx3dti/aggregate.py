"""Embedding aggregation at well, perturbation, and concentration levels."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def perturbation_label(treatment: str) -> str:
    """Match the official notebook's guide/control suffix handling."""
    if not isinstance(treatment, str):
        raise ValueError(f"Treatment must be a string, got {type(treatment).__name__}")
    return treatment if "_control" in treatment else treatment.split("_", maxsplit=1)[0]


def aggregate_wells(
    embedding_rows: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    well_col: str = "well_id",
    feature_prefix: str = "feature_",
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    """Mean-aggregate embedding tiles by well and attach the matching metadata."""
    if well_col not in embedding_rows or well_col not in metadata:
        raise ValueError(f"Both inputs must contain {well_col!r}")
    feature_cols = [name for name in embedding_rows if name.startswith(feature_prefix)]
    if not feature_cols:
        raise ValueError(f"No embedding columns start with {feature_prefix!r}")
    if metadata[well_col].duplicated().any():
        raise ValueError(f"Metadata contains duplicate {well_col} rows")
    per_well = embedding_rows.groupby(well_col, sort=False)[feature_cols].mean()
    joined = metadata.set_index(well_col).join(per_well, how="inner", validate="one_to_one")
    if joined.empty:
        raise ValueError("No matching wells between metadata and embedding parquet")
    features = joined[feature_cols].to_numpy(dtype=np.float64)
    return features, joined.reset_index(), feature_cols


def aggregate_perturbations(
    embeddings: np.ndarray,
    metadata: pd.DataFrame,
    *,
    feature_columns: Iterable[str] | None = None,
    method: str = "mean",
    remove_compound_controls: bool = True,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Aggregate well profiles to perturbation and concentration profiles."""
    if len(embeddings) != len(metadata):
        raise ValueError("embeddings and metadata must have matching row counts")
    if method not in {"mean", "median"}:
        raise ValueError("method must be 'mean' or 'median'")
    feature_columns = list(feature_columns or [])
    meta = metadata.reset_index(drop=True).copy()
    if "treatment" not in meta:
        raise ValueError("metadata must include 'treatment'")
    if "perturbation_type" not in meta:
        raise ValueError("metadata must include 'perturbation_type'")
    meta["perturbation"] = meta["treatment"].map(perturbation_label)
    if "concentration" not in meta:
        meta["concentration"] = np.nan

    keep = np.ones(len(meta), dtype=bool)
    if remove_compound_controls:
        is_compound_control = meta["perturbation_type"].eq("COMPOUND") & meta[
            "perturbation"
        ].astype(str).str.contains("_control", regex=False)
        keep &= ~is_compound_control.to_numpy()
    meta = meta.loc[keep].reset_index(drop=True)
    x = np.asarray(embeddings)[keep]

    grouping = ["perturbation_type", "perturbation", "concentration"]
    reducer = np.mean if method == "mean" else np.median
    rows: list[np.ndarray] = []
    records: list[dict[str, object]] = []
    for key, positions in meta.groupby(grouping, dropna=False, sort=True).indices.items():
        rows.append(reducer(x[np.asarray(positions, dtype=int)], axis=0))
        type_name, perturbation, concentration = key
        records.append(
            {
                "perturbation_type": type_name,
                "perturbation": perturbation,
                "concentration": concentration,
            }
        )
    if not rows:
        raise ValueError("No perturbation profiles remain after filtering")
    result_meta = pd.DataFrame.from_records(records)
    if feature_columns and len(feature_columns) != len(rows[0]):
        raise ValueError("feature_columns do not match embedding dimensions")
    return np.vstack(rows), result_meta
