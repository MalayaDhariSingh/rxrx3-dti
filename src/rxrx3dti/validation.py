"""Validation analyses for compound-to-knockout retrieval ranks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def gene_label_permutation_null(
    score_matrix: np.ndarray,
    active_target_indices: Sequence[Sequence[int]],
    *,
    n_permutations: int = 1000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Shuffle gene-to-profile labels globally, preserving each target-set size."""
    scores = np.asarray(score_matrix, dtype=float)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("score_matrix must be a finite two-dimensional array")
    if len(active_target_indices) != len(scores):
        raise ValueError("There must be one active-target index set per compound")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    target_indices = [np.asarray(indices, dtype=int) for indices in active_target_indices]
    if any(not len(indices) for indices in target_indices):
        raise ValueError("Every compound must have at least one active target")
    if any(
        (indices < 0).any() or (indices >= scores.shape[1]).any()
        for indices in target_indices
    ):
        raise ValueError("Active-target indices must refer to score_matrix columns")
    single_target = np.asarray([len(indices) == 1 for indices in target_indices])
    if not single_target.any():
        raise ValueError("At least one single-target compound is required")

    rank_matrix = np.vstack(
        [rankdata(-row, method="min").astype(np.int32) for row in scores]
    )
    rng = np.random.default_rng(random_seed)
    rows = []
    for iteration in range(n_permutations):
        shuffled_gene_indices = rng.permutation(scores.shape[1])
        permuted_best_ranks = np.fromiter(
            (
                rank_matrix[row_index, shuffled_gene_indices[targets]].min()
                for row_index, targets in enumerate(target_indices)
            ),
            dtype=np.int32,
            count=len(target_indices),
        )
        rows.append(
            {
                "iteration": iteration,
                "median_rank_all": float(np.median(permuted_best_ranks)),
                "median_rank_single_target": float(
                    np.median(permuted_best_ranks[single_target])
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_permutation_null(
    observed_all: Sequence[float],
    observed_single_target: Sequence[float],
    null_runs: pd.DataFrame,
) -> pd.DataFrame:
    """Compare observed median ranks with the permutation median-rank intervals."""
    rows = []
    for group, observed, column in (
        ("all_compounds", observed_all, "median_rank_all"),
        ("single_target", observed_single_target, "median_rank_single_target"),
    ):
        values = np.asarray(observed, dtype=float)
        null_values = null_runs[column].to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError(f"Observed ranks for {group} must be finite and non-empty")
        lower, upper = np.quantile(null_values, [0.025, 0.975])
        rows.append(
            {
                "group": group,
                "n_compounds": int(len(values)),
                "observed_median_rank": float(np.median(values)),
                "null_median_rank": float(np.median(null_values)),
                "null_95ci_lower": float(lower),
                "null_95ci_upper": float(upper),
                "observed_within_null_95ci": bool(
                    lower <= np.median(values) <= upper
                ),
            }
        )
    return pd.DataFrame(rows)
