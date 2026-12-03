"""Second-round null models for compound-to-knockout retrieval ranks."""

from __future__ import annotations

from collections.abc import Sequence
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


def _rank_matrix(score_matrix: np.ndarray) -> np.ndarray:
    scores = np.asarray(score_matrix, dtype=float)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("score_matrix must be a finite two-dimensional array")
    return np.vstack([rankdata(-row, method="min") for row in scores]).astype(np.int32)


def _validate_targets(
    n_compounds: int,
    n_genes: int,
    active_target_indices: Sequence[Sequence[int]],
) -> list[np.ndarray]:
    if len(active_target_indices) != n_compounds:
        raise ValueError("There must be one active-target index set per compound")
    targets = [np.asarray(indices, dtype=int) for indices in active_target_indices]
    if any(indices.size == 0 for indices in targets):
        raise ValueError("Every compound must have at least one active target")
    if any((indices < 0).any() or (indices >= n_genes).any() for indices in targets):
        raise ValueError("Active-target indices must refer to score_matrix columns")
    if any(len(np.unique(indices)) != len(indices) for indices in targets):
        raise ValueError("Active-target indices must be unique within each compound")
    return targets


def _safe_spearman(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if np.unique(array).size < 2:
        return float("nan")
    return float(spearmanr(np.arange(len(array)), array).statistic)


def tail_metric_permutation_null(
    score_matrix: np.ndarray,
    active_target_indices: Sequence[Sequence[int]],
    *,
    n_permutations: int = 1000,
    random_seed: int = 42,
    thresholds: Sequence[int] = (10, 37),
) -> pd.DataFrame:
    """Globally shuffle gene labels and compute top-k retrieval fractions."""
    ranks = _rank_matrix(score_matrix)
    targets = _validate_targets(ranks.shape[0], ranks.shape[1], active_target_indices)
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    if not thresholds or any(int(value) < 1 for value in thresholds):
        raise ValueError("thresholds must contain positive ranks")
    threshold_values = tuple(dict.fromkeys(int(value) for value in thresholds))
    single_target = np.asarray([len(indices) == 1 for indices in targets])
    if not single_target.any():
        raise ValueError("At least one single-target compound is required")

    rng = np.random.default_rng(random_seed)
    rows = []
    for iteration in range(n_permutations):
        shuffled_gene_indices = rng.permutation(ranks.shape[1])
        best_ranks = np.fromiter(
            (
                ranks[row_index, shuffled_gene_indices[indices]].min()
                for row_index, indices in enumerate(targets)
            ),
            dtype=np.int32,
            count=len(targets),
        )
        row: dict[str, int | float] = {"iteration": iteration}
        for group, mask in (
            ("all_compounds", np.ones(len(targets), dtype=bool)),
            ("single_target", single_target),
        ):
            for threshold in threshold_values:
                row[f"{group}_fraction_rank_le_{threshold}"] = float(
                    np.mean(best_ranks[mask] <= threshold)
                )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_tail_metrics(
    observed_ranks: Sequence[int],
    known_target_counts: Sequence[int],
    null_runs: pd.DataFrame,
    *,
    thresholds: Sequence[int] = (10, 37),
) -> pd.DataFrame:
    """Summarize observed top-k rates against permutation-null intervals."""
    ranks = np.asarray(observed_ranks, dtype=float)
    target_counts = np.asarray(known_target_counts, dtype=int)
    if ranks.ndim != 1 or target_counts.shape != ranks.shape or not len(ranks):
        raise ValueError("Observed ranks and target counts must be non-empty 1D arrays")
    if not np.isfinite(ranks).all() or (target_counts < 1).any():
        raise ValueError("Observed ranks and target counts must be valid and finite")

    groups = {
        "all_compounds": np.ones(len(ranks), dtype=bool),
        "single_target": target_counts == 1,
    }
    if not groups["single_target"].any():
        raise ValueError("At least one single-target compound is required")
    rows = []
    for group, mask in groups.items():
        for threshold in thresholds:
            column = f"{group}_fraction_rank_le_{int(threshold)}"
            null_values = null_runs[column].to_numpy(dtype=float)
            if not np.isfinite(null_values).all():
                raise ValueError(f"Null values for {column} must be finite")
            lower, upper = np.quantile(null_values, [0.025, 0.975])
            observed = float(np.mean(ranks[mask] <= int(threshold)))
            rows.append(
                {
                    "group": group,
                    "threshold": int(threshold),
                    "n_compounds": int(mask.sum()),
                    "observed_fraction": observed,
                    "null_mean_fraction": float(null_values.mean()),
                    "null_95ci_lower": float(lower),
                    "null_95ci_upper": float(upper),
                    "observed_minus_null_mean": observed - float(null_values.mean()),
                }
            )
    return pd.DataFrame(rows)


def proteasome_random_set_null(
    rank_matrix: np.ndarray,
    gene_names: Sequence[str],
    compound_names: Sequence[str],
    *,
    n_permutations: int = 1000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare PSM* best ranks with shared random sets of 12 non-PSM genes."""
    ranks = np.asarray(rank_matrix)
    genes = list(map(str, gene_names))
    compounds = list(map(str, compound_names))
    if ranks.ndim != 2 or ranks.shape[1] != len(genes):
        raise ValueError("rank_matrix columns must match gene_names")
    if ranks.shape[0] != len(compounds):
        raise ValueError("rank_matrix rows must match compound_names")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    psm_indices = np.asarray(
        [index for index, name in enumerate(genes) if re.match(r"^PSM[A-Z]", name)],
        dtype=int,
    )
    non_psm_indices = np.asarray(
        [index for index, name in enumerate(genes) if not re.match(r"^PSM[A-Z]", name)],
        dtype=int,
    )
    if len(psm_indices) != 12:
        raise ValueError(f"Expected 12 PSM* knockout profiles; found {len(psm_indices)}")
    if len(non_psm_indices) < len(psm_indices):
        raise ValueError("Not enough non-PSM knockouts to form matched random sets")
    if len(set(compounds)) != len(compounds):
        raise ValueError("compound_names must be unique")

    rng = np.random.default_rng(random_seed)
    null_values = np.empty((n_permutations, len(compounds)), dtype=np.int32)
    for iteration in range(n_permutations):
        random_set = rng.choice(non_psm_indices, size=len(psm_indices), replace=False)
        null_values[iteration] = ranks[:, random_set].min(axis=1)

    run_frame = pd.DataFrame(null_values, columns=compounds)
    run_frame.insert(0, "iteration", np.arange(n_permutations, dtype=int))
    rows = []
    for compound_index, compound in enumerate(compounds):
        observed = int(ranks[compound_index, psm_indices].min())
        values = null_values[:, compound_index]
        lower, upper = np.quantile(values, [0.025, 0.975])
        rows.append(
            {
                "compound": compound,
                "n_psm_genes": int(len(psm_indices)),
                "observed_best_psm_rank": observed,
                "null_mean_best_rank": float(values.mean()),
                "null_95ci_lower": float(lower),
                "null_95ci_upper": float(upper),
                "null_fraction_at_least_as_good": float(np.mean(values <= observed)),
                "empirical_lower_tail_p": float(
                    (1 + np.count_nonzero(values <= observed)) / (n_permutations + 1)
                ),
            }
        )
    return pd.DataFrame(rows), run_frame


def signal_matched_permutation_analysis(
    score_matrix: np.ndarray,
    active_target_indices: Sequence[Sequence[int]],
    gene_names: Sequence[str],
    gene_signal: Sequence[float],
    ranks: pd.DataFrame,
    *,
    n_permutations: int = 1000,
    random_seed: int = 42,
    target_signal_bins: int = 4,
    compound_signal_bins: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Test target-signal strata under within-stratum label permutations."""
    rank_values = _rank_matrix(score_matrix)
    targets = _validate_targets(
        rank_values.shape[0], rank_values.shape[1], active_target_indices
    )
    genes = list(map(str, gene_names))
    signal = np.asarray(gene_signal, dtype=float)
    required = {"compound", "best_target", "best_target_rank", "signal_magnitude"}
    if not required.issubset(ranks.columns):
        raise ValueError(f"ranks is missing columns: {sorted(required - set(ranks.columns))}")
    if rank_values.shape[1] != len(genes) or signal.shape != (len(genes),):
        raise ValueError("Gene names, signal values, and score matrix must align")
    if len(ranks) != rank_values.shape[0] or not np.isfinite(signal).all():
        raise ValueError("Ranks, score matrix, and gene signals must align and be finite")
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive")
    target_signal = ranks["best_target"].astype(str).map(
        dict(zip(genes, signal, strict=True))
    )
    if target_signal.isna().any():
        raise ValueError("Every best_target must have a finite knockout signal")
    computed_ranks = np.fromiter(
        (
            rank_values[row_index, indices].min()
            for row_index, indices in enumerate(targets)
        ),
        dtype=np.int32,
        count=len(targets),
    )
    saved_ranks = ranks["best_target_rank"].to_numpy(dtype=float)
    if not np.isfinite(saved_ranks).all() or not np.array_equal(
        computed_ranks, saved_ranks
    ):
        raise ValueError("Observed ranks must match active-target ranks from scores")

    _, edges = pd.qcut(
        target_signal,
        q=target_signal_bins,
        retbins=True,
        duplicates="drop",
    )
    if len(edges) < 3:
        raise ValueError("Target knockout signals do not form at least two bins")
    edges = np.asarray(edges, dtype=float)
    edges[0], edges[-1] = -np.inf, np.inf
    gene_codes = (
        pd.cut(pd.Series(signal), bins=edges, labels=False, include_lowest=True)
        .astype("int64")
        .to_numpy()
    )
    target_codes = (
        pd.cut(target_signal, bins=edges, labels=False, include_lowest=True)
        .astype("int64")
        .to_numpy()
    )
    _, compound_edges = pd.qcut(
        ranks["signal_magnitude"].astype(float),
        q=compound_signal_bins,
        retbins=True,
        duplicates="drop",
    )
    if len(compound_edges) < 3:
        raise ValueError("Compound signal magnitudes do not form at least two bins")
    compound_codes = (
        pd.qcut(
            ranks["signal_magnitude"].astype(float),
            q=compound_signal_bins,
            labels=False,
            duplicates="drop",
        )
        .astype("int64")
        .to_numpy()
    )
    n_target_bins = len(edges) - 1
    n_compound_bins = len(compound_edges) - 1
    if set(np.unique(gene_codes)) != set(range(n_target_bins)):
        raise ValueError("Every target-signal stratum must contain knockout profiles")

    observed_ranks = ranks["best_target_rank"].to_numpy(dtype=float)
    target_groups = {
        code: np.flatnonzero(target_codes == code) for code in range(n_target_bins)
    }
    grid_groups = {
        (target_code, compound_code): np.flatnonzero(
            (target_codes == target_code) & (compound_codes == compound_code)
        )
        for target_code in range(n_target_bins)
        for compound_code in range(n_compound_bins)
        if np.any((target_codes == target_code) & (compound_codes == compound_code))
    }
    target_null_columns = {
        code: f"target_Q{code + 1}_median_rank" for code in target_groups
    }
    grid_null_columns = {
        key: f"target_Q{key[0] + 1}_compound_S{key[1] + 1}_median_rank"
        for key in grid_groups
    }

    rng = np.random.default_rng(random_seed)
    null_rows = []
    null_rank_by_iteration = []
    for iteration in range(n_permutations):
        shuffled_gene_indices = np.arange(len(genes), dtype=int)
        for code in range(n_target_bins):
            stratum = np.flatnonzero(gene_codes == code)
            shuffled_gene_indices[stratum] = rng.permutation(stratum)
        permuted_best_ranks = np.fromiter(
            (
                rank_values[row_index, shuffled_gene_indices[indices]].min()
                for row_index, indices in enumerate(targets)
            ),
            dtype=np.int32,
            count=len(targets),
        )
        row: dict[str, int | float] = {"iteration": iteration}
        for code, indices in target_groups.items():
            row[target_null_columns[code]] = float(np.median(permuted_best_ranks[indices]))
        for key, indices in grid_groups.items():
            row[grid_null_columns[key]] = float(np.median(permuted_best_ranks[indices]))
        null_rows.append(row)
        null_rank_by_iteration.append(
            [row[target_null_columns[code]] for code in range(n_target_bins)]
        )
    null_runs = pd.DataFrame(null_rows)
    null_bin_medians = np.asarray(null_rank_by_iteration, dtype=float)
    null_high_low = null_bin_medians[:, -1] - null_bin_medians[:, 0]
    null_spearman = np.asarray(
        [_safe_spearman(values) for values in null_bin_medians], dtype=float
    )

    target_rows = []
    observed_bin_medians = []
    for code, indices in target_groups.items():
        observed_median = float(np.median(observed_ranks[indices]))
        observed_bin_medians.append(observed_median)
        null_values = null_runs[target_null_columns[code]].to_numpy(dtype=float)
        lower, upper = np.quantile(null_values, [0.025, 0.975])
        target_rows.append(
            {
                "target_signal_bin": f"Q{code + 1}",
                "n_gene_profiles_in_stratum": int(np.count_nonzero(gene_codes == code)),
                "n_compounds": int(len(indices)),
                "target_signal_min": float(target_signal.iloc[indices].min()),
                "target_signal_max": float(target_signal.iloc[indices].max()),
                "observed_median_rank": observed_median,
                "null_mean_median_rank": float(null_values.mean()),
                "null_95ci_lower": float(lower),
                "null_95ci_upper": float(upper),
            }
        )
    grid_rows = []
    for (target_code, compound_code), indices in grid_groups.items():
        null_values = null_runs[grid_null_columns[(target_code, compound_code)]].to_numpy(
            dtype=float
        )
        lower, upper = np.quantile(null_values, [0.025, 0.975])
        grid_rows.append(
            {
                "target_signal_bin": f"Q{target_code + 1}",
                "compound_signal_tertile": f"S{compound_code + 1}",
                "n_compounds": int(len(indices)),
                "observed_median_rank": float(np.median(observed_ranks[indices])),
                "null_mean_median_rank": float(null_values.mean()),
                "observed_minus_null_mean": float(
                    np.median(observed_ranks[indices]) - null_values.mean()
                ),
                "null_95ci_lower": float(lower),
                "null_95ci_upper": float(upper),
            }
        )

    observed_high_low = float(observed_bin_medians[-1] - observed_bin_medians[0])
    high_low_interval = np.quantile(null_high_low, [0.025, 0.975])
    rho_observed = _safe_spearman(observed_bin_medians)
    finite_null_spearman = null_spearman[np.isfinite(null_spearman)]
    rho_interval = (
        np.quantile(finite_null_spearman, [0.025, 0.975])
        if finite_null_spearman.size
        else (float("nan"), float("nan"))
    )
    monotonic_decrease = bool(np.all(np.diff(observed_bin_medians) < 0))
    trend = {
        "observed_medians_strictly_decrease": monotonic_decrease,
        "observed_spearman_rho": (
            rho_observed if np.isfinite(rho_observed) else None
        ),
        "null_mean_spearman_rho": (
            float(finite_null_spearman.mean())
            if finite_null_spearman.size
            else None
        ),
        "null_spearman_95ci_lower": (
            float(rho_interval[0]) if finite_null_spearman.size else None
        ),
        "null_spearman_95ci_upper": (
            float(rho_interval[1]) if finite_null_spearman.size else None
        ),
        "observed_high_minus_low_median_rank": observed_high_low,
        "null_mean_high_minus_low_median_rank": float(null_high_low.mean()),
        "null_high_minus_low_95ci_lower": float(high_low_interval[0]),
        "null_high_minus_low_95ci_upper": float(high_low_interval[1]),
        "empirical_lower_tail_p_for_high_minus_low": float(
            (1 + np.count_nonzero(null_high_low <= observed_high_low))
            / (n_permutations + 1)
        ),
        "null_fraction_with_strictly_decreasing_medians": float(
            np.mean(np.all(np.diff(null_bin_medians, axis=1) < 0, axis=1))
        ),
        "improving_trend_beyond_signal_matched_null": bool(
            monotonic_decrease and observed_high_low < high_low_interval[0]
        ),
        "trend_decision_rule": (
            "The observed median rank must strictly decrease across target-signal "
            "bins and its high-minus-low contrast must be below the 2.5th percentile "
            "of the signal-matched null."
        ),
    }
    return pd.DataFrame(target_rows), pd.DataFrame(grid_rows), null_runs, trend
