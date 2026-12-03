import numpy as np
import pandas as pd
from scipy.stats import rankdata

from rxrx3dti.validation_v2 import (
    proteasome_random_set_null,
    signal_matched_permutation_analysis,
    summarize_tail_metrics,
    tail_metric_permutation_null,
)


def test_tail_metric_null_is_seeded_and_summarizes_both_groups():
    scores = np.array(
        [
            [0.9, 0.6, 0.4, 0.1, 0.0],
            [0.2, 0.8, 0.7, 0.1, 0.0],
            [0.1, 0.3, 0.2, 0.9, 0.0],
            [0.0, 0.2, 0.1, 0.3, 0.8],
        ]
    )
    targets = [[0], [1, 2], [3], [4]]
    first = tail_metric_permutation_null(
        scores, targets, n_permutations=20, random_seed=7, thresholds=(1, 3)
    )
    second = tail_metric_permutation_null(
        scores, targets, n_permutations=20, random_seed=7, thresholds=(1, 3)
    )
    pd.testing.assert_frame_equal(first, second)
    assert first.columns.tolist() == [
        "iteration",
        "all_compounds_fraction_rank_le_1",
        "all_compounds_fraction_rank_le_3",
        "single_target_fraction_rank_le_1",
        "single_target_fraction_rank_le_3",
    ]
    summary = summarize_tail_metrics(
        [1, 2, 4, 5], [1, 2, 1, 1], first, thresholds=(1, 3)
    )
    assert summary["group"].tolist() == [
        "all_compounds",
        "all_compounds",
        "single_target",
        "single_target",
    ]
    assert summary["threshold"].tolist() == [1, 3, 1, 3]
    assert summary.loc[0, "observed_fraction"] == 0.25


def test_proteasome_random_set_null_uses_non_psm_profiles_and_seed():
    genes = [f"PSMA{index}" for index in range(1, 13)] + [
        f"G{index}" for index in range(20)
    ]
    ranks = np.tile(np.arange(1, 33), (4, 1))
    compounds = ["MLN2238", "MLN9708", "Carfilzomib", "Bortezomib"]
    first_summary, first_runs = proteasome_random_set_null(
        ranks, genes, compounds, n_permutations=30, random_seed=9
    )
    second_summary, second_runs = proteasome_random_set_null(
        ranks, genes, compounds, n_permutations=30, random_seed=9
    )
    pd.testing.assert_frame_equal(first_summary, second_summary)
    pd.testing.assert_frame_equal(first_runs, second_runs)
    assert first_summary["observed_best_psm_rank"].tolist() == [1, 1, 1, 1]
    assert (first_summary["null_95ci_lower"] > 12).all()
    assert first_runs.shape == (30, 5)


def test_signal_matched_null_reports_bins_and_compound_signal_grid():
    gene_names = [f"G{index}" for index in range(8)]
    targets = [[1], [3], [5], [7]]
    scores = np.zeros((4, 8), dtype=float)
    for row_index, target in enumerate(targets):
        order = [target[0]] + [index for index in range(8) if index != target[0]]
        scores[row_index, order] = np.arange(8, 0, -1)
    observed_ranks = np.asarray(
        [
            rankdata(-scores[row_index], method="min")[target[0]]
            for row_index, target in enumerate(targets)
        ],
        dtype=int,
    )
    ranks = pd.DataFrame(
        {
            "compound": [f"C{index}" for index in range(4)],
            "best_target": [gene_names[target[0]] for target in targets],
            "best_target_rank": observed_ranks,
            "n_known_targets": [1] * 4,
            "signal_magnitude": [1.0, 2.0, 3.0, 4.0],
        }
    )
    first = signal_matched_permutation_analysis(
        scores,
        targets,
        gene_names,
        np.arange(1.0, 9.0),
        ranks,
        n_permutations=25,
        random_seed=4,
    )
    second = signal_matched_permutation_analysis(
        scores,
        targets,
        gene_names,
        np.arange(1.0, 9.0),
        ranks,
        n_permutations=25,
        random_seed=4,
    )
    target_bins, grid, null_runs, trend = first
    pd.testing.assert_frame_equal(target_bins, second[0])
    pd.testing.assert_frame_equal(grid, second[1])
    pd.testing.assert_frame_equal(null_runs, second[2])
    assert target_bins["target_signal_bin"].tolist() == ["Q1", "Q2", "Q3", "Q4"]
    assert set(grid["compound_signal_tertile"]) <= {"S1", "S2", "S3"}
    assert len(grid) == 4
    assert null_runs.shape[0] == 25
    assert "improving_trend_beyond_signal_matched_null" in trend
