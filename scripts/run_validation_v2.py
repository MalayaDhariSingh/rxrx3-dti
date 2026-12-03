"""Generate tail, proteasome random-set, and signal-matched validations."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from rxrx3dti.analysis import compute_signal_magnitudes
from rxrx3dti.benchmark import precompute_dti_scores
from rxrx3dti.data import load_or_prepare_cached_map
from rxrx3dti.validation_v2 import (
    proteasome_random_set_null,
    signal_matched_permutation_analysis,
    summarize_tail_metrics,
    tail_metric_permutation_null,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "validation_v2"
FIGURES = OUTPUT / "figures"
N_PERMUTATIONS = 1000
SEED = 42
PROTEASOME_COMPOUNDS = ("MLN2238", "MLN9708", "Carfilzomib", "Bortezomib")


def _active_targets(
    truth: pd.DataFrame,
    compounds: list[str],
    gene_index: dict[str, int],
) -> dict[str, list[int]]:
    active_truth = truth.loc[truth["nM_value"].le(1000)]
    targets = {}
    for compound in compounds:
        names = set(
            active_truth.loc[
                active_truth["treatment"].astype(str).eq(compound), "gene_symbol"
            ]
            .dropna()
            .astype(str)
        )
        indices = sorted(gene_index[name] for name in names if name in gene_index)
        if indices:
            targets[compound] = indices
    return targets


def _load_scores() -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    best = json.loads(
        (ROOT / "results" / "best_pipeline.json").read_text(encoding="utf-8")
    )
    features, metadata = load_or_prepare_cached_map(
        alignment=str(best["mode"]),
        batch_col=str(best["batch_col"]),
    )
    truth = pd.read_csv(ROOT / "data" / "raw" / "compound_gene_interactions.csv")
    ranks = pd.read_csv(ROOT / "results" / "compound_retrieval_ranks.csv")
    compounds = ranks["compound"].astype(str).tolist()
    gene_mask = metadata["perturbation_type"].eq("CRISPR") & metadata[
        "perturbation"
    ].ne("EMPTY_control")
    gene_names = sorted(metadata.loc[gene_mask, "perturbation"].astype(str).unique())
    gene_positions = {
        str(row.perturbation): index
        for index, row in enumerate(metadata.itertuples(index=False))
        if row.perturbation_type == "CRISPR"
        and str(row.perturbation) != "EMPTY_control"
    }
    if set(gene_positions) != set(gene_names):
        raise ValueError("Expected one aligned feature profile per knockout label")
    gene_features = np.stack(
        [np.asarray(features[gene_positions[name]], dtype=float) for name in gene_names]
    )
    gene_index = {name: index for index, name in enumerate(gene_names)}
    active_targets = _active_targets(truth, compounds, gene_index)
    if set(active_targets) != set(compounds):
        raise ValueError("Rank table compounds do not match active knockout targets")

    signal_magnitudes = compute_signal_magnitudes(features, metadata)
    score_map, scored_genes = precompute_dti_scores(
        features,
        metadata,
        truth,
        strategy=str(best["strategy"]),
        similarity=str(best["similarity"]),
        selected_concentration=best.get("selected_concentration"),
        signal_magnitudes=signal_magnitudes,
        candidate_gene_pool=gene_names,
        compound_subset=compounds,
    )
    if scored_genes != gene_names:
        raise ValueError("Score-matrix knockout order differs from metadata gene order")
    if set(score_map) != set(compounds):
        raise ValueError("The pipeline score map does not match ranked compounds")
    score_matrix = np.vstack([score_map[name] for name in compounds])
    rank_matrix = np.vstack(
        [rankdata(-row, method="min") for row in score_matrix]
    ).astype(np.int32)

    active_indices = [active_targets[name] for name in compounds]
    for row_index, indices in enumerate(active_indices):
        computed_rank = int(rank_matrix[row_index, indices].min())
        saved_rank = int(ranks.iloc[row_index]["best_target_rank"])
        if computed_rank != saved_rank:
            raise ValueError(
                f"Saved best-target rank for {compounds[row_index]!r} is "
                f"{saved_rank}, recomputed rank is {computed_rank}"
            )
    control_mask = metadata["perturbation"].astype(str).eq("EMPTY_control").to_numpy()
    control_centroid = np.asarray(features[control_mask], dtype=float).mean(axis=0)
    gene_signal = np.linalg.norm(gene_features - control_centroid, axis=1)
    return ranks, gene_names, score_matrix, gene_signal


def _plot_tail_metrics(summary: pd.DataFrame) -> None:
    labels = [
        f"{row.group.replace('_', ' ').title()} · rank ≤ {row.threshold}"
        for row in summary.itertuples(index=False)
    ]
    positions = np.arange(len(summary))
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for index, row in enumerate(summary.itertuples(index=False)):
        axis.errorbar(
            row.null_mean_fraction,
            index,
            xerr=[
                [row.null_mean_fraction - row.null_95ci_lower],
                [row.null_95ci_upper - row.null_mean_fraction],
            ],
            fmt="o",
            color="#4c78a8",
            capsize=4,
            label="Permutation null mean (95% interval)" if index == 0 else None,
        )
        axis.scatter(
            row.observed_fraction,
            index,
            marker="D",
            s=48,
            color="#e45756",
            label="Observed" if index == 0 else None,
            zorder=3,
        )
    axis.set_yticks(positions, labels)
    axis.set_xlim(left=0)
    axis.set_xlabel("Fraction of compounds meeting the top-k rank cutoff")
    axis.set_title("Top-k retrieval rates versus global gene-label null")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "tail_metrics.png", dpi=180)
    plt.close(figure)


def _plot_proteasome_null(summary: pd.DataFrame) -> None:
    ordered = summary.sort_values("observed_best_psm_rank").reset_index(drop=True)
    figure, axis = plt.subplots(figsize=(8, 4.8))
    for position, row in enumerate(ordered.itertuples(index=False)):
        axis.errorbar(
            row.null_mean_best_rank,
            position,
            xerr=[
                [row.null_mean_best_rank - row.null_95ci_lower],
                [row.null_95ci_upper - row.null_mean_best_rank],
            ],
            fmt="o",
            color="#4c78a8",
            capsize=4,
            label="Random 12-gene set mean (95% interval)" if position == 0 else None,
        )
        axis.scatter(
            row.observed_best_psm_rank,
            position,
            marker="D",
            s=48,
            color="#e45756",
            label="PSM* set" if position == 0 else None,
            zorder=3,
        )
    axis.set_yticks(np.arange(len(ordered)), ordered["compound"])
    axis.set_xlabel("Best rank among the 12 selected knockout profiles (lower is better)")
    axis.set_title("Proteasome-knockout ranks versus random non-PSM sets")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(FIGURES / "proteasome_random_set_null.png", dpi=180)
    plt.close(figure)


def _plot_signal_matched(
    target_summary: pd.DataFrame,
    grid_summary: pd.DataFrame,
) -> None:
    figure, (axis, heat_axis) = plt.subplots(
        1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )
    positions = np.arange(len(target_summary))
    for index, row in enumerate(target_summary.itertuples(index=False)):
        axis.errorbar(
            row.null_mean_median_rank,
            index,
            xerr=[
                [row.null_mean_median_rank - row.null_95ci_lower],
                [row.null_95ci_upper - row.null_mean_median_rank],
            ],
            fmt="o",
            color="#4c78a8",
            capsize=4,
            label="Within-signal-bin null (95% interval)" if index == 0 else None,
        )
        axis.scatter(
            row.observed_median_rank,
            index,
            marker="D",
            s=46,
            color="#e45756",
            label="Observed" if index == 0 else None,
            zorder=3,
        )
    axis.set_yticks(positions, target_summary["target_signal_bin"])
    axis.invert_yaxis()
    axis.set_xlabel("Median best-target rank")
    axis.set_title("Target signal quartiles")
    axis.grid(axis="x", alpha=0.25)
    axis.legend(frameon=False, fontsize=8)

    pivot = grid_summary.pivot(
        index="target_signal_bin",
        columns="compound_signal_tertile",
        values="observed_minus_null_mean",
    )
    pivot = pivot.reindex(
        index=target_summary["target_signal_bin"],
        columns=sorted(pivot.columns),
    )
    values = pivot.to_numpy(dtype=float)
    image = heat_axis.imshow(
        values,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-max(1.0, float(np.nanmax(np.abs(values)))),
        vmax=max(1.0, float(np.nanmax(np.abs(values)))),
    )
    heat_axis.set_xticks(
        np.arange(len(pivot.columns)),
        [f"Compound {label}" for label in pivot.columns],
    )
    heat_axis.set_yticks(np.arange(len(pivot.index)), pivot.index)
    heat_axis.set_title("Rank difference from null by compound signal")
    heat_axis.set_xlabel("Compound signal tertile")
    for row_index, row in enumerate(pivot.index):
        for column_index, column in enumerate(pivot.columns):
            cell = grid_summary.loc[
                grid_summary["target_signal_bin"].eq(row)
                & grid_summary["compound_signal_tertile"].eq(column)
            ]
            if not cell.empty:
                item = cell.iloc[0]
                heat_axis.text(
                    column_index,
                    row_index,
                    f"{item['observed_median_rank']:.0f}/"
                    f"{item['null_mean_median_rank']:.0f}\n"
                    f"n={int(item['n_compounds'])}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#202020",
                )
    figure.colorbar(
        image,
        ax=heat_axis,
        label="Observed minus null median rank (negative is better)",
    )
    figure.suptitle("Signal-matched target retrieval validation")
    figure.tight_layout()
    figure.savefig(FIGURES / "signal_matched_bins.png", dpi=180)
    plt.close(figure)


def _markdown_table(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    float_columns: set[str],
    precision: int,
) -> str:
    headers = list(columns)
    rows = []
    for values in frame[columns].itertuples(index=False, name=None):
        rows.append(
            [
                f"{value:.{precision}f}"
                if column in float_columns
                else str(value)
                for column, value in zip(columns, values, strict=True)
            ]
        )
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    header_line = "| " + " | ".join(
        header.ljust(widths[index]) for index, header in enumerate(headers)
    ) + " |"
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator, *body])


def _write_summary(
    tail_summary: pd.DataFrame,
    proteasome_summary: pd.DataFrame,
    target_summary: pd.DataFrame,
    grid_summary: pd.DataFrame,
    trend: dict,
) -> None:
    tail_table = _markdown_table(
        tail_summary.rename(
            columns={
                "observed_fraction": "Observed",
                "null_mean_fraction": "Null mean",
                "null_95ci_lower": "Null 2.5%",
                "null_95ci_upper": "Null 97.5%",
            }
        ),
        [
            "group",
            "threshold",
            "n_compounds",
            "Observed",
            "Null mean",
            "Null 2.5%",
            "Null 97.5%",
        ],
        float_columns={"Observed", "Null mean", "Null 2.5%", "Null 97.5%"},
        precision=4,
    )
    proteasome_table = _markdown_table(
        proteasome_summary,
        [
            "compound",
            "observed_best_psm_rank",
            "null_mean_best_rank",
            "null_95ci_lower",
            "null_95ci_upper",
            "empirical_lower_tail_p",
        ],
        float_columns={
            "null_mean_best_rank",
            "null_95ci_lower",
            "null_95ci_upper",
            "empirical_lower_tail_p",
        },
        precision=2,
    )
    signal_table = _markdown_table(
        target_summary,
        [
            "target_signal_bin",
            "n_compounds",
            "target_signal_min",
            "target_signal_max",
            "observed_median_rank",
            "null_mean_median_rank",
            "null_95ci_lower",
            "null_95ci_upper",
        ],
        float_columns={
            "target_signal_min",
            "target_signal_max",
            "observed_median_rank",
            "null_mean_median_rank",
            "null_95ci_lower",
            "null_95ci_upper",
        },
        precision=2,
    )
    grid_cells = []
    for row in grid_summary.itertuples(index=False):
        grid_cells.append(
            {
                "target_signal_bin": row.target_signal_bin,
                "compound_signal_tertile": row.compound_signal_tertile,
                "observed/null (n)": (
                    f"{row.observed_median_rank:.0f}/"
                    f"{row.null_mean_median_rank:.0f} (n={row.n_compounds})"
                ),
            }
        )
    grid_table = _markdown_table(
        pd.DataFrame(grid_cells),
        ["target_signal_bin", "compound_signal_tertile", "observed/null (n)"],
        float_columns=set(),
        precision=0,
    )
    trend_label = (
        "Yes"
        if trend["improving_trend_beyond_signal_matched_null"]
        else "No"
    )
    lines = [
        "# Retrieval-rank validation v2",
        "",
        "All scores use the existing best Phase 2 pipeline and the full set of 735 non-control knockout profiles. These analyses write only to `results/validation_v2/`; earlier outputs are unchanged.",
        "",
        f"Permutation analyses use {N_PERMUTATIONS:,} replicates and seed {SEED}. Exact retrieval ranks use minimum/competition ranking for ties.",
        "",
        "## 1. Tail retrieval rates",
        "",
        "The global null shuffles gene labels across the knockout set, preserving each compound's active-target count and overlap among target sets. Top 5% is rank ≤ 37 of 735 knockouts.",
        "",
        tail_table,
        "",
        "![Tail retrieval rates](figures/tail_metrics.png)",
        "",
        "## 2. Proteasome random-set comparison",
        "",
        "For each inhibitor, the observed value is its best rank among the 12 PSM* knockouts. Each null replicate uses the same uniformly sampled set of 12 non-PSM knockouts for all four compounds; sampling is without replacement. The empirical lower-tail p-value is the fraction of null sets with an equal-or-better (lower) rank, with the +1 correction.",
        "",
        proteasome_table,
        "",
        "The observed best PSM* ranks are worse (higher) than the random-set means for all four compounds; their lower-tail p-values above 0.95 indicate random non-PSM sets commonly achieve an equal-or-better rank.",
        "![Proteasome random-set null](figures/proteasome_random_set_null.png)",
        "",
        "## 3. Signal-matched null and compound signal",
        "",
        "Target-signal bins use the same quartile cutpoints derived from compounds' best-target knockout signal; null permutations move gene labels only among knockout profiles in the same target-signal bin. This preserves each compound's target count and target-signal-bin composition. The 2D grid further divides compounds into tertiles of their own signal magnitude.",
        "",
        signal_table,
        "",
        f"- Observed median ranks strictly decrease across target-signal bins: **{trend['observed_medians_strictly_decrease']}**.",
        f"- Observed high-minus-low median-rank contrast: **{trend['observed_high_minus_low_median_rank']:.2f}**; signal-matched null mean **{trend['null_mean_high_minus_low_median_rank']:.2f}** (95% interval [{trend['null_high_minus_low_95ci_lower']:.2f}, {trend['null_high_minus_low_95ci_upper']:.2f}]).",
        f"- Improving trend beyond the signal-matched null under the pre-specified decision rule: **{trend_label}** (one-sided empirical p={trend['empirical_lower_tail_p_for_high_minus_low']:.4f}).",
        "",
        "Compound-signal tertile grid reports observed median rank / within-bin null mean rank:",
        "",
        grid_table,
        "",
        "![Signal-matched rank strata](figures/signal_matched_bins.png)",
        "",
        "Results are descriptive of this dataset and annotation set; the permutation nulls test label-assignment baselines, not causal mechanisms.",
    ]
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    ranks, gene_names, score_matrix, gene_signal = _load_scores()
    compounds = ranks["compound"].astype(str).tolist()
    gene_index = {name: index for index, name in enumerate(gene_names)}
    truth = pd.read_csv(ROOT / "data" / "raw" / "compound_gene_interactions.csv")
    active_targets = _active_targets(truth, compounds, gene_index)
    active_indices = [active_targets[name] for name in compounds]

    tail_runs = tail_metric_permutation_null(
        score_matrix,
        active_indices,
        n_permutations=N_PERMUTATIONS,
        random_seed=SEED,
    )
    tail_summary = summarize_tail_metrics(
        ranks["best_target_rank"],
        ranks["n_known_targets"],
        tail_runs,
    )
    tail_runs.to_csv(OUTPUT / "tail_permutation_runs.csv", index=False)
    tail_summary.to_csv(OUTPUT / "tail_metrics.csv", index=False)

    rank_matrix = np.vstack(
        [rankdata(-row, method="min") for row in score_matrix]
    ).astype(np.int32)
    proteasome_indices = [
        compounds.index(name) for name in PROTEASOME_COMPOUNDS
    ]
    proteasome_summary, proteasome_runs = proteasome_random_set_null(
        rank_matrix[proteasome_indices],
        gene_names,
        PROTEASOME_COMPOUNDS,
        n_permutations=N_PERMUTATIONS,
        random_seed=SEED,
    )
    proteasome_summary.to_csv(
        OUTPUT / "proteasome_random_set_summary.csv", index=False
    )
    proteasome_runs.to_csv(OUTPUT / "proteasome_random_set_runs.csv", index=False)

    signal_bins, signal_grid, signal_runs, trend = signal_matched_permutation_analysis(
        score_matrix,
        active_indices,
        gene_names,
        gene_signal,
        ranks,
        n_permutations=N_PERMUTATIONS,
        random_seed=SEED,
    )
    signal_bins.to_csv(OUTPUT / "signal_matched_target_bins.csv", index=False)
    signal_grid.to_csv(OUTPUT / "signal_matched_compound_signal_grid.csv", index=False)
    signal_runs.to_csv(OUTPUT / "signal_matched_permutation_runs.csv", index=False)
    (OUTPUT / "signal_matched_trend.json").write_text(
        json.dumps(trend, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (OUTPUT / "run_config.json").write_text(
        json.dumps(
            {
                "permutations": N_PERMUTATIONS,
                "seed": SEED,
                "tail_thresholds": [10, 37],
                "target_signal_bins": 4,
                "compound_signal_bins": 3,
                "proteasome_random_set_size": 12,
                "proteasome_compounds": list(PROTEASOME_COMPOUNDS),
                "rank_tie_method": "minimum/competition",
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    _plot_tail_metrics(tail_summary)
    _plot_proteasome_null(proteasome_summary)
    _plot_signal_matched(signal_bins, signal_grid)
    _write_summary(tail_summary, proteasome_summary, signal_bins, signal_grid, trend)
    print(f"Validation-v2 results written to {OUTPUT}")


if __name__ == "__main__":
    main()
