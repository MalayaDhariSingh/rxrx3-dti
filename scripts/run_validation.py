"""Create tie, permutation-null, proteasome, and knockout-signal validations."""

from __future__ import annotations

import json
import re
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from rxrx3dti.align import cosine_scores
from rxrx3dti.analysis import compute_signal_magnitudes
from rxrx3dti.benchmark import load_relationships, precompute_dti_scores
from rxrx3dti.data import load_or_prepare_cached_map
from rxrx3dti.validation import gene_label_permutation_null, summarize_permutation_null


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "validation"
FIGURES = OUTPUT / "figures"
PERMUTATIONS = 1000
PERMUTATION_SEED = 42
PROTEASOME_COMPOUNDS = ("MLN2238", "MLN9708", "Carfilzomib", "Bortezomib")


def _active_targets(
    truth: pd.DataFrame,
    compounds: list[str],
    gene_index: dict[str, int],
) -> dict[str, list[int]]:
    active = truth.loc[truth["nM_value"].le(1000)]
    targets = {}
    for compound in compounds:
        names = set(
            active.loc[active["treatment"].astype(str).eq(compound), "gene_symbol"]
            .dropna()
            .astype(str)
        )
        indices = sorted(gene_index[name] for name in names if name in gene_index)
        if indices:
            targets[compound] = indices
    return targets


def _score_matrix(
    features: np.ndarray,
    metadata: pd.DataFrame,
    truth: pd.DataFrame,
    best: dict,
    gene_names: list[str],
    compounds: list[str],
) -> np.ndarray:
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
    missing = set(compounds) - set(score_map)
    if missing:
        raise ValueError(f"Missing compound scores for {sorted(missing)}")
    return np.vstack([score_map[compound] for compound in compounds])


def _tie_analysis(
    ranks: pd.DataFrame,
    score_matrix: np.ndarray,
    compounds: list[str],
    gene_names: list[str],
    gene_features: np.ndarray,
    active_target_indices: dict[str, list[int]],
) -> tuple[dict, pd.DataFrame]:
    details = []
    rank_one = set(
        ranks.loc[ranks["best_target_rank"].eq(1), "compound"].astype(str)
    )
    rank_one_tied_compounds = set()
    tied_active_compounds = set()
    for row_index, compound in enumerate(compounds):
        scores = score_matrix[row_index]
        active_indices = active_target_indices[compound]
        active_scores = scores[active_indices]
        best_active_score = float(active_scores.max())
        tied_active = [
            index
            for index in active_indices
            if scores[index] == best_active_score
        ]
        if len(tied_active) > 1:
            tied_active_compounds.add(compound)
            for left, right in combinations(tied_active, 2):
                left_profile = gene_features[left]
                right_profile = gene_features[right]
                details.append(
                    {
                        "tie_type": "best_active_target",
                        "compound": compound,
                        "similarity_score": best_active_score,
                        "gene_a": gene_names[left],
                        "gene_b": gene_names[right],
                        "exact_score_equality": bool(scores[left] == scores[right]),
                        "identical_knockout_profiles": bool(
                            np.array_equal(left_profile, right_profile)
                        ),
                        "profile_l2_difference": float(
                            np.linalg.norm(left_profile - right_profile)
                        ),
                        "knockout_profile_cosine": float(
                            cosine_scores(
                                left_profile[None, :],
                                right_profile[None, :],
                                "cosine",
                            )[0, 0]
                        ),
                    }
                )

        if compound not in rank_one:
            continue
        top_score = float(scores.max())
        tied_indices = np.flatnonzero(scores == top_score)
        if len(tied_indices) > 1:
            rank_one_tied_compounds.add(compound)
        for left, right in combinations(tied_indices, 2):
            left_profile = gene_features[left]
            right_profile = gene_features[right]
            details.append(
                {
                    "tie_type": "rank_one_all_knockouts",
                    "compound": compound,
                    "similarity_score": top_score,
                    "gene_a": gene_names[left],
                    "gene_b": gene_names[right],
                    "exact_score_equality": bool(scores[left] == scores[right]),
                    "identical_knockout_profiles": bool(
                        np.array_equal(left_profile, right_profile)
                    ),
                    "profile_l2_difference": float(
                        np.linalg.norm(left_profile - right_profile)
                    ),
                    "knockout_profile_cosine": float(
                        cosine_scores(
                            left_profile[None, :], right_profile[None, :], "cosine"
                        )[0, 0]
                    ),
                }
            )
        if best_active_score != top_score:
            raise ValueError(
                f"Rank-one compound {compound!r} has a known target below the top score"
            )

    detail_columns = [
        "tie_type",
        "compound",
        "similarity_score",
        "gene_a",
        "gene_b",
        "exact_score_equality",
        "identical_knockout_profiles",
        "profile_l2_difference",
        "knockout_profile_cosine",
    ]
    summary = {
        "n_compounds": int(len(ranks)),
        "n_rank_one_compounds": int(len(rank_one)),
        "n_rank_one_with_exact_top_score_ties": int(len(rank_one_tied_compounds)),
        "n_rank_one_with_unique_top_score": int(
            len(rank_one) - len(rank_one_tied_compounds)
        ),
        "n_compounds_with_tied_best_active_target_scores": int(
            len(tied_active_compounds)
        ),
        "n_tied_best_active_target_gene_pairs": int(
            sum(row["tie_type"] == "best_active_target" for row in details)
        ),
        "n_tied_active_pairs_with_identical_knockout_profiles": int(
            sum(
                row["tie_type"] == "best_active_target"
                and row["identical_knockout_profiles"]
                for row in details
            )
        ),
        "n_rank_one_tied_all_knockout_gene_pairs": int(
            sum(row["tie_type"] == "rank_one_all_knockouts" for row in details)
        ),
        "rank_tie_policy": (
            "Competition/min rank: 1 + the number of knockout scores strictly "
            "greater than the best active-target score; exact ties share rank. "
            "If multiple active targets tie for best score, best_target is the "
            "alphabetically first label."
        ),
        "score_equality_policy": "Exact equality of the computed float64 cosine scores.",
    }
    return summary, pd.DataFrame(details, columns=detail_columns)


def _gene_signal_bins(
    ranks: pd.DataFrame,
    gene_signal: dict[str, float],
    *,
    n_bins: int = 4,
) -> pd.DataFrame:
    frame = ranks.copy()
    frame["target_knockout_signal"] = frame["best_target"].map(gene_signal)
    if frame["target_knockout_signal"].isna().any():
        missing = frame.loc[
            frame["target_knockout_signal"].isna(), "best_target"
        ].unique()
        raise ValueError(f"Missing target knockout signal values for {missing.tolist()}")
    frame["signal_bin"] = pd.qcut(
        frame["target_knockout_signal"],
        q=n_bins,
        duplicates="drop",
    )
    return (
        frame.groupby("signal_bin", observed=True)
        .agg(
            n_compounds=("compound", "size"),
            signal_min=("target_knockout_signal", "min"),
            signal_max=("target_knockout_signal", "max"),
            median_target_signal=("target_knockout_signal", "median"),
            median_best_target_rank=("best_target_rank", "median"),
        )
        .reset_index()
        .assign(signal_bin=lambda data: data["signal_bin"].astype(str))
    )


def _proteasome_tables(
    score_matrix: np.ndarray,
    compounds: list[str],
    gene_names: list[str],
    truth: pd.DataFrame,
    gene_gene_names: list[str],
    gene_gene_features: np.ndarray,
    annotation_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    psm_genes = [name for name in gene_names if re.match(r"^PSM[A-Z]", name)]
    if not psm_genes:
        raise ValueError("No PSM* knockout profiles are available")
    gene_index = {name: index for index, name in enumerate(gene_names)}
    compound_index = {name: index for index, name in enumerate(compounds)}
    active_truth = truth.loc[truth["nM_value"].le(1000)]
    compound_rows = []
    for compound in PROTEASOME_COMPOUNDS:
        if compound not in compound_index:
            raise ValueError(f"Proteasome compound {compound!r} is missing from scores")
        scores = score_matrix[compound_index[compound]]
        ranks_for_genes = rankdata(-scores, method="min")
        known_active = set(
            active_truth.loc[
                active_truth["treatment"].astype(str).eq(compound), "gene_symbol"
            ]
            .dropna()
            .astype(str)
        )
        active_affinities = (
            active_truth.loc[
                active_truth["treatment"].astype(str).eq(compound),
                ["gene_symbol", "nM_value"],
            ]
            .groupby("gene_symbol")["nM_value"]
            .min()
            .to_dict()
        )
        for gene in psm_genes:
            compound_rows.append(
                {
                    "compound": compound,
                    "gene": gene,
                    "similarity": float(scores[gene_index[gene]]),
                    "rank_among_all_knockouts": int(ranks_for_genes[gene_index[gene]]),
                    "known_active_target": gene in known_active,
                    "active_nM_value": active_affinities.get(gene, np.nan),
                }
            )
    compound_table = pd.DataFrame(compound_rows)

    gg_names = list(gene_gene_names)
    gg_features = np.asarray(gene_gene_features, dtype=float)
    gg_similarities = cosine_scores(gg_features, gg_features, "cosine")
    upper = np.triu_indices(len(gg_names), k=1)
    all_pair_scores = np.sort(gg_similarities[upper])
    gg_index = {name: index for index, name in enumerate(gg_names)}
    psm_gg_genes = [name for name in gg_names if re.match(r"^PSM[A-Z]", name)]
    pair_rows = []
    for gene_a, gene_b in combinations(sorted(psm_gg_genes), 2):
        similarity = float(gg_similarities[gg_index[gene_a], gg_index[gene_b]])
        percentile_lower = float(
            np.searchsorted(all_pair_scores, similarity, side="left")
            / len(all_pair_scores)
        )
        percentile_upper = float(
            np.searchsorted(all_pair_scores, similarity, side="right")
            / len(all_pair_scores)
        )
        pair_rows.append(
            {
                "gene_a": gene_a,
                "gene_b": gene_b,
                "cosine_similarity": similarity,
                "pair_percentile_lower": percentile_lower,
                "pair_percentile_upper": percentile_upper,
                "upper_5_percent_tail": percentile_lower >= 0.95,
            }
        )
    pair_table = pd.DataFrame(pair_rows)

    source_rows = []
    for source in ("CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB"):
        relationships = load_relationships(annotation_dir / f"{source}.txt")
        relation_set = set(
            relationships[["entity1", "entity2"]].itertuples(index=False, name=None)
        )
        source_pairs = pair_table.copy()
        source_pairs["in_" + source] = [
            (row.gene_a, row.gene_b) in relation_set
            for row in source_pairs.itertuples(index=False)
        ]
        annotated = source_pairs.loc[source_pairs["in_" + source]]
        source_rows.append(
            {
                "source": source,
                "n_psm_pairs": int(len(source_pairs)),
                "n_annotated_psm_pairs": int(len(annotated)),
                "n_annotated_pairs_in_upper_5_percent": int(
                    annotated["upper_5_percent_tail"].sum()
                ),
                "fraction_annotated_pairs_in_upper_5_percent": float(
                    annotated["upper_5_percent_tail"].mean()
                )
                if len(annotated)
                else None,
                "n_all_psm_pairs_in_upper_5_percent": int(
                    source_pairs["upper_5_percent_tail"].sum()
                ),
            }
        )
    return compound_table, pair_table, pd.DataFrame(source_rows)


def _save_figures(
    tie_summary: dict,
    permutation_null: pd.DataFrame,
    permutation_summary: pd.DataFrame,
    proteasome_ranks: pd.DataFrame,
    target_signal_bins: pd.DataFrame,
    n_knockouts: int,
) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7, 4.5))
    labels = ["Unique top score", "Tied top score"]
    counts = [
        tie_summary["n_rank_one_with_unique_top_score"],
        tie_summary["n_rank_one_with_exact_top_score_ties"],
    ]
    bars = axis.bar(labels, counts, color=["#4778a8", "#d88450"])
    axis.bar_label(bars)
    axis.set(
        title=(
            f"Best-target rank 1: {tie_summary['n_rank_one_compounds']} of "
            f"{tie_summary['n_compounds']} compounds"
        ),
        ylabel="Number of compounds",
    )
    figure.tight_layout()
    figure.savefig(FIGURES / "rank_tie_validation.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=False)
    for axis, group, column, title in (
        (axes[0], "all_compounds", "median_rank_all", "All compounds"),
        (
            axes[1],
            "single_target",
            "median_rank_single_target",
            "Single-target compounds",
        ),
    ):
        observed_row = permutation_summary.loc[
            permutation_summary["group"].eq(group)
        ].iloc[0]
        values = permutation_null[column]
        axis.hist(values, bins=30, color="#91a9bd", edgecolor="white")
        axis.axvline(
            observed_row["observed_median_rank"],
            color="#b33f62",
            linestyle="--",
            linewidth=2,
            label=f"Observed {observed_row['observed_median_rank']:g}",
        )
        axis.axvline(
            observed_row["null_median_rank"],
            color="#333333",
            linewidth=1.5,
            label=f"Null median {observed_row['null_median_rank']:.1f}",
        )
        axis.set(title=title, xlabel="Median best-target rank", ylabel="Permutations")
        axis.legend()
    figure.suptitle("Global gene-label permutation null (1,000 shuffles)")
    figure.tight_layout()
    figure.savefig(FIGURES / "permutation_null.png", dpi=180)
    plt.close(figure)

    matrix = proteasome_ranks.pivot(
        index="compound",
        columns="gene",
        values="rank_among_all_knockouts",
    )
    matrix = matrix.reindex(index=PROTEASOME_COMPOUNDS)
    figure_width = max(11, min(22, matrix.shape[1] * 0.42))
    figure, axis = plt.subplots(figsize=(figure_width, 4.6))
    image = axis.imshow(
        matrix.to_numpy(dtype=float),
        aspect="auto",
        cmap="viridis_r",
        vmin=1,
        vmax=n_knockouts,
    )
    axis.set_xticks(np.arange(len(matrix.columns)), matrix.columns, rotation=75, ha="right")
    axis.set_yticks(np.arange(len(matrix.index)), matrix.index)
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            axis.text(
                col_index,
                row_index,
                str(int(matrix.iat[row_index, col_index])),
                ha="center",
                va="center",
                fontsize=6,
                color="white" if matrix.iat[row_index, col_index] > n_knockouts * 0.55 else "black",
            )
    figure.colorbar(image, ax=axis, label=f"Rank among {n_knockouts} knockouts (lower is better)")
    axis.set_title("Proteasome inhibitor similarity ranks for PSM* knockouts")
    figure.tight_layout()
    figure.savefig(FIGURES / "proteasome_knockout_ranks.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.8))
    positions = np.arange(len(target_signal_bins))
    bars = axis.bar(
        positions,
        target_signal_bins["median_best_target_rank"],
        color=["#526b8e", "#6f8d9f", "#9aa879", "#d88450"][: len(positions)],
    )
    axis.bar_label(bars, fmt="%.0f")
    axis.set_xticks(
        positions,
        [
            f"{row.signal_bin}\nn={row.n_compounds}"
            for row in target_signal_bins.itertuples(index=False)
        ],
        rotation=15,
        ha="right",
    )
    axis.set(
        title="Retrieval rank by target-knockout phenotype signal",
        xlabel="Best active target's distance from control centroid (quartile bins)",
        ylabel="Median best-target rank (lower is better)",
    )
    figure.tight_layout()
    figure.savefig(FIGURES / "target_signal_rank_bins.png", dpi=180)
    plt.close(figure)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    best = json.loads((ROOT / "results" / "best_pipeline.json").read_text(encoding="utf-8"))
    features, metadata = load_or_prepare_cached_map(
        alignment=str(best["mode"]),
        batch_col=str(best["batch_col"]),
    )
    truth = pd.read_csv(ROOT / "data" / "raw" / "compound_gene_interactions.csv")
    ranks = pd.read_csv(ROOT / "results" / "compound_retrieval_ranks.csv")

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
    gene_features = np.stack(
        [np.asarray(features[gene_positions[name]], dtype=float) for name in gene_names]
    )
    compounds = ranks["compound"].astype(str).tolist()
    score_matrix = _score_matrix(
        features,
        metadata,
        truth,
        best,
        gene_names,
        compounds,
    )
    gene_index = {name: index for index, name in enumerate(gene_names)}
    active_target_indices = _active_targets(truth, compounds, gene_index)
    if set(active_target_indices) != set(compounds):
        raise ValueError("Rank table compounds do not match compounds with active knockout targets")
    for row_index, compound in enumerate(compounds):
        best_known_score = max(
            score_matrix[row_index, active_target_indices[compound]]
        )
        computed_rank = 1 + int(np.count_nonzero(score_matrix[row_index] > best_known_score))
        saved_rank = int(ranks.loc[ranks["compound"].eq(compound), "best_target_rank"].iloc[0])
        if computed_rank != saved_rank:
            raise ValueError(
                f"Saved rank for {compound!r} ({saved_rank}) differs from recomputed rank ({computed_rank})"
            )

    tie_summary, tie_details = _tie_analysis(
        ranks,
        score_matrix,
        compounds,
        gene_names,
        gene_features,
        active_target_indices,
    )
    tie_details.to_csv(OUTPUT / "rank_one_tie_details.csv", index=False)
    (OUTPUT / "rank_tie_summary.json").write_text(
        json.dumps(tie_summary, indent=2) + "\n",
        encoding="utf-8",
    )

    active_indices_in_order = [active_target_indices[name] for name in compounds]
    permutation_null = gene_label_permutation_null(
        score_matrix,
        active_indices_in_order,
        n_permutations=PERMUTATIONS,
        random_seed=PERMUTATION_SEED,
    )
    permutation_null.to_csv(OUTPUT / "permutation_null_runs.csv", index=False)
    single_target_mask = ranks["n_known_targets"].eq(1)
    permutation_summary = summarize_permutation_null(
        ranks["best_target_rank"],
        ranks.loc[single_target_mask, "best_target_rank"],
        permutation_null,
    )
    permutation_summary.to_csv(OUTPUT / "permutation_null_summary.csv", index=False)

    control_mask = metadata["perturbation"].astype(str).eq("EMPTY_control").to_numpy()
    control_centroid = np.asarray(features[control_mask], dtype=float).mean(axis=0)
    gene_signal = {
        name: float(np.linalg.norm(gene_features[index] - control_centroid))
        for index, name in enumerate(gene_names)
    }
    signal_bins = _gene_signal_bins(ranks, gene_signal)
    signal_bins.to_csv(OUTPUT / "target_signal_rank_bins.csv", index=False)

    gg_mask = metadata["perturbation_type"].eq("CRISPR").to_numpy()
    gg_names = metadata.loc[gg_mask, "perturbation"].astype(str).tolist()
    if len(set(gg_names)) != len(gg_names):
        raise ValueError("Gene-gene benchmark requires one aggregated profile per CRISPR label")
    gg_features = np.asarray(features[gg_mask], dtype=float)
    proteasome_ranks, psm_pairs, psm_summary = _proteasome_tables(
        score_matrix,
        compounds,
        gene_names,
        truth,
        gg_names,
        gg_features,
        ROOT / "data" / "raw" / "benchmark_annotations",
    )
    proteasome_ranks.to_csv(OUTPUT / "proteasome_compound_psm_ranks.csv", index=False)
    psm_pairs.to_csv(OUTPUT / "proteasome_gene_gene_pairs.csv", index=False)
    psm_summary.to_csv(OUTPUT / "proteasome_gene_gene_summary.csv", index=False)

    _save_figures(
        tie_summary,
        permutation_null,
        permutation_summary,
        proteasome_ranks,
        signal_bins,
        len(gene_names),
    )

    ixazomib_profiles = [
        name
        for name in compounds
        if "ixazomib" in name.casefold()
    ]
    psm_rank_strings = (
        proteasome_ranks.assign(
            gene_rank=lambda frame: frame["gene"]
            + ":"
            + frame["rank_among_all_knockouts"].astype(str)
        )
        .groupby("compound")["gene_rank"]
        .apply(lambda values: ", ".join(values))
    )
    gene_gene_percentile_median = float(psm_pairs["pair_percentile_lower"].median())
    psm_upper_tail_fraction = float(psm_pairs["upper_5_percent_tail"].mean())
    summary = {
        "tie_summary": tie_summary,
        "permutation_summary": permutation_summary.to_dict(orient="records"),
        "signal_bins": signal_bins.to_dict(orient="records"),
        "proteasome_gene_gene": {
            "psm_gene_count": int(proteasome_ranks["gene"].nunique()),
            "psm_pair_count": int(len(psm_pairs)),
            "median_pair_percentile": gene_gene_percentile_median,
            "fraction_of_pairs_in_upper_5_percent": psm_upper_tail_fraction,
            "annotated_pair_summary": psm_summary.drop(
                columns="fraction_annotated_pairs_in_upper_5_percent"
            ).to_dict(orient="records"),
            "separate_ixazomib_profile_names": ixazomib_profiles,
        },
        "proteasome_compounds": {
            compound: psm_rank_strings.loc[compound]
            for compound in PROTEASOME_COMPOUNDS
        },
    }
    (OUTPUT / "validation_summary.json").write_text(
        json.dumps(summary, indent=2, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    rank_one_pct = 100 * tie_summary["n_rank_one_compounds"] / len(ranks)
    tied_pct = (
        100
        * tie_summary["n_rank_one_with_exact_top_score_ties"]
        / max(1, tie_summary["n_rank_one_compounds"])
    )
    lines = [
        "# Retrieval-rank validation",
        "",
        "All retrieval scores use the selected Phase 2 pipeline (PCA-CS, 1.0 uM, cosine) and rank against the complete non-control CRISPR knockout set.",
        "",
        "## 1. Rank-one results and ties",
        "",
        f"- **{tie_summary['n_rank_one_compounds']} / {tie_summary['n_compounds']} compounds ({rank_one_pct:.1f}%)** have best-target rank 1.",
        f"- Of rank-one compounds, **{tie_summary['n_rank_one_with_exact_top_score_ties']} ({tied_pct:.1f}%)** have exact top-score ties across multiple knockout labels.",
        f"- Across all compounds, **{tie_summary['n_compounds_with_tied_best_active_target_scores']}** have multiple known active targets with exactly equal best similarity ({tie_summary['n_tied_best_active_target_gene_pairs']} tied target pairs); {tie_summary['n_tied_active_pairs_with_identical_knockout_profiles']} of those pairs have elementwise identical aligned knockout profiles.",
        f"- There are {tie_summary['n_rank_one_tied_all_knockout_gene_pairs']} exact tied knockout pairs at rank one. Tied scores are checked at full float64 precision; feature-vector identity is checked separately, so a score tie is not assumed to mean duplicate knockout profiles.",
        f"- Tie policy: {tie_summary['rank_tie_policy']}",
        f"- {tie_summary['score_equality_policy']} Pair-level details are in `rank_one_tie_details.csv`.",
        "",
        "## 2. Global gene-label permutation null",
        "",
        f"Used {PERMUTATIONS:,} permutations (seed {PERMUTATION_SEED}). Each replicate applies one shared random permutation of gene labels to the knockout set, preserving each compound's active-target count and overlap pattern with other compounds. Ranks use the same competition rule as observed data.",
        "",
        "| Group | n | Observed median rank | Null median rank | Null 95% interval | Observed in interval? |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for row in permutation_summary.itertuples(index=False):
        lines.append(
            f"| {row.group} | {row.n_compounds} | {row.observed_median_rank:.1f} | {row.null_median_rank:.1f} | [{row.null_95ci_lower:.1f}, {row.null_95ci_upper:.1f}] | {'yes' if row.observed_within_null_95ci else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## 3. Proteasome inhibitors and PSM* knockouts",
            "",
            f"The knockout set contains {proteasome_ranks['gene'].nunique()} PSM* profiles. The table lists every PSM* profile's rank among all {len(gene_names)} non-control knockouts for each requested compound; `proteasome_compound_psm_ranks.csv` contains the numeric scores and active-target annotations.",
            "",
            "| Compound | PSM* knockout ranks |",
            "|---|---|",
        ]
    )
    for compound in PROTEASOME_COMPOUNDS:
        lines.append(f"| {compound} | {psm_rank_strings.loc[compound]} |")
    lines.extend(
        [
            "",
            f"Among the {len(psm_pairs)} unique PSM*-PSM* knockout pairs, the median percentile in the official signed-cosine gene-gene distribution is {gene_gene_percentile_median:.3f}; {psm_pairs['upper_5_percent_tail'].sum()} ({100 * psm_upper_tail_fraction:.1f}%) lie in its upper 5% tail. This percentile distribution uses all {len(gg_names) * (len(gg_names) - 1) // 2:,} unique CRISPR-profile pairs, including the official EMPTY_control profile. `proteasome_gene_gene_summary.csv` reports PSM* pair annotation counts and upper-tail membership for all five official sources.",
            "",
            "| EFAAR source | Annotated PSM*-PSM* pairs | Annotated pairs in upper 5% | All PSM*-PSM* pairs in upper 5% |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in psm_summary.itertuples(index=False):
        lines.append(
            f"| {row.source} | {row.n_annotated_psm_pairs} | {row.n_annotated_pairs_in_upper_5_percent} | {row.n_all_psm_pairs_in_upper_5_percent} / {row.n_psm_pairs} |"
        )
    lines.extend(
        [
            "",
            f'- Separate profile name containing "ixazomib": {", ".join(ixazomib_profiles) if ixazomib_profiles else "none; the released metadata uses MLN2238 and MLN9708 labels."}',
            "",
            "## 4. Retrieval by target-knockout signal",
            "",
            "Each compound is assigned the signal magnitude of its best-ranked active target knockout, measured as Euclidean distance from the aligned EMPTY_control centroid. Compounds are grouped into quartile bins by this target signal.",
            "",
            "| Target-signal bin | n compounds | Signal range | Median best-target rank |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in signal_bins.itertuples(index=False):
        lines.append(
            f"| {row.signal_bin} | {row.n_compounds} | {row.signal_min:.3f}-{row.signal_max:.3f} | {row.median_best_target_rank:.1f} |"
        )
    lines.extend(
        [
            "",
            "The signal-stratified ranks distinguish weak observed knockout phenotypes from high-signal cases where this embedding-based retrieval still ranks the known target poorly; this is descriptive, not causal.",
            "",
            "## Figures",
            "",
            "1. [Rank-one and exact-tie counts](figures/rank_tie_validation.png)",
            "2. [Observed versus permutation-null median ranks](figures/permutation_null.png)",
            "3. [Proteasome inhibitor ranks for every PSM* knockout](figures/proteasome_knockout_ranks.png)",
            "4. [Median rank by target-knockout signal quartile](figures/target_signal_rank_bins.png)",
            "",
        ]
    )
    (OUTPUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
