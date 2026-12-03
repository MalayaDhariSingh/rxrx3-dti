"""Generate result tables, compound summaries, and final research figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rxrx3dti.analysis import (
    compute_compound_retrieval_ranks,
    compute_signal_magnitudes,
    plot_baseline_vs_improved,
    plot_learned_cold_start,
    plot_signal_vs_success,
    plot_umap,
    spearman_summary,
    summarize_compound_performance,
    write_top_compounds,
)
from rxrx3dti.benchmark import bootstrap_compounds, bootstrap_paired_difference
from rxrx3dti.data import load_or_prepare_cached_map


def plot_concentration_performance(
    summary: pd.DataFrame,
    output_path: Path,
) -> None:
    values = summary["mean_average_precision"].to_numpy()
    lower = values - summary["ap_ci_lower"].to_numpy()
    upper = summary["ap_ci_upper"].to_numpy() - values
    x = np.arange(len(summary))
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.errorbar(x, values, yerr=np.vstack([lower, upper]), marker="o", capsize=4)
    axis.set_xticks(x, summary["concentration"], rotation=30)
    axis.set(
        title="Zero-shot DTI retrieval by compound concentration",
        xlabel="Compound concentration (µM)",
        ylabel="Macro mean AP (95% compound-bootstrap CI)",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    output_dir = Path("results")
    figure_dir = Path("figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    best = json.loads((output_dir / "best_pipeline.json").read_text(encoding="utf-8"))
    features, metadata = load_or_prepare_cached_map(
        alignment=str(best["mode"]),
        batch_col=str(best["batch_col"]),
    )
    baseline_features, baseline_metadata = load_or_prepare_cached_map()
    truth = pd.read_csv("data/raw/compound_gene_interactions.csv")
    signal_magnitudes = compute_signal_magnitudes(features, metadata)
    baseline_signal_magnitudes = compute_signal_magnitudes(
        baseline_features,
        baseline_metadata,
    )

    ablation_config = json.loads(
        (output_dir / "ablation_config.json").read_text(encoding="utf-8")
    )
    reference_seed = int(ablation_config["seed"])
    all_compound_results = pd.read_csv(output_dir / "baseline_dti_per_compound.csv")
    baseline_max = all_compound_results.loc[
        all_compound_results["scorer"].eq("OpenPhenom")
        & all_compound_results["concentration"].eq("max")
        & all_compound_results["seed"].eq(reference_seed)
    ]
    ablation_rows = pd.read_csv(output_dir / "ablation_per_compound.csv")
    best_per_compound = ablation_rows.loc[
        ablation_rows["alignment"].eq(best["alignment"])
        & ablation_rows["strategy"].eq(best["strategy"])
        & ablation_rows["concentration"].eq(best["concentration"])
        & ablation_rows["similarity"].eq(best["similarity"])
    ]
    if best_per_compound.empty:
        raise ValueError("Selected Phase 2 configuration has no per-compound rows")
    compound_summary = summarize_compound_performance(
        best_per_compound,
        truth,
        signal_magnitudes,
    )
    retrieval_ranks = compute_compound_retrieval_ranks(
        features,
        metadata,
        truth,
        best,
    )
    retrieval_ranks.to_csv(output_dir / "compound_retrieval_ranks.csv", index=False)
    median_rank = retrieval_ranks["best_target_rank"].median()
    print("\nTop 10 best-retrieved compounds (lowest active-target rank):")
    print(retrieval_ranks.head(10).to_string(index=False))
    print("\n10 highest-signal compounds among the worse-than-median rank half:")
    print(
        retrieval_ranks.loc[
            retrieval_ranks["best_target_rank"].ge(median_rank)
        ].sort_values(
            ["signal_magnitude", "best_target_rank", "compound"],
            ascending=[False, False, True],
        )
        .head(10)
        .to_string(index=False)
    )
    near_median = (
        retrieval_ranks.assign(
            _median_distance=(retrieval_ranks["best_target_rank"] - median_rank).abs()
        )
        .sort_values(["_median_distance", "compound"])
        .head(5)
        .drop(columns="_median_distance")
    )
    print(f"\n5 compounds nearest the median best-target rank ({median_rank:g}):")
    print(near_median.to_string(index=False))
    compound_summary.to_csv(output_dir / "compound_analysis.csv", index=False)
    write_top_compounds(compound_summary, output_dir)
    signal_relation = plot_signal_vs_success(
        compound_summary,
        figure_dir / "signal_magnitude_vs_success.png",
    )

    target_relation = spearman_summary(
        compound_summary,
        x_column="annotated_target_count",
    )
    concentration_rows = []
    for concentration, subset in all_compound_results.loc[
        all_compound_results["scorer"].eq("OpenPhenom")
        & ~all_compound_results["concentration"].eq("max")
        & all_compound_results["seed"].eq(reference_seed)
    ].groupby("concentration", sort=False):
        by_compound = subset.groupby("compound", as_index=False)["average_precision"].mean()
        evaluated_compounds = set(by_compound["compound"].astype(str))
        mean, lower, upper = bootstrap_compounds(
            by_compound,
            metric="average_precision",
            n_bootstrap=2000,
            random_seed=42,
        )
        signal_values = [
            value
            for (compound, dose), value in baseline_signal_magnitudes.items()
            if compound in evaluated_compounds
            and np.isclose(dose, float(concentration), rtol=0.0, atol=1e-12)
        ]
        concentration_rows.append(
            {
                "concentration": concentration,
                "n_compounds": int(len(by_compound)),
                "mean_average_precision": mean,
                "ap_ci_lower": lower,
                "ap_ci_upper": upper,
                "mean_signal_magnitude": float(np.mean(signal_values))
                if signal_values
                else float("nan"),
            }
        )
    concentration_summary = pd.DataFrame(concentration_rows)
    concentration_summary.to_csv(output_dir / "concentration_analysis.csv", index=False)
    plot_concentration_performance(
        concentration_summary,
        figure_dir / "concentration_vs_retrieval.png",
    )

    baseline_compounds = baseline_max.groupby("compound", as_index=False)[
        "average_precision"
    ].mean()
    paired = baseline_compounds.merge(
        best_per_compound[["compound", "average_precision"]],
        on="compound",
        how="inner",
        suffixes=("_baseline", "_best"),
        validate="one_to_one",
    )
    if paired.empty:
        raise ValueError("Baseline and selected pipeline have no shared compounds")
    baseline_mean, baseline_lower, baseline_upper = bootstrap_compounds(
        paired[["compound", "average_precision_baseline"]].rename(
            columns={"average_precision_baseline": "average_precision"}
        ),
        n_bootstrap=4000,
        random_seed=42,
    )
    best_mean, best_lower, best_upper = bootstrap_compounds(
        paired[["compound", "average_precision_best"]].rename(
            columns={"average_precision_best": "average_precision"}
        ),
        n_bootstrap=4000,
        random_seed=42,
    )
    delta_mean, delta_lower, delta_upper = bootstrap_paired_difference(
        paired[["compound", "average_precision_baseline"]].rename(
            columns={"average_precision_baseline": "average_precision"}
        ),
        paired[["compound", "average_precision_best"]].rename(
            columns={"average_precision_best": "average_precision"}
        ),
        random_seed=42,
    )
    plot_baseline_vs_improved(
        baseline_mean,
        baseline_lower,
        baseline_upper,
        best_mean,
        best_lower,
        best_upper,
        figure_dir / "baseline_vs_best.png",
        seed=reference_seed,
    )

    coordinates = plot_umap(
        features,
        metadata,
        signal_magnitudes,
        figure_dir / "umap_profiles.png",
        seed=42,
    )
    coordinates.to_csv(output_dir / "umap_coordinates.csv", index=False)
    learned_path = output_dir / "learned_metric_runs.csv"
    if learned_path.exists():
        learned_runs = pd.read_csv(learned_path)
        plot_learned_cold_start(
            learned_runs,
            figure_dir / "learned_metric_cold_start.png",
        )

    summary = {
        "best_phase2_pipeline": best,
        "matched_negative_sampling_seed": reference_seed,
        "baseline_macro_ap_mean": baseline_mean,
        "baseline_macro_ap_95ci": [baseline_lower, baseline_upper],
        "best_phase2_macro_ap_mean": best_mean,
        "best_phase2_macro_ap_95ci": [best_lower, best_upper],
        "best_minus_baseline_paired_ap_difference": delta_mean,
        "paired_ap_difference_95ci": [delta_lower, delta_upper],
        "paired_compound_count": int(len(paired)),
        "phase2_selection_note": "The selected configuration is the maximum among 120 settings; compound-bootstrap intervals do not adjust for this selection.",
        "signal_magnitude_spearman": signal_relation,
        "annotated_target_count_spearman": target_relation,
        "target_class_breakdown": "Skipped: the official compound-target annotation has no target-class field.",
        "top_successes": compound_summary.head(20).to_dict(orient="records"),
        "top_failures": compound_summary.tail(20)
        .sort_values("average_precision")
        .to_dict(orient="records"),
        "umap_entities": int(len(coordinates)),
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
