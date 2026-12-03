"""Evaluate the complete config-driven, no-learning pipeline ablation grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from rxrx3dti.aggregate import aggregate_perturbations
from rxrx3dti.align import align_embeddings
from rxrx3dti.analysis import compute_signal_magnitudes
from rxrx3dti.benchmark import (
    COMPOUND_CONCENTRATIONS,
    bootstrap_compounds,
    evaluate_dti,
    gene_gene_recall,
    load_relationships,
    precompute_dti_scores,
)
from rxrx3dti.data import QUERY_CONCENTRATIONS, load_well_data, save_cached_map

ANNOTATION_DIR = Path("data/raw/benchmark_annotations")
RELATIONSHIP_SOURCES = ("CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB")
FEATURE_PREFIX = "feature_"


def prepare_alignment_map(
    well_features: np.ndarray,
    metadata: pd.DataFrame,
    alignment: dict[str, str],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Apply one alignment and the official perturbation/concentration grouping."""
    meta = metadata.copy()
    batch_col = alignment["batch_col"]
    if batch_col == "experiment_plate":
        meta[batch_col] = (
            meta["experiment_name"].astype(str) + "_" + meta["plate"].astype(str)
        )
    transformed = align_embeddings(
        well_features,
        meta,
        mode=alignment["mode"],
        batch_col=batch_col,
    )
    profiles, profile_metadata = aggregate_perturbations(
        transformed,
        meta,
        feature_columns=[f"{FEATURE_PREFIX}{i}" for i in range(well_features.shape[1])],
    )
    keep = profile_metadata["concentration"].isin(QUERY_CONCENTRATIONS) | profile_metadata[
        "concentration"
    ].isna()
    return profiles[keep.to_numpy()], profile_metadata.loc[keep].reset_index(drop=True)


def make_configurations(config: dict) -> list[dict[str, object]]:
    configurations = []
    strategies = config["concentration_strategies"]
    for alignment in config["alignments"]:
        for strategy in strategies:
            concentrations = (
                COMPOUND_CONCENTRATIONS if strategy == "single" else (None,)
            )
            for concentration in concentrations:
                for similarity in config["similarities"]:
                    configurations.append(
                        {
                            "alignment": alignment["name"],
                            "mode": alignment["mode"],
                            "batch_col": alignment["batch_col"],
                            "strategy": strategy,
                            "concentration": concentration,
                            "similarity": similarity,
                        }
                    )
    return configurations


def run(config_path: str | Path = "configs/ablation.json") -> None:
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    np.random.seed(config["seed"])
    output_dir = Path("results")
    figure_dir = Path("figures")
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    well_features, raw_metadata, _ = load_well_data()
    truth = pd.read_csv("data/raw/compound_gene_interactions.csv")
    rows = []
    compound_results = []
    gene_results = []
    alignments = {item["name"]: item for item in config["alignments"]}

    for alignment_name, alignment in alignments.items():
        print(f"Preparing alignment: {alignment_name}", flush=True)
        features, metadata = prepare_alignment_map(
            well_features, raw_metadata, alignment
        )
        save_cached_map(
            features,
            metadata,
            alignment=alignment["mode"],
            batch_col=alignment["batch_col"],
        )
        signal_magnitudes = compute_signal_magnitudes(features, metadata)
        gene_mask = metadata["perturbation_type"].eq("CRISPR").to_numpy()
        gene_names = metadata.loc[gene_mask, "perturbation"].astype(str).tolist()
        for source in RELATIONSHIP_SOURCES:
            relations = load_relationships(ANNOTATION_DIR / f"{source}.txt")
            gene_results.append(
                {
                    "alignment": alignment_name,
                    "source": source,
                    **gene_gene_recall(
                        features[gene_mask],
                        gene_names,
                        relations,
                    ),
                }
            )

        for item in make_configurations(config):
            if item["alignment"] != alignment_name:
                continue
            strategy = str(item["strategy"])
            concentration = item["concentration"]
            similarity = str(item["similarity"])
            scores, gene_order = precompute_dti_scores(
                features,
                metadata,
                truth,
                strategy=strategy,
                similarity=similarity,
                selected_concentration=concentration,
                signal_magnitudes=signal_magnitudes,
            )
            per_compound, summary = evaluate_dti(
                features,
                metadata,
                truth,
                strategy=strategy,
                similarity=similarity,
                selected_concentration=concentration,
                signal_magnitudes=signal_magnitudes,
                random_seed=config["seed"],
                precomputed_scores=scores,
                precomputed_gene_names=gene_order,
            )
            ap_mean, ap_lower, ap_upper = bootstrap_compounds(
                per_compound,
                metric="average_precision",
                n_bootstrap=config["bootstrap_samples"],
                confidence=config["confidence"],
                random_seed=config["seed"],
            )
            auc_mean, auc_lower, auc_upper = bootstrap_compounds(
                per_compound,
                metric="auc_roc",
                n_bootstrap=config["bootstrap_samples"],
                confidence=config["confidence"],
                random_seed=config["seed"],
            )
            concentration_label = (
                "all_max" if strategy == "max" else
                "all_mean" if strategy == "mean" else
                "largest_signal" if strategy == "max_signal" else
                "signal_weighted" if strategy == "signal_weighted" else
                f"single_{concentration:g}"
            )
            result = {
                **item,
                "selected_concentration": concentration,
                "concentration": concentration_label,
                "n_compounds": summary["n_compounds"],
                "mean_average_precision": ap_mean,
                "ap_ci_lower": ap_lower,
                "ap_ci_upper": ap_upper,
                "median_average_precision": summary["median_average_precision"],
                "mean_auc_roc": auc_mean,
                "auc_ci_lower": auc_lower,
                "auc_ci_upper": auc_upper,
                "median_auc_roc": summary["median_auc_roc"],
            }
            rows.append(result)
            per_compound["alignment"] = alignment_name
            per_compound["strategy"] = strategy
            per_compound["concentration"] = concentration_label
            per_compound["similarity"] = similarity
            compound_results.append(per_compound)
            print(
                f"  {strategy}/{concentration_label}/{similarity}: "
                f"AP={ap_mean:.4f} [{ap_lower:.4f}, {ap_upper:.4f}]",
                flush=True,
            )

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "ablation_table.csv", index=False)
    pd.concat(compound_results, ignore_index=True).to_csv(
        output_dir / "ablation_per_compound.csv", index=False
    )
    pd.DataFrame(gene_results).to_csv(
        output_dir / "ablation_gene_gene.csv", index=False
    )
    Path(output_dir / "ablation_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    best = table.loc[table["mean_average_precision"].idxmax()].to_dict()
    Path(output_dir / "best_pipeline.json").write_text(
        json.dumps(best, indent=2, default=str) + "\n", encoding="utf-8"
    )
    plot_ablation_heatmap(table, figure_dir / "ablation_heatmap.png")
    print("Best ablation config:", json.dumps(best, indent=2, default=str))


def plot_ablation_heatmap(table: pd.DataFrame, output_path: Path) -> None:
    pivot = table.pivot_table(
        index=["alignment", "similarity"],
        columns="concentration",
        values="mean_average_precision",
    )
    figure, axis = plt.subplots(figsize=(13, 7))
    sns.heatmap(
        pivot,
        cmap="mako",
        annot=False,
        linewidths=0.25,
        cbar_kws={"label": "Macro mean AP"},
        ax=axis,
    )
    axis.set(
        title="DTI retrieval across alignment, dose handling, and similarity",
        xlabel="Compound concentration handling",
        ylabel="Alignment / similarity",
    )
    axis.tick_params(axis="x", rotation=40)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ablation.json")
    arguments = parser.parse_args()
    run(arguments.config)
