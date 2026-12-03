"""Reproduce the published RxRx3-core OpenPhenom benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from rxrx3dti.benchmark import (
    COMPOUND_CONCENTRATIONS,
    evaluate_dti,
    gene_gene_recall,
    load_relationships,
    precompute_dti_samples,
    precompute_dti_scores,
)
from rxrx3dti.data import load_or_prepare_cached_map

ANNOTATION_DIR = Path("data/raw/benchmark_annotations")
PAPER_DTI_AP_MEAN = 0.277
PAPER_DTI_AP_STD = 0.016
RELATIONSHIP_SOURCES = ("CORUM", "HuMAP", "Reactome", "SIGNOR", "StringDB")
REFERENCE_COMPOUND_SEED = 42


def main(seed_count: int = 100, force: bool = False, start_seed: int = 0) -> None:
    if seed_count < 2:
        raise ValueError("At least two negative-sampling seeds are required")
    if start_seed < 0 or start_seed >= seed_count:
        raise ValueError("start_seed must be in [0, seed_count)")
    features, metadata = load_or_prepare_cached_map(force=force)
    truth = pd.read_csv("data/raw/compound_gene_interactions.csv")
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    configurations = [
        ("single", concentration)
        for concentration in COMPOUND_CONCENTRATIONS
    ] + [("max", None)]
    score_caches = {}
    for strategy, concentration in configurations:
        cache, genes = precompute_dti_scores(
            features,
            metadata,
            truth,
            strategy=strategy,
            similarity="abs_cosine",
            selected_concentration=concentration,
        )
        score_caches[(strategy, concentration)] = (cache, genes)

    run_rows: list[dict[str, float | int | str]] = []
    compound_rows: list[pd.DataFrame] = []
    if start_seed:
        run_path = output_dir / "baseline_dti_runs.csv"
        compound_path = output_dir / "baseline_dti_per_compound.csv"
        if not run_path.exists() or not compound_path.exists():
            raise FileNotFoundError("Cannot resume without the DTI checkpoint CSVs")
        previous_runs = pd.read_csv(run_path)
        previous_compounds = pd.read_csv(compound_path)
        completed_seeds = sorted(previous_runs["seed"].astype(int).unique().tolist())
        if completed_seeds != list(range(start_seed)):
            raise ValueError(
                f"Checkpoint contains seeds {completed_seeds}; expected 0 through {start_seed - 1}"
            )
        run_rows = previous_runs.to_dict(orient="records")
        if not previous_compounds.empty:
            compound_rows = [previous_compounds]
    candidate_gene_pool = score_caches[("max", None)][1]
    for seed in range(start_seed, seed_count):
        baseline_rng = np.random.default_rng(seed)
        sampled_targets = precompute_dti_samples(
            truth,
            candidate_gene_pool,
            random_seed=seed,
        )
        for strategy, concentration in configurations:
            scores, gene_order = score_caches[(strategy, concentration)]
            model_per_compound, model_summary = evaluate_dti(
                features,
                metadata,
                truth,
                strategy=strategy,
                similarity="abs_cosine",
                selected_concentration=concentration,
                random_seed=seed,
                precomputed_scores=scores,
                precomputed_gene_names=gene_order,
                precomputed_samples=sampled_targets,
            )
            random_per_compound, random_summary = evaluate_dti(
                features,
                metadata,
                truth,
                strategy=strategy,
                similarity="abs_cosine",
                selected_concentration=concentration,
                random_seed=seed,
                random_scores=True,
                random_rng=baseline_rng,
                precomputed_scores=scores,
                precomputed_gene_names=gene_order,
                precomputed_samples=sampled_targets,
            )
            label = "max" if strategy == "max" else str(concentration)
            run_rows.append(
                {
                    "seed": seed,
                    "strategy": strategy,
                    "concentration": label,
                    **{f"model_{key}": value for key, value in model_summary.items()},
                    **{f"random_{key}": value for key, value in random_summary.items()},
                }
            )
            model_per_compound["seed"] = seed
            model_per_compound["concentration"] = label
            model_per_compound["scorer"] = "OpenPhenom"
            random_per_compound["seed"] = seed
            random_per_compound["concentration"] = label
            random_per_compound["scorer"] = "random"
            if seed == REFERENCE_COMPOUND_SEED:
                compound_rows.extend([model_per_compound, random_per_compound])
        if (seed + 1) % 10 == 0:
            write_dti_tables(run_rows, compound_rows, output_dir)
            print(f"Completed {seed + 1}/{seed_count} negative-sampling seeds", flush=True)

    runs = write_dti_tables(run_rows, compound_rows, output_dir)
    gene_mask = metadata["perturbation_type"].eq("CRISPR").to_numpy()
    gene_names = metadata.loc[gene_mask, "perturbation"].astype(str).tolist()
    gene_rows = []
    for source in RELATIONSHIP_SOURCES:
        relationships = load_relationships(ANNOTATION_DIR / f"{source}.txt")
        result = gene_gene_recall(
            np.asarray(features[gene_mask]),
            gene_names,
            relationships,
        )
        gene_rows.append({"source": source, **result})
    gene_results = pd.DataFrame(gene_rows)
    gene_results.to_csv(output_dir / "baseline_gene_gene.csv", index=False)

    report = build_baseline_report(runs, gene_results, seed_count)
    write_baseline_report(report, output_dir)
    print(json.dumps(report, indent=2))


def write_dti_tables(
    run_rows: list[dict],
    compound_rows: list[pd.DataFrame],
    output_dir: Path,
) -> pd.DataFrame:
    """Checkpoint per-seed DTI results so an interrupted run remains auditable."""
    runs = pd.DataFrame(run_rows)
    runs.to_csv(output_dir / "baseline_dti_runs.csv", index=False)
    if compound_rows:
        compound_results = pd.concat(compound_rows, ignore_index=True)
    else:
        compound_results = pd.DataFrame(
            columns=[
                "compound",
                "average_precision",
                "auc_roc",
                "active_targets",
                "sampled_targets",
                "seed",
                "concentration",
                "scorer",
            ]
        )
    compound_results.to_csv(output_dir / "baseline_dti_per_compound.csv", index=False)
    metrics = [
        "model_mean_average_precision",
        "model_median_average_precision",
        "model_mean_auc_roc",
        "model_median_auc_roc",
        "random_mean_average_precision",
        "random_median_average_precision",
        "random_mean_auc_roc",
        "random_median_auc_roc",
    ]
    summaries = (
        runs.groupby(["strategy", "concentration"], sort=False)[metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summaries.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else str(column)
        for column in summaries.columns
    ]
    summaries.to_csv(output_dir / "baseline_dti_summary.csv", index=False)
    return runs


def build_baseline_report(
    runs: pd.DataFrame,
    gene_results: pd.DataFrame,
    seed_count: int,
) -> dict:
    """Summarize measured reference metrics and seed-level uncertainty."""
    max_row = runs.loc[runs["strategy"].eq("max")]
    model_mean = float(max_row["model_mean_average_precision"].mean())
    model_sd = float(max_row["model_mean_average_precision"].std(ddof=1))
    random_mean = float(max_row["random_mean_average_precision"].mean())
    random_sd = float(max_row["random_mean_average_precision"].std(ddof=1))
    model_margin = float(t.ppf(0.975, seed_count - 1) * model_sd / np.sqrt(seed_count))
    random_margin = float(t.ppf(0.975, seed_count - 1) * random_sd / np.sqrt(seed_count))
    within_tolerance = abs(model_mean - PAPER_DTI_AP_MEAN) <= 2 * PAPER_DTI_AP_STD
    return {
        "config": {
            "alignment": "PCA-CS, PCA fitted on all EMPTY_control wells; per-experiment scaling on controls",
            "aggregation": "mean by perturbation and concentration; mean over concentrations for genes",
            "dti_similarity": "absolute cosine",
            "dti_concentration_scoring": "elementwise maximum score across the eight official concentrations",
            "activity_threshold_nM": 1000,
            "inactivity_threshold_nM": 10000,
            "minimum_negatives": 20,
            "seeds": seed_count,
            "random_seed_schedule": f"0 through {seed_count - 1}",
        },
        "n_dti_runs": int(seed_count),
        "max_concentration_dti": {
            "openphenom_macro_ap_mean_over_seeds": model_mean,
            "openphenom_macro_ap_sd_over_seeds": model_sd,
            "openphenom_macro_ap_seed_mean_95ci": [
                model_mean - model_margin,
                model_mean + model_margin,
            ],
            "random_macro_ap_mean_over_seeds": random_mean,
            "random_macro_ap_sd_over_seeds": random_sd,
            "random_macro_ap_seed_mean_95ci": [
                random_mean - random_margin,
                random_mean + random_margin,
            ],
            "difference_from_paper_ap_mean": model_mean - PAPER_DTI_AP_MEAN,
            "paper_openphenom_ap_reference_mean": PAPER_DTI_AP_MEAN,
            "paper_openphenom_ap_reference_sd": PAPER_DTI_AP_STD,
            "within_two_reported_sd": bool(within_tolerance),
        },
        "gene_gene": gene_results.to_dict(orient="records"),
    }


def write_baseline_report(report: dict, output_dir: Path) -> None:
    (output_dir / "baseline_reproduction.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown_report(report, output_dir / "baseline_reproduction.md")


def write_markdown_report(report: dict, output_path: Path) -> None:
    """Render the measured baseline and comparison from the saved run outputs."""
    dti = report["max_concentration_dti"]
    lines = [
        "# Baseline reproduction",
        "",
        "All values below were generated from the downloaded RxRx3-core",
        "OpenPhenom-S/16 embeddings and the official EFAAR annotations/code",
        "definitions. The reference pipeline uses PCA-CS, the official active",
        "and inactivity thresholds, absolute cosine, and max-over-concentration",
        "DTI scoring. The random baseline uses matched sampled target labels.",
        "",
        "## DTI (max over eight concentrations)",
        "",
        "| Run summary | Mean AP | SD across seeds | 95% t interval for seed mean |",
        "|---|---:|---:|---:|",
        f"| OpenPhenom | {dti['openphenom_macro_ap_mean_over_seeds']:.4f} | {dti['openphenom_macro_ap_sd_over_seeds']:.4f} | [{dti['openphenom_macro_ap_seed_mean_95ci'][0]:.4f}, {dti['openphenom_macro_ap_seed_mean_95ci'][1]:.4f}] |",
        f"| Random | {dti['random_macro_ap_mean_over_seeds']:.4f} | {dti['random_macro_ap_sd_over_seeds']:.4f} | [{dti['random_macro_ap_seed_mean_95ci'][0]:.4f}, {dti['random_macro_ap_seed_mean_95ci'][1]:.4f}] |",
        f"| Paper OpenPhenom reference | {dti['paper_openphenom_ap_reference_mean']:.3f} | — | ±{dti['paper_openphenom_ap_reference_sd']:.3f} (published spread) |",
        "",
        f"Difference from the paper AP mean: {dti['difference_from_paper_ap_mean']:+.4f}. Within two reported spreads: **{dti['within_two_reported_sd']}**.",
        "The paper's reported ± value is not treated as a confidence interval; the seed-mean intervals above describe this reproduction's negative-sampling variation.",
        "",
        "## Gene-gene recall",
        "",
        "| EFAAR source | Null pairs | Matched relationships | Recall (outer 5% tails) |",
        "|---|---:|---:|---:|",
    ]
    for row in report["gene_gene"]:
        lines.append(
            f"| {row['source']} | {row['n_null_pairs']} | {row['n_relationships']} | {row['recall']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Reproduction notes",
            "",
            f"- Negative-sampling seeds: {report['n_dti_runs']}. Per-seed aggregate outputs are in `baseline_dti_runs.csv`; per-compound details for reference seed {REFERENCE_COMPOUND_SEED} are in `baseline_dti_per_compound.csv`.",
            "- The official EFAAR implementation averages per-compound AP/AUC (macro) and also reports AP quantiles; this report preserves both macro mean and median in the CSV outputs.",
            "- EFAAR's default gene-gene benchmark includes CORUM, HuMAP, Reactome, SIGNOR, and StringDB. The paper's summary table describes four sources; this reproduction records the full official code default.",
            "- RxRx3-core profile counts and the 735 non-control CRISPR label convention are documented in `docs/data_notes.md`.",
            "- The small residual difference from the paper may reflect release or evaluation-sampling details; the published summary does not isolate those effects, so exact numerical identity is not claimed.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    main(seed_count=args.seeds, force=args.force, start_seed=args.start_seed)
