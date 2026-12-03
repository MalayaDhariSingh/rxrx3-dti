"""Train and evaluate the two-tower model on gene- and compound-cold splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from rxrx3dti.analysis import compute_signal_magnitudes
from rxrx3dti.benchmark import (
    evaluate_dti,
    precompute_dti_samples,
    precompute_dti_scores,
)
from rxrx3dti.data import load_or_prepare_cached_map
from rxrx3dti.learned_metric import (
    assert_split_disjoint,
    cluster_compounds,
    compound_features_by_strategy,
    macro_metric_rows,
    popularity_scores,
    score_encoded_entities,
    split_compound_clusters,
    split_genes,
    train_two_tower,
    validate_split_manifest,
)


def load_alignment_maps(
    config: dict,
) -> dict[str, tuple[np.ndarray, pd.DataFrame, dict[tuple[str, float], float]]]:
    maps = {}
    for alignment in config["alignments"]:
        name = alignment["name"]
        features, metadata = load_or_prepare_cached_map(
            alignment=alignment["mode"],
            batch_col=alignment["batch_col"],
        )
        maps[name] = (
            features,
            metadata,
            compute_signal_magnitudes(features, metadata),
        )
    return maps


def validation_selection(
    maps: dict,
    truth: pd.DataFrame,
    configs: list[dict],
    *,
    candidate_gene_pool: set[str],
    candidate_genes: set[str] | None,
    validation_compounds: set[str] | None,
    seed: int,
) -> tuple[dict, float]:
    """Choose pipeline settings on validation groups, never on final test labels."""
    best_config = None
    best_score = -np.inf
    sampled_targets = precompute_dti_samples(
        truth,
        candidate_gene_pool,
        random_seed=seed,
        compound_subset=validation_compounds,
    )
    for candidate in configs:
        features, metadata, signal_magnitudes = maps[str(candidate["alignment"])]
        candidate_genes_arg = (
            candidate_gene_pool if candidate_genes is not None else None
        )
        scores, gene_order = precompute_dti_scores(
            features,
            metadata,
            truth,
            strategy=str(candidate["strategy"]),
            similarity=str(candidate["similarity"]),
            selected_concentration=candidate["selected_concentration"],
            signal_magnitudes=signal_magnitudes,
            candidate_genes=candidate_genes_arg,
            candidate_gene_pool=candidate_gene_pool,
            compound_subset=validation_compounds,
        )
        _, summary = evaluate_dti(
            features,
            metadata,
            truth,
            strategy=str(candidate["strategy"]),
            similarity=str(candidate["similarity"]),
            selected_concentration=candidate["selected_concentration"],
            signal_magnitudes=signal_magnitudes,
            random_seed=seed,
            precomputed_scores=scores,
            precomputed_gene_names=gene_order,
            precomputed_samples=sampled_targets,
            candidate_genes=candidate_genes_arg,
            candidate_gene_pool=candidate_gene_pool,
            compound_subset=validation_compounds,
        )
        score = summary["mean_average_precision"]
        if score > best_score:
            best_config = candidate
            best_score = score
    if best_config is None:
        raise ValueError("No pipeline configuration produced validation metrics")
    return best_config, float(best_score)


def evaluate_one_split(
    *,
    split_name: str,
    seed: int,
    train_compounds: set[str],
    validation_compounds: set[str],
    test_compounds: set[str],
    train_genes: set[str],
    validation_genes: set[str],
    test_genes: set[str],
    maps: dict,
    truth: pd.DataFrame,
    active_pairs: pd.DataFrame,
    all_genes: set[str],
    pipeline_configs: list[dict],
    epochs: int,
) -> tuple[list[dict], dict]:
    if split_name == "gene_disjoint":
        assert_split_disjoint(train_genes, validation_genes, test_genes)
    if split_name == "compound_cluster":
        assert_split_disjoint(train_compounds, validation_compounds, test_compounds)
    candidate_gene_pool = test_genes if split_name == "gene_disjoint" else all_genes
    validation_gene_pool = (
        validation_genes if split_name == "gene_disjoint" else all_genes
    )
    validation_compound_filter = (
        None if split_name == "gene_disjoint" else validation_compounds
    )
    best_config, validation_ap = validation_selection(
        maps,
        truth,
        pipeline_configs,
        candidate_gene_pool=validation_gene_pool,
        candidate_genes=(
            validation_gene_pool if split_name == "gene_disjoint" else None
        ),
        validation_compounds=validation_compound_filter,
        seed=seed,
    )

    training_compound_filter = (
        active_pairs["treatment"].astype(str).isin(train_compounds)
        if split_name == "compound_cluster"
        else np.ones(len(active_pairs), dtype=bool)
    )
    training_gene_filter = active_pairs["gene_symbol"].astype(str).isin(train_genes)
    train_pairs = active_pairs.loc[
        training_compound_filter & training_gene_filter
    ].copy()
    if train_pairs.empty:
        raise ValueError(f"{split_name} seed {seed} has no training positives")
    train_compound_ids = set(train_pairs["treatment"].astype(str))
    train_gene_ids = set(train_pairs["gene_symbol"].astype(str))
    if split_name == "gene_disjoint":
        assert not train_gene_ids & (validation_genes | test_genes)
    else:
        assert not train_compound_ids & (validation_compounds | test_compounds)

    features, metadata, signal_magnitudes = maps[best_config["alignment"]]
    compound_vectors = compound_features_by_strategy(
        features,
        metadata,
        strategy=str(best_config["strategy"]),
        selected_concentration=best_config["selected_concentration"],
        signal_magnitudes=signal_magnitudes,
    )
    gene_vectors = {
        str(row.perturbation): np.asarray(features[index])
        for index, row in enumerate(metadata.itertuples(index=False))
        if row.perturbation_type == "CRISPR"
        and str(row.perturbation) in all_genes
    }
    model = train_two_tower(
        compound_vectors,
        gene_vectors,
        train_pairs,
        train_compounds=train_compound_ids,
        train_genes=train_gene_ids,
        seed=seed,
        epochs=epochs,
    )
    encoded_compounds, encoded_genes = model.encode(compound_vectors, gene_vectors)
    if split_name == "gene_disjoint":
        query_compounds = set(truth.loc[
            truth["gene_symbol"].astype(str).isin(test_genes), "treatment"
        ].astype(str))
        test_compound_filter = None
    else:
        query_compounds = set(test_compounds) & set(truth["treatment"].astype(str))
        test_compound_filter = query_compounds
    candidate_gene_order = sorted(candidate_gene_pool)
    sampled_test_targets = precompute_dti_samples(
        truth,
        candidate_gene_pool,
        random_seed=seed,
        compound_subset=query_compounds,
    )
    model_scores = score_encoded_entities(
        encoded_compounds,
        encoded_genes,
        query_compounds,
        candidate_gene_order,
    )
    model_rows = macro_metric_rows(
        model_scores,
        candidate_gene_order,
        truth,
        query_compounds,
        candidate_gene_pool=candidate_gene_pool,
        random_seed=seed,
        precomputed_samples=sampled_test_targets,
    )

    candidate_gene_filter = (
        candidate_gene_pool if split_name == "gene_disjoint" else None
    )
    pipeline_scores, pipeline_gene_order = precompute_dti_scores(
        features,
        metadata,
        truth,
        strategy=str(best_config["strategy"]),
        similarity=str(best_config["similarity"]),
        selected_concentration=best_config["selected_concentration"],
        signal_magnitudes=signal_magnitudes,
        candidate_genes=candidate_gene_filter,
        candidate_gene_pool=candidate_gene_pool,
        compound_subset=test_compound_filter,
    )
    pipeline_rows, _ = evaluate_dti(
        features,
        metadata,
        truth,
        strategy=str(best_config["strategy"]),
        similarity=str(best_config["similarity"]),
        selected_concentration=best_config["selected_concentration"],
        signal_magnitudes=signal_magnitudes,
        random_seed=seed,
        precomputed_scores=pipeline_scores,
        precomputed_gene_names=pipeline_gene_order,
        precomputed_samples=sampled_test_targets,
        candidate_genes=candidate_gene_filter,
        candidate_gene_pool=candidate_gene_pool,
        compound_subset=test_compound_filter,
    )
    if set(model_rows["compound"]) != set(pipeline_rows["compound"]):
        raise AssertionError("Learned and Phase 2 test query subsets do not match")
    model_metric = model_rows.set_index("compound")
    pipeline_metric = pipeline_rows.set_index("compound")
    if not model_metric.index.equals(pipeline_metric.index):
        pipeline_metric = pipeline_metric.reindex(model_metric.index)

    popularity = popularity_scores(train_pairs, candidate_gene_order)
    popularity_map = {
        compound: popularity for compound in query_compounds
    }
    popularity_rows = macro_metric_rows(
        popularity_map,
        candidate_gene_order,
        truth,
        query_compounds,
        candidate_gene_pool=candidate_gene_pool,
        random_seed=seed,
        precomputed_samples=sampled_test_targets,
    )
    random_ap = float(model_rows["random_average_precision"].mean())
    random_auc = float(model_rows["random_auc_roc"].mean())
    result_rows = [
        {
            "split": split_name,
            "seed": seed,
            "method": "two_tower",
            "mean_average_precision": float(model_rows["average_precision"].mean()),
            "mean_auc_roc": float(model_rows["auc_roc"].mean()),
            "n_compounds": int(len(model_rows)),
        },
        {
            "split": split_name,
            "seed": seed,
            "method": "best_phase2",
            "mean_average_precision": float(pipeline_metric["average_precision"].mean()),
            "mean_auc_roc": float(pipeline_metric["auc_roc"].mean()),
            "n_compounds": int(len(pipeline_metric)),
        },
        {
            "split": split_name,
            "seed": seed,
            "method": "random",
            "mean_average_precision": random_ap,
            "mean_auc_roc": random_auc,
            "n_compounds": int(len(model_rows)),
        },
        {
            "split": split_name,
            "seed": seed,
            "method": "popularity",
            "mean_average_precision": float(
                popularity_rows["average_precision"].mean()
            ),
            "mean_auc_roc": float(popularity_rows["auc_roc"].mean()),
            "n_compounds": int(len(popularity_rows)),
        },
    ]
    details = {
        "split": split_name,
        "seed": seed,
        "best_phase2_config": best_config,
        "validation_ap": validation_ap,
        "train_interactions": int(len(train_pairs)),
        "train_compounds_used": len(model.train_compounds),
        "train_genes_used": len(model.train_genes),
        "validation_units": len(
            validation_genes
            if split_name == "gene_disjoint"
            else validation_compounds
        ),
        "test_units": len(
            test_genes if split_name == "gene_disjoint" else test_compounds
        ),
        "training_losses": model.losses,
    }
    return result_rows, details


def summarize_runs(runs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    summary_rows = []
    comparisons = {}
    for (split_name, method), group in runs.groupby(["split", "method"]):
        for metric in ("mean_average_precision", "mean_auc_roc"):
            values = group[metric].to_numpy(dtype=float)
            mean = float(values.mean())
            standard_deviation = float(values.std(ddof=1))
            interval = (
                float(t.ppf(0.975, len(values) - 1) * standard_deviation / np.sqrt(len(values)))
                if len(values) > 1
                else float("nan")
            )
            summary_rows.append(
                {
                    "split": split_name,
                    "method": method,
                    "metric": metric,
                    "mean": mean,
                    "std": standard_deviation,
                    "ci_lower": mean - interval,
                    "ci_upper": mean + interval,
                    "seeds": len(values),
                }
            )
    for split_name, group in runs.groupby("split"):
        pivot = group.pivot(index="seed", columns="method", values="mean_average_precision")
        differences = pivot["two_tower"] - pivot["best_phase2"]
        mean = float(differences.mean())
        standard_deviation = float(differences.std(ddof=1))
        interval = float(t.ppf(0.975, len(differences) - 1) * standard_deviation / np.sqrt(len(differences)))
        comparisons[split_name] = {
            "paired_mean_ap_difference_two_tower_minus_phase2": mean,
            "paired_difference_95ci_lower": mean - interval,
            "paired_difference_95ci_upper": mean + interval,
            "seeds": int(len(differences)),
            "ci_excludes_zero_in_favor_of_model": bool(mean - interval > 0),
        }
    return pd.DataFrame(summary_rows), comparisons


def main(seed_count: int = 5, epochs: int = 40) -> None:
    if seed_count < 5:
        raise ValueError("At least five seeds are required by the evaluation plan")
    ablation_config = json.loads(
        Path("configs/ablation.json").read_text(encoding="utf-8")
    )
    maps = load_alignment_maps(ablation_config)
    truth = pd.read_csv("data/raw/compound_gene_interactions.csv")
    active_pairs = truth.loc[truth["nM_value"].le(1000)].copy()
    baseline_features, baseline_metadata, baseline_signals = maps["pca_cs"]
    baseline_compounds = compound_features_by_strategy(
        baseline_features,
        baseline_metadata,
        strategy="mean",
        signal_magnitudes=baseline_signals,
    )
    all_genes = set(truth["gene_symbol"].astype(str)) & set(
        baseline_metadata.loc[
            baseline_metadata["perturbation_type"].eq("CRISPR"), "perturbation"
        ].astype(str)
    )
    annotated_compounds = set(truth["treatment"].astype(str))
    split_manifest_path = Path("results/learned_metric_splits.json")
    saved_splits = (
        validate_split_manifest(
            json.loads(split_manifest_path.read_text(encoding="utf-8")),
            genes=all_genes,
            compounds=baseline_compounds.keys(),
            seed_count=seed_count,
        )
        if split_manifest_path.exists()
        else None
    )
    clusters = (
        None
        if saved_splits is not None
        else cluster_compounds(baseline_compounds, similarity_threshold=0.98)
    )
    configs = []
    for alignment in ablation_config["alignments"]:
        for strategy in ablation_config["concentration_strategies"]:
            concentrations = (
                [0.0025, 0.01, 0.025, 0.1, 0.25, 1.0, 2.5, 10.0]
                if strategy == "single"
                else [None]
            )
            for concentration in concentrations:
                for similarity in ablation_config["similarities"]:
                    configs.append(
                        {
                            "alignment": alignment["name"],
                            "strategy": strategy,
                            "selected_concentration": concentration,
                            "similarity": similarity,
                        }
                    )

    all_rows = []
    split_details = []
    for seed in range(seed_count):
        if saved_splits is None:
            train_genes, validation_genes, test_genes = split_genes(
                sorted(all_genes), seed=seed
            )
            (
                train_compounds,
                validation_compounds,
                test_compounds,
                train_clusters,
                validation_clusters,
                test_clusters,
            ) = split_compound_clusters(clusters, seed=seed)
            split_plan = {
                "seed": seed,
                "gene_disjoint": {
                    "train_genes": sorted(train_genes),
                    "validation_genes": sorted(validation_genes),
                    "test_genes": sorted(test_genes),
                },
                "compound_cluster": {
                    "train_cluster_ids": sorted(train_clusters),
                    "validation_cluster_ids": sorted(validation_clusters),
                    "test_cluster_ids": sorted(test_clusters),
                    "train_compounds": sorted(train_compounds),
                    "validation_compounds": sorted(validation_compounds),
                    "test_compounds": sorted(test_compounds),
                },
            }
        else:
            split_plan = saved_splits[seed]
            gene_split = split_plan["gene_disjoint"]
            compound_split = split_plan["compound_cluster"]
            train_genes = set(gene_split["train_genes"])
            validation_genes = set(gene_split["validation_genes"])
            test_genes = set(gene_split["test_genes"])
            train_compounds = set(compound_split["train_compounds"])
            validation_compounds = set(compound_split["validation_compounds"])
            test_compounds = set(compound_split["test_compounds"])
        split_details.append(split_plan)
        for split_name, split_args in [
            (
                "gene_disjoint",
                {
                    "train_compounds": annotated_compounds,
                    "validation_compounds": annotated_compounds,
                    "test_compounds": annotated_compounds,
                    "train_genes": train_genes,
                    "validation_genes": validation_genes,
                    "test_genes": test_genes,
                },
            ),
            (
                "compound_cluster",
                {
                    "train_compounds": train_compounds & annotated_compounds,
                    "validation_compounds": validation_compounds & annotated_compounds,
                    "test_compounds": test_compounds & annotated_compounds,
                    "train_genes": all_genes,
                    "validation_genes": all_genes,
                    "test_genes": all_genes,
                },
            ),
        ]:
            result, details = evaluate_one_split(
                split_name=split_name,
                seed=seed,
                maps=maps,
                truth=truth,
                active_pairs=active_pairs,
                all_genes=all_genes,
                pipeline_configs=configs,
                epochs=epochs,
                **split_args,
            )
            all_rows.extend(result)
            split_details.append(details)
            print(
                f"{split_name} seed {seed}: best Phase 2 validation AP="
                f"{details['validation_ap']:.4f}",
                flush=True,
            )

    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(all_rows)
    runs.to_csv(output_dir / "learned_metric_runs.csv", index=False)
    summary, comparisons = summarize_runs(runs)
    summary.to_csv(output_dir / "learned_metric_summary.csv", index=False)
    (output_dir / "learned_metric_splits.json").write_text(
        json.dumps(split_details, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    report = {
        "seed_count": seed_count,
        "epochs": epochs,
        "compound_cluster_similarity_threshold": 0.98,
        "model": "TwoTowerMetric, hidden_dim=128, output_dim=64, InfoNCE temperature=0.07, 8 sampled negatives",
        "feature_scalers": "Fit only on training compounds and training genes",
        "validation_selection": "Best Phase 2 configuration chosen on validation groups for each seed/split; test labels are not used",
        "comparisons": comparisons,
    }
    (output_dir / "learned_metric_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "learned_metric_config.json").write_text(
        json.dumps({"seed_count": seed_count, "epochs": epochs}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
