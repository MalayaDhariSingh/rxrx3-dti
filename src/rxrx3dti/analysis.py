"""Reproducible signal, retrieval, and visualization analyses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_signal_magnitudes(
    features: np.ndarray,
    metadata: pd.DataFrame,
    *,
    control_key: str = "EMPTY_control",
) -> dict[tuple[str, float], float]:
    """Measure compound signal as Euclidean distance from the aligned control centroid."""
    x = np.asarray(features, dtype=float)
    if len(x) != len(metadata):
        raise ValueError("features and metadata must have matching rows")
    control_mask = metadata["perturbation"].astype(str).eq(control_key).to_numpy()
    if not control_mask.any():
        raise ValueError(f"No {control_key!r} control profile is available")
    centroid = x[control_mask].mean(axis=0)
    compound_mask = metadata["perturbation_type"].eq("COMPOUND").to_numpy()
    magnitudes = {}
    for row_index in np.flatnonzero(compound_mask):
        row = metadata.iloc[row_index]
        if pd.isna(row["concentration"]):
            continue
        key = (str(row["perturbation"]), float(row["concentration"]))
        magnitudes[key] = float(np.linalg.norm(x[row_index] - centroid))
    return magnitudes


def rank_known_targets(
    scores_by_compound: Mapping[str, np.ndarray],
    gene_names: Sequence[str],
    truth: pd.DataFrame,
    signal_magnitudes: Mapping[tuple[str, float], float],
    *,
    selected_concentration: float | None = None,
    activity_threshold: float = 1000.0,
) -> pd.DataFrame:
    """Rank each compound's best active annotated target among all supplied genes."""
    required = {"treatment", "gene_symbol", "nM_value"}
    if not required.issubset(truth.columns):
        raise ValueError(f"truth is missing columns: {sorted(required - set(truth.columns))}")
    genes = list(map(str, gene_names))
    if len(set(genes)) != len(genes):
        raise ValueError("gene_names must contain unique knockout labels")
    gene_indices = {gene: index for index, gene in enumerate(genes)}
    active_truth = truth.loc[truth["nM_value"].le(activity_threshold)]
    rows = []
    for compound, group in active_truth.groupby("treatment", sort=True):
        compound = str(compound)
        if compound not in scores_by_compound:
            continue
        active_targets = sorted(
            set(group["gene_symbol"].dropna().astype(str)) & gene_indices.keys()
        )
        if not active_targets:
            continue
        scores = np.asarray(scores_by_compound[compound], dtype=float)
        if scores.shape != (len(genes),) or not np.isfinite(scores).all():
            raise ValueError(f"Scores for {compound!r} must be finite and match gene_names")
        best_target = min(
            active_targets,
            key=lambda gene: (-scores[gene_indices[gene]], gene),
        )
        best_score = scores[gene_indices[best_target]]
        if selected_concentration is None:
            available_magnitudes = [
                magnitude
                for (name, _), magnitude in signal_magnitudes.items()
                if name == compound
            ]
            if not available_magnitudes:
                raise ValueError(f"No signal magnitude is available for {compound!r}")
            signal_magnitude = max(available_magnitudes)
        else:
            signal_key = (compound, float(selected_concentration))
            if signal_key not in signal_magnitudes:
                raise ValueError(
                    f"No signal magnitude is available for {compound!r} at "
                    f"{selected_concentration:g} µM"
                )
            signal_magnitude = signal_magnitudes[signal_key]
        rows.append(
            {
                "compound": compound,
                "n_known_targets": len(active_targets),
                "best_target": best_target,
                "best_target_rank": 1 + int(np.count_nonzero(scores > best_score)),
                "signal_magnitude": float(signal_magnitude),
            }
        )
    if not rows:
        raise ValueError("No compounds have active annotated targets in the knockout set")
    return pd.DataFrame(
        rows,
        columns=[
            "compound",
            "n_known_targets",
            "best_target",
            "best_target_rank",
            "signal_magnitude",
        ],
    ).sort_values(
        ["best_target_rank", "compound"], ignore_index=True
    )


def compute_compound_retrieval_ranks(
    features: np.ndarray,
    metadata: pd.DataFrame,
    truth: pd.DataFrame,
    best_pipeline: Mapping[str, object],
) -> pd.DataFrame:
    """Score active targets against every non-control CRISPR profile."""
    from rxrx3dti.benchmark import precompute_dti_scores

    gene_mask = metadata["perturbation_type"].eq("CRISPR") & metadata[
        "perturbation"
    ].ne("EMPTY_control")
    gene_names = sorted(metadata.loc[gene_mask, "perturbation"].astype(str).unique())
    if not gene_names:
        raise ValueError("No non-control CRISPR knockout profiles are available")
    strategy = str(best_pipeline["strategy"])
    similarity = str(best_pipeline["similarity"])
    selected_concentration = best_pipeline.get("selected_concentration")
    if selected_concentration is not None:
        selected_concentration = float(selected_concentration)
    signal_magnitudes = compute_signal_magnitudes(features, metadata)
    scores_by_compound, scored_genes = precompute_dti_scores(
        features,
        metadata,
        truth,
        strategy=strategy,
        similarity=similarity,
        selected_concentration=selected_concentration,
        signal_magnitudes=signal_magnitudes,
        candidate_gene_pool=gene_names,
    )
    return rank_known_targets(
        scores_by_compound,
        scored_genes,
        truth,
        signal_magnitudes,
        selected_concentration=selected_concentration,
    )


def select_demo_compounds(retrieval_ranks: pd.DataFrame) -> dict[str, str]:
    """Choose distinct success, failure, and median-rank demo compounds."""
    required = {
        "compound",
        "n_known_targets",
        "best_target_rank",
        "signal_magnitude",
    }
    if not required.issubset(retrieval_ranks.columns):
        raise ValueError(
            f"retrieval_ranks is missing columns: "
            f"{sorted(required - set(retrieval_ranks.columns))}"
        )
    ranks = retrieval_ranks.dropna(subset=["best_target_rank", "signal_magnitude"])
    if len(ranks) < 3:
        raise ValueError("At least three ranked compounds are needed for demo picks")
    successes = ranks.loc[ranks["n_known_targets"].eq(1)].sort_values(
        ["best_target_rank", "signal_magnitude", "compound"],
        ascending=[True, False, True],
    )
    if successes.empty:
        raise ValueError("No best-retrieved compound has exactly one known active target")
    success = str(successes.iloc[0]["compound"])
    failures = ranks.loc[~ranks["compound"].astype(str).eq(success)].sort_values(
        ["best_target_rank", "signal_magnitude", "compound"],
        ascending=[False, False, True],
    )
    failure = str(failures.iloc[0]["compound"])
    remaining = ranks.loc[
        ~ranks["compound"].astype(str).isin({success, failure})
    ].copy()
    median_rank = ranks["best_target_rank"].median()
    remaining["_median_distance"] = (
        remaining["best_target_rank"] - median_rank
    ).abs()
    median = str(
        remaining.sort_values(["_median_distance", "compound"]).iloc[0]["compound"]
    )
    return {"Success": success, "Failure": failure, "Median": median}


def summarize_compound_performance(
    per_compound: pd.DataFrame,
    truth: pd.DataFrame,
    signal_magnitudes: Mapping[tuple[str, float], float],
) -> pd.DataFrame:
    """Join retrieval scores with signal strength and annotation polypharmacology."""
    required = {"compound", "average_precision"}
    if not required.issubset(per_compound.columns):
        raise ValueError("per_compound needs compound and average_precision columns")
    score_columns = ["average_precision"]
    if "auc_roc" in per_compound:
        score_columns.append("auc_roc")
    scores = per_compound.groupby("compound", as_index=False)[score_columns].mean()
    if per_compound["compound"].duplicated().any():
        score_std = per_compound.groupby("compound", as_index=False)[
            "average_precision"
        ].std()
        scores = scores.merge(
            score_std.rename(columns={"average_precision": "average_precision_sd"}),
            on="compound",
            how="left",
        )
    signal_rows = [
        {"compound": compound, "concentration": concentration, "signal_magnitude": value}
        for (compound, concentration), value in signal_magnitudes.items()
    ]
    signal_frame = pd.DataFrame(signal_rows)
    if signal_frame.empty:
        raise ValueError("No compound signal magnitudes were computed")
    strongest = signal_frame.loc[
        signal_frame.groupby("compound")["signal_magnitude"].idxmax()
    ].rename(
        columns={
            "concentration": "strongest_signal_concentration",
            "signal_magnitude": "max_signal_magnitude",
        }
    )
    target_counts = (
        truth.groupby("treatment")["gene_symbol"]
        .nunique()
        .rename("annotated_target_count")
        .rename_axis("compound")
        .reset_index()
    )
    result = scores.merge(strongest, on="compound", how="left").merge(
        target_counts, on="compound", how="left"
    )
    result["annotated_target_count"] = result["annotated_target_count"].fillna(0).astype(int)
    return result.sort_values("average_precision", ascending=False).reset_index(drop=True)


def spearman_summary(
    frame: pd.DataFrame,
    *,
    x_column: str,
    y_column: str = "average_precision",
) -> dict[str, float | int]:
    """Return rank correlation and the tested row count."""
    valid = frame[[x_column, y_column]].dropna()
    if len(valid) < 3 or valid[x_column].nunique() < 2:
        return {"n": int(len(valid)), "spearman_rho": float("nan"), "p_value": float("nan")}
    rho, p_value = spearmanr(valid[x_column], valid[y_column])
    return {"n": int(len(valid)), "spearman_rho": float(rho), "p_value": float(p_value)}


def write_top_compounds(
    summary: pd.DataFrame,
    output_dir: str | Path = "results",
    *,
    count: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the best- and worst-retrieved compound tables."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    successes = summary.nlargest(count, "average_precision")
    failures = summary.nsmallest(count, "average_precision")
    successes.to_csv(output_path / "top_20_successes.csv", index=False)
    failures.to_csv(output_path / "top_20_failures.csv", index=False)
    return successes, failures


def plot_signal_vs_success(
    summary: pd.DataFrame,
    output_path: str | Path = "figures/signal_magnitude_vs_success.png",
) -> dict[str, float | int]:
    """Create the labeled compound signal-versus-retrieval figure."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    relation = spearman_summary(summary, x_column="max_signal_magnitude")
    figure, axis = plt.subplots(figsize=(7.5, 5.2))
    sns.regplot(
        data=summary,
        x="max_signal_magnitude",
        y="average_precision",
        lowess=False,
        ci=None,
        scatter_kws={"alpha": 0.45, "s": 24},
        line_kws={"color": "#b33f62", "linewidth": 2},
        ax=axis,
    )
    axis.set(
        title="Compound phenotype signal and DTI retrieval",
        xlabel="Maximum concentration signal (distance from control centroid)",
        ylabel="Mean per-compound average precision",
    )
    axis.text(
        0.02,
        0.98,
        f"Spearman rho={relation['spearman_rho']:.3f}; n={relation['n']}",
        transform=axis.transAxes,
        va="top",
    )
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return relation


def plot_baseline_vs_improved(
    baseline_mean: float,
    baseline_lower: float,
    baseline_upper: float,
    improved_mean: float,
    improved_lower: float,
    improved_upper: float,
    output_path: str | Path = "figures/baseline_vs_best.png",
    *,
    seed: int = 42,
) -> None:
    """Plot baseline and selected pipeline means with compound-bootstrap CIs."""
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    means = [baseline_mean, improved_mean]
    errors = [
        [baseline_mean - baseline_lower, improved_mean - improved_lower],
        [baseline_upper - baseline_mean, improved_upper - improved_mean],
    ]
    figure, axis = plt.subplots(figsize=(6.5, 4.8))
    axis.bar(
        [f"PCA-CS reference (seed {seed})", f"Selected pipeline (seed {seed})"],
        means,
        color=["#526b8e", "#d88450"],
    )
    axis.errorbar(
        [0, 1],
        means,
        yerr=errors,
        fmt="none",
        ecolor="#222222",
        capsize=5,
    )
    axis.set(
        title="Zero-shot compound-target retrieval",
        ylabel="Macro mean average precision (95% compound-bootstrap CI)",
        ylim=(0, max(0.35, max(improved_upper, baseline_upper) * 1.15)),
    )
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_learned_cold_start(
    runs: pd.DataFrame,
    output_path: str | Path = "figures/learned_metric_cold_start.png",
) -> None:
    """Plot learned and sanity baseline cold-start metrics with seed error bars."""
    import matplotlib.pyplot as plt

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for axis, split_name in zip(axes, ["gene_disjoint", "compound_cluster"], strict=True):
        subset = runs.loc[runs["split"].eq(split_name)]
        grouped = subset.groupby("method")["mean_average_precision"].agg(["mean", "std"])
        names = grouped.index.tolist()
        display_names = {
            "best_phase2": "Best Phase 2",
            "two_tower": "Two-tower",
            "random": "Random",
            "popularity": "Popularity",
        }
        palette = {
            "best_phase2": "#526b8e",
            "two_tower": "#d88450",
            "random": "#8a9b68",
            "popularity": "#9073a8",
        }
        axis.bar(
            [display_names[name] for name in names],
            grouped["mean"],
            yerr=grouped["std"].fillna(0),
            capsize=4,
            color=[palette.get(name, "#8a9b68") for name in names],
        )
        axis.set_title(split_name.replace("_", " ").title())
        axis.set_ylabel("Macro mean average precision (mean ± SD across seeds)")
        axis.tick_params(axis="x", rotation=25)
    figure.suptitle("Cold-start DTI retrieval")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_umap(
    features: np.ndarray,
    metadata: pd.DataFrame,
    signal_magnitudes: Mapping[tuple[str, float], float],
    output_path: str | Path = "figures/umap_profiles.png",
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Fit a fixed-seed UMAP to control, gene, and mean-compound profiles."""
    import matplotlib.pyplot as plt
    import umap

    from rxrx3dti.learned_metric import compound_features_by_strategy

    control_mask = metadata["perturbation"].astype(str).eq("EMPTY_control")
    gene_mask = (
        metadata["perturbation_type"].eq("CRISPR")
        & ~metadata["perturbation"].astype(str).eq("EMPTY_control")
    )
    genes = {
        str(row.perturbation): np.asarray(features[index])
        for index, row in enumerate(metadata.itertuples(index=False))
        if gene_mask.iloc[index]
    }
    compounds = compound_features_by_strategy(
        features,
        metadata,
        strategy="mean",
        signal_magnitudes=signal_magnitudes,
    )
    if not control_mask.any() or not gene_mask.any():
        raise ValueError("UMAP requires control and gene profiles")
    control = np.asarray(features[control_mask.to_numpy()]).mean(axis=0)
    entities = [("EMPTY_control", "control", control)]
    entities.extend((name, "gene", value) for name, value in sorted(genes.items()))
    entities.extend((name, "compound", value) for name, value in sorted(compounds.items()))
    matrix = np.stack([value for _, _, value in entities])
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.15,
        metric="cosine",
        random_state=seed,
        transform_seed=seed,
        n_jobs=1,
    )
    coordinates = reducer.fit_transform(matrix)
    result = pd.DataFrame(
        {
            "entity": [name for name, _, _ in entities],
            "type": [kind for _, kind, _ in entities],
            "umap_1": coordinates[:, 0],
            "umap_2": coordinates[:, 1],
        }
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 6))
    palette = {"gene": "#4778a8", "compound": "#d68b45", "control": "#59636e"}
    for kind in ("gene", "compound"):
        subset = result.loc[result["type"].eq(kind)]
        axis.scatter(
            subset["umap_1"],
            subset["umap_2"],
            s=18,
            alpha=0.65,
            c=palette[kind],
            linewidths=0,
            label=kind,
        )
    control = result.loc[result["type"].eq("control")]
    axis.scatter(
        control["umap_1"],
        control["umap_2"],
        s=100,
        marker="*",
        c=palette["control"],
        edgecolors="white",
        linewidths=0.7,
        label="control centroid",
        zorder=3,
    )
    axis.set_title("RxRx3-core OpenPhenom profiles (UMAP)")
    axis.set_xlabel("UMAP 1")
    axis.set_ylabel("UMAP 2")
    axis.legend(title="Profile type")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return result
