"""Faithful RxRx3-core DTI and gene-gene benchmark metrics."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from rxrx3dti.align import cosine_scores

COMPOUND_CONCENTRATIONS = (0.0025, 0.01, 0.025, 0.1, 0.25, 1.0, 2.5, 10.0)
DTI_SOURCES = (
    "https://raw.githubusercontent.com/recursionpharma/EFAAR_benchmarking/"
    "trunk/efaar_benchmarking/benchmark_annotations/compound_gene_interactions.csv"
)


def compute_ap_auc(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Compute one-item average precision and ROC AUC, matching EFAAR behavior."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal lengths")
    if len(scores) == 0 or not labels.any():
        return 0.0, 0.5
    if labels.all():
        return 1.0, 0.5
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    positives_by_threshold = np.add.reduceat(sorted_labels, starts)
    true_positives = np.cumsum(positives_by_threshold)
    false_positives = ends - true_positives
    previous_true_positives = np.r_[0, true_positives[:-1]]
    precision = true_positives / (true_positives + false_positives)
    average_precision = np.sum(
        (true_positives - previous_true_positives)
        / labels.sum()
        * precision
    )

    descending_average_ranks = (starts + 1 + ends) / 2.0
    ascending_average_ranks = len(scores) + 1 - descending_average_ranks
    positive_rank_sum = np.sum(positives_by_threshold * ascending_average_ranks)
    n_positive = int(labels.sum())
    n_negative = len(labels) - n_positive
    auc = (
        positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * n_negative)
    return float(average_precision), float(auc)


def sample_for_item(
    item_data: pd.DataFrame,
    pool: set[str],
    *,
    activity_threshold: float = 1000.0,
    inactivity_threshold: float = 10000.0,
    target_col: str = "gene_symbol",
    min_negatives: int = 20,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the published active/ineligible/negative sampling rules to one drug."""
    active = set(
        item_data.loc[item_data["nM_value"] <= activity_threshold, target_col]
        .dropna()
        .astype(str)
    )
    if not active:
        return np.array([], dtype=str), np.array([], dtype=int)
    ineligible = set(
        item_data.loc[
            (item_data["nM_value"] > activity_threshold)
            & (item_data["nM_value"] <= inactivity_threshold),
            target_col,
        ]
        .dropna()
        .astype(str)
    )
    eligible = pool - active - ineligible
    n_negatives = max(2 * len(active), min_negatives)
    if len(eligible) < n_negatives:
        return np.array([], dtype=str), np.array([], dtype=int)
    rng = np.random.default_rng(random_seed)
    negatives = rng.choice(sorted(eligible), size=n_negatives, replace=False)
    targets = np.asarray(sorted(active) + list(negatives), dtype=str)
    labels = np.isin(targets, list(active)).astype(int)
    return targets, labels


def precompute_dti_samples(
    truth: pd.DataFrame,
    candidate_gene_pool: Collection[str],
    *,
    random_seed: int,
    activity_threshold: float = 1000.0,
    inactivity_threshold: float = 10000.0,
    min_negatives: int = 20,
    compound_subset: Collection[str] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Sample each compound's labeled target set once for repeated scorers."""
    pool = set(map(str, candidate_gene_pool))
    eligible_truth = truth[truth["gene_symbol"].astype(str).isin(pool)]
    if compound_subset is not None:
        eligible_truth = eligible_truth[
            eligible_truth["treatment"].astype(str).isin(set(compound_subset))
        ]
    samples = {}
    for compound, item_data in eligible_truth.groupby("treatment", sort=False):
        targets, labels = sample_for_item(
            item_data,
            pool,
            activity_threshold=activity_threshold,
            inactivity_threshold=inactivity_threshold,
            min_negatives=min_negatives,
            random_seed=random_seed,
        )
        if len(targets):
            samples[str(compound)] = (targets, labels)
    return samples


def _profiles_by_type(
    features: np.ndarray, metadata: pd.DataFrame
) -> tuple[dict[tuple[str, float], np.ndarray], dict[str, np.ndarray]]:
    if len(features) != len(metadata):
        raise ValueError("features and metadata must have matching rows")
    if not {"perturbation_type", "perturbation"}.issubset(metadata.columns):
        raise ValueError("metadata must include perturbation_type and perturbation")
    compounds: dict[tuple[str, float], np.ndarray] = {}
    genes: dict[str, np.ndarray] = {}
    for position, row in enumerate(metadata.itertuples(index=False)):
        if row.perturbation_type == "COMPOUND" and pd.notna(row.concentration):
            compounds[(str(row.perturbation), float(row.concentration))] = features[position]
        elif row.perturbation_type == "CRISPR":
            genes[str(row.perturbation)] = features[position]
    return compounds, genes


def _compound_embedding(
    name: str,
    concentrations: Sequence[float],
    profiles: Mapping[tuple[str, float], np.ndarray],
    signal_magnitudes: Mapping[tuple[str, float], float],
    strategy: str,
    selected_concentration: float | None,
) -> np.ndarray | None:
    available = [
        (float(conc), profiles[(name, float(conc))])
        for conc in concentrations
        if (name, float(conc)) in profiles
    ]
    if not available:
        return None
    if strategy == "max":
        return np.stack([profile for _, profile in available])
    if strategy == "mean":
        return np.mean([profile for _, profile in available], axis=0)
    if strategy == "single":
        if selected_concentration is None:
            raise ValueError("selected_concentration is required for strategy='single'")
        return profiles.get((name, float(selected_concentration)))
    magnitudes = np.asarray(
        [signal_magnitudes.get((name, concentration), 0.0) for concentration, _ in available],
        dtype=float,
    )
    if strategy == "max_signal":
        return available[int(np.argmax(magnitudes))][1]
    if strategy == "signal_weighted":
        if not np.isfinite(magnitudes).all() or magnitudes.sum() <= 0:
            weights = np.full(len(available), 1.0 / len(available))
        else:
            weights = magnitudes / magnitudes.sum()
        return np.average(np.stack([profile for _, profile in available]), axis=0, weights=weights)
    raise ValueError(f"Unknown concentration strategy {strategy!r}")


def precompute_dti_scores(
    features: np.ndarray,
    metadata: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    strategy: str = "max",
    similarity: str = "abs_cosine",
    selected_concentration: float | None = None,
    signal_magnitudes: Mapping[tuple[str, float], float] | None = None,
    candidate_genes: Collection[str] | None = None,
    candidate_gene_pool: Collection[str] | None = None,
    compound_subset: Collection[str] | None = None,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Calculate all compound-to-annotated-gene scores once for repeated seeds."""
    compounds, genes = _profiles_by_type(np.asarray(features), metadata)
    available_compounds = {name for name, _ in compounds}
    available_genes = set(genes)
    applicable_truth = truth[
        truth["treatment"].astype(str).isin(available_compounds)
        & truth["gene_symbol"].astype(str).isin(available_genes)
    ]
    if candidate_genes is not None:
        applicable_truth = applicable_truth[
            applicable_truth["gene_symbol"].astype(str).isin(set(candidate_genes))
        ]
    gene_pool = (
        set(candidate_gene_pool)
        if candidate_gene_pool is not None
        else set(applicable_truth["gene_symbol"].astype(str))
    )
    gene_pool &= available_genes
    applicable_truth = applicable_truth[
        applicable_truth["gene_symbol"].astype(str).isin(gene_pool)
    ]
    if compound_subset is not None:
        applicable_truth = applicable_truth[
            applicable_truth["treatment"].astype(str).isin(set(compound_subset))
        ]
    gene_names = sorted(gene_pool)
    if not gene_names:
        raise ValueError("No annotated target genes overlap the available profiles")
    gene_matrix = np.stack([genes[name] for name in gene_names])
    compound_names = sorted(applicable_truth["treatment"].astype(str).unique())

    if strategy == "max":
        rows: list[np.ndarray] = []
        row_compounds: list[str] = []
        for compound in compound_names:
            for name, concentration in compounds:
                if name == compound:
                    rows.append(compounds[(name, concentration)])
                    row_compounds.append(compound)
        if not rows:
            raise ValueError("No compound profiles available for scoring")
        all_scores = cosine_scores(np.stack(rows), gene_matrix, similarity)
        score_cache = {}
        row_compounds_array = np.asarray(row_compounds)
        for compound in compound_names:
            score_cache[compound] = np.max(all_scores[row_compounds_array == compound], axis=0)
        return score_cache, gene_names

    signal_magnitudes = signal_magnitudes or {}
    profiles = []
    available_names = []
    for compound in compound_names:
        concentrations = [concentration for name, concentration in compounds if name == compound]
        if strategy == "single":
            concentrations = [float(selected_concentration)]
        profile = _compound_embedding(
            compound,
            concentrations,
            compounds,
            signal_magnitudes,
            strategy,
            selected_concentration,
        )
        if profile is not None:
            profiles.append(profile)
            available_names.append(compound)
    if not profiles:
        raise ValueError("No compound profiles available for scoring")
    matrix = cosine_scores(np.stack(profiles), gene_matrix, similarity)
    return {name: matrix[index] for index, name in enumerate(available_names)}, gene_names


def evaluate_dti(
    features: np.ndarray,
    metadata: pd.DataFrame,
    truth: pd.DataFrame,
    *,
    strategy: str = "max",
    similarity: str = "abs_cosine",
    selected_concentration: float | None = None,
    signal_magnitudes: Mapping[tuple[str, float], float] | None = None,
    activity_threshold: float = 1000.0,
    inactivity_threshold: float = 10000.0,
    min_negatives: int = 20,
    random_seed: int = 42,
    random_scores: bool = False,
    random_rng: np.random.Generator | None = None,
    precomputed_scores: Mapping[str, np.ndarray] | None = None,
    precomputed_gene_names: Sequence[str] | None = None,
    precomputed_samples: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    candidate_genes: Collection[str] | None = None,
    candidate_gene_pool: Collection[str] | None = None,
    compound_subset: Collection[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Score sampled target links and return per-compound metrics and aggregates.

    The default ``max`` scorer takes the elementwise maximum absolute cosine over
    all tested concentrations for each compound/gene pair, as in EFAAR.
    """
    required = {"treatment", "gene_symbol", "nM_value"}
    if not required.issubset(truth.columns):
        raise ValueError(f"truth is missing columns: {sorted(required - set(truth.columns))}")
    if strategy not in {"max", "mean", "max_signal", "signal_weighted", "single"}:
        raise ValueError("Unsupported compound concentration strategy")
    signal_magnitudes = signal_magnitudes or {}
    compound_profiles, gene_profiles = _profiles_by_type(np.asarray(features), metadata)
    available_compounds = {name for name, _ in compound_profiles}
    available_genes = set(gene_profiles)
    truth = truth[
        truth["treatment"].astype(str).isin(available_compounds)
        & truth["gene_symbol"].astype(str).isin(available_genes)
    ].copy()
    if candidate_genes is not None:
        truth = truth[truth["gene_symbol"].astype(str).isin(set(candidate_genes))]
    if compound_subset is not None:
        truth = truth[truth["treatment"].astype(str).isin(set(compound_subset))]
    pool = (
        set(candidate_gene_pool)
        if candidate_gene_pool is not None
        else set(truth["gene_symbol"].astype(str).unique())
    )
    pool &= available_genes
    if not pool:
        raise ValueError("No annotated target genes overlap the available profiles")
    gene_names = sorted(pool)
    gene_index = {name: index for index, name in enumerate(gene_names)}
    if precomputed_scores is not None:
        if precomputed_gene_names is None or list(precomputed_gene_names) != gene_names:
            raise ValueError("precomputed gene order does not match the filtered target pool")
    else:
        gene_matrix = np.stack([gene_profiles[name] for name in gene_names])
    truth_by_compound = {
        str(name): group
        for name, group in truth.groupby("treatment", sort=False)
    }
    compound_names = sorted(truth_by_compound)
    rows: list[dict[str, float | int | str]] = []
    rng = random_rng if random_rng is not None else np.random.default_rng(random_seed)

    for compound in compound_names:
        if precomputed_samples is None:
            item_data = truth_by_compound[compound]
            targets, labels = sample_for_item(
                item_data,
                pool,
                activity_threshold=activity_threshold,
                inactivity_threshold=inactivity_threshold,
                min_negatives=min_negatives,
                random_seed=random_seed,
            )
        else:
            if compound not in precomputed_samples:
                continue
            targets, labels = precomputed_samples[compound]
        if len(targets) == 0:
            continue
        if precomputed_scores is not None:
            if compound not in precomputed_scores:
                continue
            target_indices = np.asarray([gene_index[target] for target in targets])
            scores = precomputed_scores[compound][target_indices]
        else:
            concentrations = [
                conc for (drug, conc) in compound_profiles if drug == compound
            ]
            if strategy == "single":
                concentrations = [float(selected_concentration)]
            compound_profile = _compound_embedding(
                compound,
                concentrations,
                compound_profiles,
                signal_magnitudes,
                strategy,
                selected_concentration,
            )
            if compound_profile is None:
                continue
            target_indices = np.asarray([gene_index[target] for target in targets])
            candidate_profiles = gene_matrix[target_indices]
            if strategy == "max":
                all_scores = cosine_scores(compound_profile, candidate_profiles, similarity)
                scores = np.max(all_scores, axis=0)
            else:
                scores = cosine_scores(compound_profile[None, :], candidate_profiles, similarity)[0]
        if random_scores:
            scores = rng.random(len(labels))
        ap, auc = compute_ap_auc(scores, labels)
        rows.append(
            {
                "compound": compound,
                "average_precision": ap,
                "auc_roc": auc,
                "active_targets": int(labels.sum()),
                "sampled_targets": int(len(labels)),
            }
        )
    per_compound = pd.DataFrame(rows)
    if per_compound.empty:
        raise ValueError("No compounds had enough eligible negative targets to score")
    summary = {
        "n_compounds": int(len(per_compound)),
        "mean_average_precision": float(per_compound["average_precision"].mean()),
        "median_average_precision": float(per_compound["average_precision"].median()),
        "mean_auc_roc": float(per_compound["auc_roc"].mean()),
        "median_auc_roc": float(per_compound["auc_roc"].median()),
    }
    return per_compound, summary


def bootstrap_compounds(
    per_compound: pd.DataFrame,
    *,
    metric: str = "average_precision",
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> tuple[float, float, float]:
    """Compound-resampling percentile CI for the macro-mean metric."""
    values = per_compound[metric].to_numpy(dtype=float)
    if not len(values):
        raise ValueError("Cannot bootstrap an empty compound table")
    rng = np.random.default_rng(random_seed)
    samples = rng.choice(values, size=(n_bootstrap, len(values)), replace=True).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(values.mean()), float(lower), float(upper)


def bootstrap_paired_difference(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    metric: str = "average_precision",
    entity: str = "compound",
    n_bootstrap: int = 4000,
    confidence: float = 0.95,
    random_seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap a paired right-minus-left mean difference across entities."""
    if entity not in left or entity not in right or metric not in left or metric not in right:
        raise ValueError(f"Both tables must contain {entity!r} and {metric!r}")
    if left[entity].duplicated().any() or right[entity].duplicated().any():
        raise ValueError(f"Each table must have one row per {entity}")
    paired = left[[entity, metric]].merge(
        right[[entity, metric]],
        on=entity,
        how="inner",
        suffixes=("_left", "_right"),
        validate="one_to_one",
    )
    if paired.empty:
        raise ValueError("No matching entities are available for paired bootstrap")
    differences = (
        paired[f"{metric}_right"] - paired[f"{metric}_left"]
    ).to_numpy(dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("Paired metric values must be finite")
    rng = np.random.default_rng(random_seed)
    samples = rng.choice(
        differences,
        size=(n_bootstrap, len(differences)),
        replace=True,
    ).mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(differences.mean()), float(lower), float(upper)


def load_relationships(path: str | Path) -> pd.DataFrame:
    """Load and canonicalize an EFAAR gene-pair annotation table."""
    frame = pd.read_csv(path)
    if not {"entity1", "entity2"}.issubset(frame.columns):
        raise ValueError(f"Relationship file {path} needs entity1 and entity2 columns")
    pairs = frame[["entity1", "entity2"]].dropna().astype(str)
    canonical = pairs.apply(lambda row: sorted(row.tolist()), axis=1, result_type="expand")
    canonical.columns = ["entity1", "entity2"]
    return canonical.loc[canonical["entity1"] != canonical["entity2"]].drop_duplicates()


def gene_gene_recall(
    gene_features: np.ndarray,
    gene_names: Sequence[str],
    relationships: pd.DataFrame,
    *,
    thresholds: tuple[float, float] = (0.05, 0.95),
) -> dict[str, float | int]:
    """EFAAR recall among the outer tails of all unique pairwise gene cosines."""
    if not 0 <= thresholds[0] < thresholds[1] <= 1:
        raise ValueError("thresholds must satisfy 0 <= low < high <= 1")
    features = np.asarray(gene_features, dtype=float)
    names = list(map(str, gene_names))
    if len(features) != len(names) or len(set(names)) != len(names):
        raise ValueError("Each gene must have exactly one unique feature row")
    if len(names) < 2:
        raise ValueError("At least two genes are required")
    similarities = cosine_scores(features, features, "cosine")
    upper = np.triu_indices(len(names), k=1)
    null = similarities[upper]
    gene_index = {name: index for index, name in enumerate(names)}
    matched = relationships[
        relationships["entity1"].astype(str).isin(gene_index)
        & relationships["entity2"].astype(str).isin(gene_index)
    ]
    if matched.empty:
        return {"n_null_pairs": int(len(null)), "n_relationships": 0, "recall": float("nan")}
    query = np.asarray(
        [
            similarities[gene_index[str(left)], gene_index[str(right)]]
            for left, right in matched.itertuples(index=False, name=None)
        ]
    )
    ordered = np.sort(null)
    ranks_left = np.searchsorted(ordered, query, side="left") / len(ordered)
    ranks_right = np.searchsorted(ordered, query, side="right") / len(ordered)
    recall = np.mean((ranks_right <= thresholds[0]) | (ranks_left >= thresholds[1]))
    return {
        "n_null_pairs": int(len(null)),
        "n_relationships": int(len(query)),
        "recall": float(recall),
    }
