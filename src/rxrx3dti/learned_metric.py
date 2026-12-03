"""Cold-start splits and a compact contrastive two-tower retrieval model."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


def assert_split_disjoint(
    train: Collection[str],
    validation: Collection[str],
    test: Collection[str],
) -> None:
    """Raise if a held-out entity/group is present in any earlier split."""
    train_set, validation_set, test_set = map(set, (train, validation, test))
    if train_set & validation_set:
        raise AssertionError("Training and validation splits overlap")
    if train_set & test_set:
        raise AssertionError("Training and test splits overlap")
    if validation_set & test_set:
        raise AssertionError("Validation and test splits overlap")


def validate_split_manifest(
    records: Sequence[Mapping[str, object]],
    *,
    genes: Collection[str],
    compounds: Collection[str],
    seed_count: int,
) -> dict[int, dict[str, object]]:
    """Validate and normalize the saved cold-start split plan."""
    if seed_count < 1:
        raise ValueError("seed_count must be positive")
    plans: dict[int, dict[str, object]] = {}
    for record in records:
        if "gene_disjoint" not in record or "compound_cluster" not in record:
            continue
        seed = int(record["seed"])
        if seed in plans:
            raise ValueError(f"Duplicate saved split plan for seed {seed}")
        if not 0 <= seed < seed_count:
            raise ValueError(f"Saved split seed {seed} is outside the requested range")
        gene_groups_raw = record["gene_disjoint"]
        compound_groups_raw = record["compound_cluster"]
        if not isinstance(gene_groups_raw, Mapping) or not isinstance(
            compound_groups_raw, Mapping
        ):
            raise ValueError("Saved gene and compound split groups must be mappings")

        def read_group(section: Mapping[str, object], key: str) -> list[str]:
            values = section.get(key)
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValueError(f"Saved split group {key!r} must be a sequence")
            names = list(map(str, values))
            if not names or len(set(names)) != len(names):
                raise ValueError(f"Saved split group {key!r} must be non-empty and unique")
            return sorted(names)

        gene_groups = {
            key: read_group(gene_groups_raw, key)
            for key in ("train_genes", "validation_genes", "test_genes")
        }
        compound_groups = {
            key: read_group(compound_groups_raw, key)
            for key in ("train_compounds", "validation_compounds", "test_compounds")
        }
        cluster_groups = {}
        for key in ("train_cluster_ids", "validation_cluster_ids", "test_cluster_ids"):
            values = compound_groups_raw.get(key)
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValueError(f"Saved split group {key!r} must be a sequence")
            cluster_ids = list(map(int, values))
            if not cluster_ids or len(set(cluster_ids)) != len(cluster_ids):
                raise ValueError(
                    f"Saved split group {key!r} must be non-empty and unique"
                )
            cluster_groups[key] = sorted(cluster_ids)

        gene_sets = [set(gene_groups[key]) for key in gene_groups]
        compound_sets = [set(compound_groups[key]) for key in compound_groups]
        assert_split_disjoint(*gene_sets)
        assert_split_disjoint(*compound_sets)
        if set.union(*gene_sets) != set(map(str, genes)):
            raise ValueError(f"Saved gene split for seed {seed} does not cover current genes")
        if set.union(*compound_sets) != set(map(str, compounds)):
            raise ValueError(
                f"Saved compound split for seed {seed} does not cover current compounds"
            )
        cluster_sets = [
            set(cluster_groups[key]) for key in cluster_groups
        ]
        assert_split_disjoint(*cluster_sets)
        plans[seed] = {
            "seed": seed,
            "gene_disjoint": gene_groups,
            "compound_cluster": {**cluster_groups, **compound_groups},
        }

    expected_seeds = set(range(seed_count))
    if set(plans) != expected_seeds:
        raise ValueError(
            "Saved split manifest seeds do not match the requested range: "
            f"expected {sorted(expected_seeds)}, found {sorted(plans)}"
        )
    return plans


def split_genes(
    genes: Sequence[str],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.2,
) -> tuple[set[str], set[str], set[str]]:
    """Create gene-disjoint train/validation/test groups."""
    if test_fraction <= 0 or validation_fraction <= 0 or test_fraction + validation_fraction >= 1:
        raise ValueError("test and validation fractions must be positive and sum to less than one")
    ordered = np.asarray(sorted(set(map(str, genes))))
    if len(ordered) < 3:
        raise ValueError("At least three genes are needed for disjoint splits")
    rng = np.random.default_rng(seed)
    ordered = rng.permutation(ordered)
    n_test = max(1, round(len(ordered) * test_fraction))
    n_validation = max(1, round(len(ordered) * validation_fraction))
    if n_test + n_validation >= len(ordered):
        raise ValueError("Not enough genes for the requested split proportions")
    test = set(ordered[:n_test])
    validation = set(ordered[n_test : n_test + n_validation])
    train = set(ordered[n_test + n_validation :])
    assert_split_disjoint(train, validation, test)
    return train, validation, test


def cluster_compounds(
    compound_features: Mapping[str, np.ndarray],
    *,
    similarity_threshold: float = 0.98,
) -> dict[str, int]:
    """Cluster near-duplicate compound profiles using feature-only cosine distance."""
    if not 0 < similarity_threshold < 1:
        raise ValueError("similarity_threshold must be between zero and one")
    names = sorted(compound_features)
    if len(names) < 2:
        raise ValueError("At least two compound profiles are required")
    matrix = np.stack([compound_features[name] for name in names])
    similarities = cosine_similarity(matrix)
    distances = np.clip(1.0 - similarities, 0.0, 2.0)
    np.fill_diagonal(distances, 0.0)
    model = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=1.0 - similarity_threshold,
    )
    labels = model.fit_predict(distances)
    return {name: int(label) for name, label in zip(names, labels, strict=True)}


def split_compound_clusters(
    clusters: Mapping[str, int],
    *,
    seed: int,
    test_fraction: float = 0.2,
    validation_fraction: float = 0.2,
) -> tuple[set[str], set[str], set[str], set[int], set[int], set[int]]:
    """Split whole embedding-similarity clusters into train/validation/test."""
    cluster_ids = np.asarray(sorted(set(clusters.values())))
    if len(cluster_ids) < 3:
        raise ValueError("At least three compound clusters are required")
    rng = np.random.default_rng(seed)
    cluster_ids = rng.permutation(cluster_ids)
    n_test = max(1, round(len(cluster_ids) * test_fraction))
    n_validation = max(1, round(len(cluster_ids) * validation_fraction))
    if n_test + n_validation >= len(cluster_ids):
        raise ValueError("Not enough compound clusters for the requested split")
    test_clusters = set(map(int, cluster_ids[:n_test]))
    validation_clusters = set(
        map(int, cluster_ids[n_test : n_test + n_validation])
    )
    train_clusters = set(
        map(int, cluster_ids[n_test + n_validation :])
    )
    assert_split_disjoint(train_clusters, validation_clusters, test_clusters)

    def compounds_for(group_ids: set[int]) -> set[str]:
        return {name for name, label in clusters.items() if label in group_ids}

    train = compounds_for(train_clusters)
    validation = compounds_for(validation_clusters)
    test = compounds_for(test_clusters)
    assert_split_disjoint(train, validation, test)
    return (
        train,
        validation,
        test,
        train_clusters,
        validation_clusters,
        test_clusters,
    )


def compound_features_by_strategy(
    features: np.ndarray,
    metadata: pd.DataFrame,
    *,
    strategy: str,
    signal_magnitudes: Mapping[tuple[str, float], float],
    selected_concentration: float | None = None,
) -> dict[str, np.ndarray]:
    """Build one vector per compound for the learned tower."""
    profiles: dict[str, dict[float, np.ndarray]] = defaultdict(dict)
    for row_index, row in enumerate(metadata.itertuples(index=False)):
        if row.perturbation_type == "COMPOUND" and pd.notna(row.concentration):
            profiles[str(row.perturbation)][float(row.concentration)] = features[row_index]
    vectors = {}
    for compound, concentrations in profiles.items():
        ordered = sorted(concentrations)
        if strategy == "mean":
            vectors[compound] = np.mean(
                np.stack([concentrations[value] for value in ordered]), axis=0
            )
        elif strategy == "signal_weighted":
            weights = np.asarray(
                [signal_magnitudes.get((compound, value), 0.0) for value in ordered],
                dtype=float,
            )
            weights = (
                weights / weights.sum()
                if np.isfinite(weights).all() and weights.sum() > 0
                else np.full(len(ordered), 1.0 / len(ordered))
            )
            vectors[compound] = np.average(
                np.stack([concentrations[value] for value in ordered]),
                axis=0,
                weights=weights,
            )
        elif strategy == "single":
            if selected_concentration is None:
                raise ValueError("selected_concentration is required for strategy='single'")
            vector = concentrations.get(float(selected_concentration))
            if vector is not None:
                vectors[compound] = vector
        elif strategy in {"max_signal", "max"}:
            best_concentration = max(
                ordered,
                key=lambda value: signal_magnitudes.get((compound, value), 0.0),
            )
            vectors[compound] = concentrations[best_concentration]
        else:
            raise ValueError(f"Unknown compound vector strategy {strategy!r}")
    return vectors


class TwoTowerMetric(nn.Module):
    """Small MLP projections into a shared cosine-similarity space."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        output_dim: int = 64,
    ) -> None:
        super().__init__()
        self.compound_tower = self._make_tower(input_dim, hidden_dim, output_dim)
        self.gene_tower = self._make_tower(input_dim, hidden_dim, output_dim)

    @staticmethod
    def _make_tower(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def encode_compounds(self, values: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.compound_tower(values), dim=-1)

    def encode_genes(self, values: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.gene_tower(values), dim=-1)


@dataclass
class TrainedTwoTower:
    model: TwoTowerMetric
    compound_scaler: StandardScaler
    gene_scaler: StandardScaler
    train_compounds: frozenset[str]
    train_genes: frozenset[str]
    losses: list[float]

    def encode(
        self,
        compound_features: Mapping[str, np.ndarray],
        gene_features: Mapping[str, np.ndarray],
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Encode train or held-out entities with train-fitted feature scaling."""
        self.model.eval()
        with torch.no_grad():
            compounds = self._encode_map(
                compound_features, self.compound_scaler, self.model.encode_compounds
            )
            genes = self._encode_map(
                gene_features, self.gene_scaler, self.model.encode_genes
            )
        return compounds, genes

    @staticmethod
    def _encode_map(
        values: Mapping[str, np.ndarray],
        scaler: StandardScaler,
        encoder,
    ) -> dict[str, np.ndarray]:
        names = sorted(values)
        matrix = scaler.transform(np.stack([values[name] for name in names]))
        tensor = torch.as_tensor(matrix, dtype=torch.float32)
        encoded = encoder(tensor).cpu().numpy()
        return {name: encoded[index] for index, name in enumerate(names)}


def set_all_seeds(seed: int) -> None:
    """Set Python, NumPy, and CPU PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


def train_two_tower(
    compound_features: Mapping[str, np.ndarray],
    gene_features: Mapping[str, np.ndarray],
    positive_pairs: pd.DataFrame,
    *,
    train_compounds: Collection[str],
    train_genes: Collection[str],
    seed: int,
    epochs: int = 40,
    batch_size: int = 64,
    sampled_negatives: int = 8,
    hidden_dim: int = 128,
    output_dim: int = 64,
    temperature: float = 0.07,
    learning_rate: float = 1e-3,
) -> TrainedTwoTower:
    """Train multi-positive InfoNCE with in-batch and sampled gene negatives."""
    if epochs < 1 or batch_size < 2 or sampled_negatives < 1:
        raise ValueError("epochs, batch_size, and sampled_negatives must be positive")
    set_all_seeds(seed)
    allowed_compounds = set(train_compounds) & set(compound_features)
    allowed_genes = set(train_genes) & set(gene_features)
    pairs = positive_pairs[
        positive_pairs["treatment"].astype(str).isin(allowed_compounds)
        & positive_pairs["gene_symbol"].astype(str).isin(allowed_genes)
    ].drop_duplicates(["treatment", "gene_symbol"])
    positive_by_compound: dict[str, set[str]] = defaultdict(set)
    for compound, gene in pairs[["treatment", "gene_symbol"]].itertuples(
        index=False, name=None
    ):
        positive_by_compound[str(compound)].add(str(gene))
    compounds = sorted(positive_by_compound)
    genes = sorted(allowed_genes)
    if not compounds or not genes:
        raise ValueError("The training split contains no positive compound-gene pairs")

    compound_scaler = StandardScaler().fit(
        np.stack([compound_features[name] for name in compounds])
    )
    gene_scaler = StandardScaler().fit(
        np.stack([gene_features[name] for name in genes])
    )
    scaled_compounds = {
        name: compound_scaler.transform(compound_features[name][None, :])[0]
        for name in compounds
    }
    scaled_genes = {
        name: gene_scaler.transform(gene_features[name][None, :])[0]
        for name in genes
    }

    model = TwoTowerMetric(
        input_dim=len(next(iter(compound_features.values()))),
        hidden_dim=hidden_dim,
        output_dim=output_dim,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        epoch_order = rng.permutation(compounds)
        epoch_losses = []
        for start in range(0, len(epoch_order), batch_size):
            batch_compounds = list(epoch_order[start : start + batch_size])
            candidate_genes = set().union(
                *(positive_by_compound[name] for name in batch_compounds)
            )
            sampled_by_compound: dict[str, set[str]] = {}
            for compound in batch_compounds:
                eligible = sorted(set(genes) - positive_by_compound[compound])
                if eligible:
                    count = min(sampled_negatives, len(eligible))
                    sampled = rng.choice(eligible, size=count, replace=False)
                    sampled_by_compound[compound] = set(map(str, sampled))
                    candidate_genes.update(sampled_by_compound[compound])
            candidate_list = sorted(candidate_genes)
            if not candidate_list:
                continue
            compound_batch = torch.as_tensor(
                np.stack([scaled_compounds[name] for name in batch_compounds]),
                dtype=torch.float32,
            )
            gene_batch = torch.as_tensor(
                np.stack([scaled_genes[name] for name in candidate_list]),
                dtype=torch.float32,
            )
            compound_vectors = model.encode_compounds(compound_batch)
            gene_vectors = model.encode_genes(gene_batch)
            logits = compound_vectors @ gene_vectors.T / temperature
            positive_mask = torch.zeros_like(logits, dtype=torch.bool)
            candidate_index = {name: index for index, name in enumerate(candidate_list)}
            for row, compound in enumerate(batch_compounds):
                for gene in positive_by_compound[compound]:
                    positive_mask[row, candidate_index[gene]] = True
            log_denominator = torch.logsumexp(logits, dim=1)
            log_numerator = torch.logsumexp(
                logits.masked_fill(~positive_mask, -torch.inf), dim=1
            )
            loss = (log_denominator - log_numerator).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        if not epoch_losses:
            raise RuntimeError("No trainable batches produced a loss")
        losses.append(float(np.mean(epoch_losses)))
    return TrainedTwoTower(
        model=model,
        compound_scaler=compound_scaler,
        gene_scaler=gene_scaler,
        train_compounds=frozenset(compounds),
        train_genes=frozenset(genes),
        losses=losses,
    )


def score_encoded_entities(
    compound_vectors: Mapping[str, np.ndarray],
    gene_vectors: Mapping[str, np.ndarray],
    query_compounds: Collection[str],
    candidate_genes: Sequence[str],
) -> dict[str, np.ndarray]:
    """Return cosine scores in the exact requested candidate-gene order."""
    gene_matrix = np.stack([gene_vectors[gene] for gene in candidate_genes])
    scores = {}
    for compound in sorted(set(query_compounds)):
        if compound not in compound_vectors:
            continue
        scores[compound] = gene_matrix @ compound_vectors[compound]
    return scores


def macro_metric_rows(
    scores_by_compound: Mapping[str, np.ndarray],
    gene_order: Sequence[str],
    truth: pd.DataFrame,
    query_compounds: Collection[str],
    *,
    candidate_gene_pool: Collection[str],
    random_seed: int,
    precomputed_samples: Mapping[
        str, tuple[np.ndarray, np.ndarray]
    ] | None = None,
) -> pd.DataFrame:
    """Evaluate rankings with the EFAAR active/ineligible/negative rules."""
    from rxrx3dti.benchmark import compute_ap_auc, sample_for_item

    pool = set(candidate_gene_pool)
    gene_index = {gene: index for index, gene in enumerate(gene_order)}
    grouped = {str(name): group for name, group in truth.groupby("treatment", sort=False)}
    rng = np.random.default_rng(random_seed)
    rows = []
    for compound in sorted(set(query_compounds)):
        if compound not in grouped or compound not in scores_by_compound:
            continue
        if precomputed_samples is None:
            item = grouped[compound]
            item = item[item["gene_symbol"].astype(str).isin(pool)]
            targets, labels = sample_for_item(
                item,
                pool,
                min_negatives=20,
                random_seed=random_seed,
            )
        else:
            if compound not in precomputed_samples:
                continue
            targets, labels = precomputed_samples[compound]
        if not len(targets):
            continue
        target_indices = np.asarray([gene_index[name] for name in targets])
        selected_scores = scores_by_compound[compound][target_indices]
        random_scores = rng.random(len(targets))
        ap, auc = compute_ap_auc(selected_scores, labels)
        random_ap, random_auc = compute_ap_auc(random_scores, labels)
        rows.append(
            {
                "compound": compound,
                "average_precision": ap,
                "auc_roc": auc,
                "random_average_precision": random_ap,
                "random_auc_roc": random_auc,
                "active_targets": int(labels.sum()),
                "sampled_targets": int(len(labels)),
            }
        )
    return pd.DataFrame(rows)


def popularity_scores(
    training_pairs: pd.DataFrame, candidate_genes: Sequence[str]
) -> np.ndarray:
    """Train-only target-frequency scores for a non-phenotypic sanity baseline."""
    counts = training_pairs["gene_symbol"].astype(str).value_counts()
    return np.asarray([float(counts.get(gene, 0)) for gene in candidate_genes])
