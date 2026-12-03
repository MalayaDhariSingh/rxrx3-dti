import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from rxrx3dti.align import align_embeddings, cosine_scores
from rxrx3dti.aggregate import perturbation_label
from rxrx3dti.analysis import rank_known_targets, select_demo_compounds
from rxrx3dti.benchmark import (
    compute_ap_auc,
    bootstrap_paired_difference,
    evaluate_dti,
    gene_gene_recall,
    precompute_dti_samples,
    precompute_dti_scores,
    sample_for_item,
)
from rxrx3dti.learned_metric import (
    assert_split_disjoint,
    cluster_compounds,
    compound_features_by_strategy,
    split_compound_clusters,
    split_genes,
    train_two_tower,
    validate_split_manifest,
)
from rxrx3dti.validation import gene_label_permutation_null, summarize_permutation_null


def test_ap_auc_matches_ranked_example():
    ap, auc = compute_ap_auc(
        np.array([0.9, 0.8, 0.1, 0.2]),
        np.array([1, 0, 1, 0]),
    )
    assert ap == 0.75
    assert auc == 0.5


def test_ap_auc_matches_sklearn_with_tied_scores():
    rng = np.random.default_rng(42)
    for _ in range(25):
        labels = rng.integers(0, 2, size=32)
        labels[0] = 1
        labels[1] = 0
        scores = rng.integers(0, 5, size=32).astype(float)
        actual = compute_ap_auc(scores, labels)
        expected = (
            average_precision_score(labels, scores),
            roc_auc_score(labels, scores),
        )
        np.testing.assert_allclose(actual, expected)


def test_activity_sampling_excludes_ineligible_and_uses_minimum_negatives():
    truth = pd.DataFrame(
        {
            "gene_symbol": ["A", "B"],
            "nM_value": [100.0, 5000.0],
        }
    )
    targets, labels = sample_for_item(
        truth,
        {"A", "B", "C", "D", "E"},
        min_negatives=2,
        random_seed=11,
    )
    assert len(targets) == 3
    assert labels.sum() == 1
    assert "B" not in targets
    assert set(targets) <= {"A", "C", "D", "E"}
    samples = precompute_dti_samples(
        pd.DataFrame(
            {
                "treatment": ["C1", "C1"],
                "gene_symbol": ["A", "B"],
                "nM_value": [100.0, 5000.0],
            }
        ),
        {"A", "B", "C", "D", "E"},
        min_negatives=2,
        random_seed=11,
    )
    np.testing.assert_array_equal(samples["C1"][0], targets)
    np.testing.assert_array_equal(samples["C1"][1], labels)


def test_paired_bootstrap_difference_preserves_compound_pairing():
    baseline = pd.DataFrame(
        {"compound": ["C1", "C2", "C3"], "average_precision": [0.1, 0.4, 0.8]}
    )
    selected = pd.DataFrame(
        {"compound": ["C1", "C2", "C3"], "average_precision": [0.2, 0.5, 0.9]}
    )
    difference, lower, upper = bootstrap_paired_difference(
        baseline,
        selected,
        n_bootstrap=100,
    )
    np.testing.assert_allclose([difference, lower, upper], [0.1, 0.1, 0.1])


def test_dti_metric_and_precomputed_scores_agree():
    names = ["C1", "G1", "G2", "G3", "G4"]
    metadata = pd.DataFrame(
        {
            "perturbation_type": [
                "COMPOUND",
                "CRISPR",
                "CRISPR",
                "CRISPR",
                "CRISPR",
            ],
            "perturbation": names,
            "concentration": [0.1, np.nan, np.nan, np.nan, np.nan],
        }
    )
    features = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, 1.0]]
    )
    truth = pd.DataFrame(
        {
            "treatment": ["C1", "C1", "C1", "C1"],
            "gene_symbol": ["G1", "G2", "G3", "G4"],
            "nM_value": [10.0, 5000.0, 20000.0, 20000.0],
        }
    )
    scores, gene_order = precompute_dti_scores(
        features, metadata, truth, strategy="mean", similarity="cosine"
    )
    per_compound, summary = evaluate_dti(
        features,
        metadata,
        truth,
        strategy="mean",
        similarity="cosine",
        min_negatives=1,
        precomputed_scores=scores,
        precomputed_gene_names=gene_order,
    )
    assert per_compound.loc[0, "average_precision"] == 1.0
    assert per_compound.loc[0, "auc_roc"] == 1.0
    assert summary["n_compounds"] == 1
    sampled = precompute_dti_samples(
        truth,
        gene_order,
        min_negatives=1,
        random_seed=42,
    )
    precomputed_rows, _ = evaluate_dti(
        features,
        metadata,
        truth,
        strategy="mean",
        similarity="cosine",
        min_negatives=1,
        precomputed_scores=scores,
        precomputed_gene_names=gene_order,
        precomputed_samples=sampled,
    )
    pd.testing.assert_frame_equal(precomputed_rows, per_compound)


def test_absolute_cosine_treats_opposite_vectors_as_similar():
    compound = np.array([[1.0, 0.0]])
    genes = np.array([[-1.0, 0.0]])
    assert cosine_scores(compound, genes, "cosine")[0, 0] == -1.0
    assert cosine_scores(compound, genes, "abs_cosine")[0, 0] == 1.0


def test_known_target_rank_uses_active_targets_and_all_knockouts():
    ranks = rank_known_targets(
        {"C1": np.array([0.5, 0.9, 0.9, 0.3])},
        ["G1", "G2", "G3", "G4"],
        pd.DataFrame(
            {
                "treatment": ["C1", "C1", "C1", "C1"],
                "gene_symbol": ["G2", "G3", "G4", "NOT_IN_MAP"],
                "nM_value": [900.0, 1000.0, 1001.0, 100.0],
            }
        ),
        {("C1", 1.0): 2.5},
        selected_concentration=1.0,
    )
    assert ranks.to_dict(orient="records") == [
        {
            "compound": "C1",
            "n_known_targets": 2,
            "best_target": "G2",
            "best_target_rank": 1,
            "signal_magnitude": 2.5,
        }
    ]


def test_demo_compounds_include_success_failure_and_median():
    ranks = pd.DataFrame(
        {
            "compound": ["success", "failure", "median"],
            "n_known_targets": [1, 2, 1],
            "best_target_rank": [1, 10, 5],
            "signal_magnitude": [2.0, 9.0, 4.0],
        }
    )
    assert select_demo_compounds(ranks) == {
        "Success": "success",
        "Failure": "failure",
        "Median": "median",
    }


def test_gene_label_permutation_null_is_seeded_and_reports_both_groups():
    scores = np.array(
        [
            [0.9, 0.6, 0.1, 0.0],
            [0.1, 0.8, 0.4, 0.2],
            [0.3, 0.2, 0.7, 0.1],
        ]
    )
    targets = [[0], [1, 2], [2]]
    first = gene_label_permutation_null(
        scores,
        targets,
        n_permutations=25,
        random_seed=11,
    )
    second = gene_label_permutation_null(
        scores,
        targets,
        n_permutations=25,
        random_seed=11,
    )
    pd.testing.assert_frame_equal(first, second)
    assert first.columns.tolist() == [
        "iteration",
        "median_rank_all",
        "median_rank_single_target",
    ]
    summary = summarize_permutation_null(
        [1, 2, 3],
        [1, 3],
        first,
    )
    assert summary["group"].tolist() == ["all_compounds", "single_target"]
    assert summary["n_compounds"].tolist() == [3, 2]


def test_signal_concentration_strategies_use_signal_magnitude():
    features = np.array([[1.0, 0.0], [0.0, 1.0]])
    metadata = pd.DataFrame(
        {
            "perturbation": ["C1", "C1"],
            "perturbation_type": ["COMPOUND", "COMPOUND"],
            "concentration": [0.1, 1.0],
        }
    )
    magnitudes = {("C1", 0.1): 1.0, ("C1", 1.0): 3.0}
    strongest = compound_features_by_strategy(
        features,
        metadata,
        strategy="max_signal",
        signal_magnitudes=magnitudes,
    )
    weighted = compound_features_by_strategy(
        features,
        metadata,
        strategy="signal_weighted",
        signal_magnitudes=magnitudes,
    )
    np.testing.assert_array_equal(strongest["C1"], features[1])
    np.testing.assert_allclose(weighted["C1"], [0.25, 0.75])


def test_gene_gene_recall_uses_extreme_tail_of_all_pairs():
    features = np.eye(8)
    features[1] = -features[0]
    relationships = pd.DataFrame({"entity1": ["G0"], "entity2": ["G1"]})
    result = gene_gene_recall(
        features,
        [f"G{i}" for i in range(8)],
        relationships,
        thresholds=(0.05, 0.95),
    )
    assert result["n_null_pairs"] == 28
    assert result["n_relationships"] == 1
    assert result["recall"] == 1.0


def test_center_alignment_uses_only_batch_controls():
    metadata = pd.DataFrame(
        {
            "perturbation": ["EMPTY_control", "EMPTY_control", "G1", "G1"],
            "experiment_name": ["plate-a"] * 4,
        }
    )
    features = np.array([[0.0, 0.0], [2.0, 0.0], [100.0, 0.0], [101.0, 0.0]])
    aligned = align_embeddings(features, metadata, mode="center")
    changed_perturbations = features.copy()
    changed_perturbations[2:] = -10000
    aligned_after_change = align_embeddings(
        changed_perturbations, metadata, mode="center"
    )
    np.testing.assert_array_equal(aligned[:2], aligned_after_change[:2])
    np.testing.assert_allclose(aligned[2:, 0], [99.0, 100.0])


def test_treatment_normalization_matches_official_guide_rules():
    assert perturbation_label("TP53_guide_2") == "TP53"
    assert perturbation_label("EMPTY_control") == "EMPTY_control"


def test_gene_split_is_disjoint():
    train, validation, test = split_genes(
        [f"G{i}" for i in range(20)], seed=7
    )
    assert_split_disjoint(train, validation, test)


def test_saved_learned_split_manifest_is_validated_and_reused():
    plan = {
        "seed": 0,
        "gene_disjoint": {
            "train_genes": ["G1", "G2"],
            "validation_genes": ["G3", "G4"],
            "test_genes": ["G5", "G6"],
        },
        "compound_cluster": {
            "train_cluster_ids": [0],
            "validation_cluster_ids": [1],
            "test_cluster_ids": [2],
            "train_compounds": ["C1", "C2"],
            "validation_compounds": ["C3", "C4"],
            "test_compounds": ["C5", "C6"],
        },
    }
    manifest = [plan, {"split": "gene_disjoint", "seed": 0}]
    validated = validate_split_manifest(
        manifest,
        genes={f"G{i}" for i in range(1, 7)},
        compounds={f"C{i}" for i in range(1, 7)},
        seed_count=1,
    )
    assert validated[0]["compound_cluster"]["test_compounds"] == ["C5", "C6"]
    invalid = {**plan, "compound_cluster": {**plan["compound_cluster"]}}
    invalid["compound_cluster"]["test_compounds"] = ["C3", "C5"]
    with pytest.raises(AssertionError):
        validate_split_manifest(
            [invalid],
            genes={f"G{i}" for i in range(1, 7)},
            compounds={f"C{i}" for i in range(1, 7)},
            seed_count=1,
        )
    missing_gene = {**plan, "gene_disjoint": {**plan["gene_disjoint"]}}
    missing_gene["gene_disjoint"]["test_genes"] = ["G5"]
    with pytest.raises(ValueError, match="does not cover current genes"):
        validate_split_manifest(
            [missing_gene],
            genes={f"G{i}" for i in range(1, 7)},
            compounds={f"C{i}" for i in range(1, 7)},
            seed_count=1,
        )
    wrong_seed = {**plan, "seed": 1}
    with pytest.raises(ValueError, match="outside the requested range"):
        validate_split_manifest(
            [wrong_seed],
            genes={f"G{i}" for i in range(1, 7)},
            compounds={f"C{i}" for i in range(1, 7)},
            seed_count=1,
        )


def test_compound_similarity_clusters_are_held_out_as_groups():
    vectors = {
        "A": np.array([1.0, 0.0]),
        "A-copy": np.array([1.0, 0.0]),
        "B": np.array([0.0, 1.0]),
        "B-copy": np.array([0.0, 1.0]),
        "C": np.array([-1.0, 0.0]),
        "C-copy": np.array([-1.0, 0.0]),
        "D": np.array([0.0, -1.0]),
        "D-copy": np.array([0.0, -1.0]),
    }
    clusters = cluster_compounds(vectors, similarity_threshold=0.99)
    train, validation, test, train_groups, validation_groups, test_groups = (
        split_compound_clusters(clusters, seed=3, test_fraction=0.25, validation_fraction=0.25)
    )
    assert_split_disjoint(train_groups, validation_groups, test_groups)
    assert_split_disjoint(train, validation, test)
    assert clusters["A"] == clusters["A-copy"]
    assert clusters["B"] == clusters["B-copy"]


def test_two_tower_training_uses_only_training_entities():
    compounds = {
        "C1": np.array([1.0, 0.0]),
        "C2": np.array([0.0, 1.0]),
        "C3": np.array([-1.0, 0.0]),
        "C-heldout": np.array([0.0, -1.0]),
    }
    genes = {
        "G1": np.array([1.0, 0.0]),
        "G2": np.array([0.0, 1.0]),
        "G3": np.array([-1.0, 0.0]),
        "G-heldout": np.array([0.0, -1.0]),
    }
    pairs = pd.DataFrame(
        {
            "treatment": ["C1", "C2", "C3", "C-heldout"],
            "gene_symbol": ["G1", "G2", "G3", "G-heldout"],
        }
    )
    trained = train_two_tower(
        compounds,
        genes,
        pairs,
        train_compounds={"C1", "C2", "C3"},
        train_genes={"G1", "G2", "G3"},
        seed=11,
        epochs=2,
        batch_size=2,
        sampled_negatives=1,
        hidden_dim=4,
        output_dim=2,
    )
    assert trained.train_compounds == {"C1", "C2", "C3"}
    assert trained.train_genes == {"G1", "G2", "G3"}
    assert len(trained.losses) == 2
    assert np.isfinite(trained.losses).all()
