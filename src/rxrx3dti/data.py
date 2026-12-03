"""Dataset downloads and reproducible schema audits."""

from __future__ import annotations

import json
import numbers
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

DATASET_ID = "recursionpharma/rxrx3-core"
OFFICIAL_ANNOTATION_URL = (
    "https://raw.githubusercontent.com/recursionpharma/EFAAR_benchmarking/"
    "trunk/efaar_benchmarking/benchmark_annotations/compound_gene_interactions.csv"
)


def download_inputs(raw_dir: str | Path = "data/raw") -> dict[str, Path]:
    """Download only the metadata and OpenPhenom embeddings, plus official DTI labels."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    hub_paths = {
        name: Path(
            hf_hub_download(
                DATASET_ID,
                filename=name,
                repo_type="dataset",
                local_dir=raw_path,
            )
        )
        for name in ("metadata_rxrx3_core.csv", "OpenPhenom_rxrx3_core_embeddings.parquet")
    }

    annotation_path = raw_path / "compound_gene_interactions.csv"
    if not annotation_path.exists():
        from urllib.request import urlopen

        with urlopen(OFFICIAL_ANNOTATION_URL, timeout=60) as response:
            annotation_path.write_bytes(response.read())
    hub_paths["compound_gene_interactions.csv"] = annotation_path
    return hub_paths


def download_relationship_annotations(
    raw_dir: str | Path = "data/raw/benchmark_annotations",
) -> dict[str, Path]:
    """Download EFAAR's gene-pair annotation files used by the paper benchmark."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    base_url = (
        "https://raw.githubusercontent.com/recursionpharma/EFAAR_benchmarking/"
        "trunk/efaar_benchmarking/benchmark_annotations"
    )
    names = (
        "CORUM.txt",
        "CORUM_clusters.tsv",
        "HuMAP.txt",
        "Reactome.txt",
        "SIGNOR.txt",
        "StringDB.txt",
    )
    from urllib.request import urlopen

    paths = {}
    for name in names:
        destination = raw_path / name
        if not destination.exists():
            with urlopen(f"{base_url}/{name}", timeout=60) as response:
                destination.write_bytes(response.read())
        paths[name] = destination
    return paths


def _column_inventory(frame: pd.DataFrame) -> dict[str, str]:
    return {str(column): str(dtype) for column, dtype in frame.dtypes.items()}


def audit_inputs(raw_dir: str | Path = "data/raw") -> dict[str, Any]:
    """Inspect input schemas and cardinalities without reading or downloading images."""
    raw_path = Path(raw_dir)
    metadata_path = raw_path / "metadata_rxrx3_core.csv"
    embedding_path = raw_path / "OpenPhenom_rxrx3_core_embeddings.parquet"
    annotation_path = raw_path / "compound_gene_interactions.csv"
    for path in (metadata_path, embedding_path, annotation_path):
        if not path.exists():
            raise FileNotFoundError(f"Required audit input not found: {path}")

    metadata = pd.read_csv(metadata_path, low_memory=False)
    annotation = pd.read_csv(annotation_path)
    parquet_file = pq.ParquetFile(embedding_path)
    embedding_wells: set[str] = set()
    for batch in parquet_file.iter_batches(columns=["well_id"], batch_size=65536):
        embedding_wells.update(batch.column(0).to_pylist())
    embedding_schema = {
        field.name: str(field.type) for field in parquet_file.schema_arrow
    }

    def values(column: str) -> list[Any]:
        if column not in metadata:
            return []
        unique = metadata[column].drop_duplicates().tolist()
        normalized = [None if pd.isna(value) else value for value in unique]
        return sorted(
            normalized,
            key=lambda value: (
                value is None,
                0 if isinstance(value, numbers.Real) else 1,
                float(value) if isinstance(value, numbers.Real) else str(value),
            ),
        )

    audit: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "metadata_rows": int(len(metadata)),
        "metadata_columns": _column_inventory(metadata),
        "embedding_rows": int(parquet_file.metadata.num_rows),
        "embedding_unique_wells": int(len(embedding_wells)),
        "embedding_duplicate_well_rows": int(
            parquet_file.metadata.num_rows - len(embedding_wells)
        ),
        "embedding_columns": embedding_schema,
        "annotation_rows": int(len(annotation)),
        "annotation_columns": _column_inventory(annotation),
        "perturbation_types": values("perturbation_type"),
        "concentrations": values("concentration"),
        "well_type_labels": values("well_type_label"),
        "cell_types": values("cell_type"),
        "plate_values": values("plate"),
        "experiment_values": values("experiment_name"),
        "unique_gene_values": values("gene"),
        "unique_treatments": int(metadata["treatment"].nunique())
        if "treatment" in metadata
        else None,
        "experiment_count": int(metadata["experiment_name"].nunique())
        if "experiment_name" in metadata
        else None,
        "experiment_plate_count": int(
            metadata[["experiment_name", "plate"]].drop_duplicates().shape[0]
        )
        if {"experiment_name", "plate"}.issubset(metadata.columns)
        else None,
        "metadata_perturbation_type_counts": {
            str(key): int(value)
            for key, value in metadata["perturbation_type"].value_counts(dropna=False).items()
        },
        "well_type_label_counts": {
            ("<missing>" if pd.isna(key) else str(key)): int(value)
            for key, value in metadata["well_type_label"].value_counts(dropna=False).items()
        },
        "concentration_counts_by_type": {
            f"{kind}|{concentration}": int(count)
            for (kind, concentration), count in metadata.groupby(
                ["perturbation_type", "concentration"], dropna=False
            ).size().items()
        },
        "crispr_noncontrol_perturbations": int(
            metadata.loc[metadata["perturbation_type"].eq("CRISPR"), "treatment"]
            .dropna()
            .map(lambda value: value if "_control" in value else value.split("_", maxsplit=1)[0])
            .loc[lambda values: ~values.str.contains("_control", regex=False)]
            .nunique()
        ),
        "crispr_labels_including_empty_control": int(
            metadata.loc[metadata["perturbation_type"].eq("CRISPR"), "treatment"]
            .dropna()
            .map(lambda value: value if "_control" in value else value.split("_", maxsplit=1)[0])
            .nunique()
        ),
        "crispr_query_guide_gene_count": int(
            metadata.loc[
                metadata["perturbation_type"].eq("CRISPR")
                & metadata["well_type_label"].eq("Query guides"),
                "gene",
            ].nunique()
        ),
        "unique_wells": int(metadata["well_id"].nunique())
        if "well_id" in metadata
        else None,
        "annotation_measurement_types": values_from_frame(annotation, "measurement_type"),
        "annotation_databases": values_from_frame(annotation, "database"),
        "annotation_compounds": int(annotation["treatment"].nunique())
        if "treatment" in annotation
        else None,
        "annotation_targets": int(annotation["gene_symbol"].nunique())
        if "gene_symbol" in annotation
        else None,
        "annotation_unique_compound_target_pairs": int(
            annotation[["treatment", "gene_symbol"]].drop_duplicates().shape[0]
        ),
        "annotation_compound_overlap": int(
            len(
                set(annotation["treatment"])
                & set(
                    metadata.loc[
                        metadata["perturbation_type"].eq("COMPOUND"), "treatment"
                    ].dropna()
                )
            )
        ),
        "annotation_target_overlap": int(
            len(set(annotation["gene_symbol"]) & set(metadata["gene"].dropna()))
        ),
    }
    return audit


def values_from_frame(frame: pd.DataFrame, column: str) -> list[Any]:
    if column not in frame:
        return []
    return sorted(frame[column].dropna().astype(str).unique().tolist())


def write_audit(
    raw_dir: str | Path = "data/raw",
    output_path: str | Path = "results/data_audit.json",
) -> dict[str, Any]:
    """Write the machine-readable data audit and return its contents."""
    audit = audit_inputs(raw_dir)
    audit["huggingface_repository_files"] = list_dataset_files()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(audit, indent=2, default=str) + "\n", encoding="utf-8")
    return audit


def list_dataset_files() -> list[str]:
    """Return repository paths from the Hugging Face dataset repository."""
    return HfApi().list_repo_files(DATASET_ID, repo_type="dataset")
