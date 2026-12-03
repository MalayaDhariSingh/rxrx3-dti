# RxRx3-core data audit

The inputs were inventoried with
`HfApi().list_repo_files("recursionpharma/rxrx3-core", repo_type="dataset")`.
The Hugging Face repository contains `metadata_rxrx3_core.csv`,
`OpenPhenom_rxrx3_core_embeddings.parquet`, alternative feature/embedding
parquets, the dataset README/license, and 35 `data/train-*.parquet` image
shards. **No image shards were downloaded.** The repo inventory has no
compound-target annotation. We use `compound_gene_interactions.csv` from the
official EFAAR benchmarking repository. The gene-gene relationship annotation
files used by EFAAR are downloaded separately from that repository.

## Files and schemas

| Input | Observed shape | Schema |
|---|---:|---|
| `metadata_rxrx3_core.csv` | 222,601 rows, 11 columns | `well_id` (string), `experiment_name` (string), `plate` (int), `address` (string), `gene` (nullable string), `treatment` (string), `SMILES` (nullable string), `concentration` (float, µM), `perturbation_type` (string), `cell_type` (string), `well_type_label` (nullable string) |
| `OpenPhenom_rxrx3_core_embeddings.parquet` | 222,601 rows, 385 columns | `well_id` plus `feature_0` through `feature_383` (384 float features) |
| EFAAR `compound_gene_interactions.csv` | 2,921 rows, 5 columns | `gene_symbol`, `nM_value` (nM), `measurement_type`, `database`, `treatment` |

Both metadata and embeddings have 222,601 distinct wells and align one-to-one
in the downloaded files. Thus the official notebook's per-`well_id` mean is
kept in the implementation but is a no-op on this specific precomputed parquet.
The parquet is already at well level; no image inference or image downloads are
needed.

## Observed dataset counts and labels

- Every row is `HUVEC`. There are 126,900 `CRISPR` rows and 95,701 `COMPOUND`
  rows.
- There are 180 `experiment_name` values and 1,744 unique
  (`experiment_name`, `plate`) combinations. `plate` alone ranges from 1 to 48
  and repeats across experiments. As in the official RxRx3-core notebook,
  `experiment_name` is the reference alignment batch; plate-specific ablations
  use the experiment/plate pair to avoid joining unrelated plates.
- 735 distinct non-control CRISPR treatment labels are present, plus the
  `EMPTY_control` label (736 labels including that control). The `Query guides`
  label covers 734 distinct values in `gene`; CRISPR positive controls and
  other control categories account for the difference between that subset and
  all CRISPR treatments. This resolves the nominal 735-versus-736 discrepancy:
  counts depend on whether the empty control is included. We retain all CRISPR
  profiles for the official gene benchmark, including its control profile;
  DTI target candidates are restricted to annotation genes.
- `well_type_label` counts are: Query guides 76,629; Query Compounds + Intron
  control 56,700; missing 35,546; CRISPR Gene Positive Controls 23,507; Intron
  controls 11,883; Control Compounds + Intron control 9,589; Exon controls
  8,747. Dataset documentation describes the labels as guide query wells,
  exon/intron controls, compound query wells, positive-control CRISPR guides,
  and control compounds, respectively. `EMPTY_control` is the non-targeting
  CRISPR control key used by the official PCA-CS aligner.
- There are 1,674 query compounds and two additional control compounds in the
  metadata. All 779 annotated compound names and all 351 annotated target
  symbols overlap the assay metadata. The 2,921 annotation rows are unique
  compound-target pairs. No target class field is present in this annotation.

## Concentrations and control handling

The eight official query concentrations (µM) are `0.0025`, `0.01`, `0.025`,
`0.1`, `0.25`, `1.0`, `2.5`, and `10.0`. The metadata also has four additional
concentration values (`0.002`, `0.026`, `0.26`, `2.6`), each represented by
four compound rows labeled `Query Compounds + Intron control`. These off-grid
query records are not additional concentrations in the official benchmark; we follow the notebook's
explicit `COMPOUND_CONCENTRATIONS` filter for the baseline and main ablations.
There are also 32,296 compound rows with missing concentration; these are not
queried concentration profiles.

The official notebook's control key is `EMPTY_control`. It uses this key to
fit PCA on control wells and scales each `experiment_name` batch using only
its controls. It removes compound perturbations whose normalized perturbation
name contains `_control` after alignment. In the released metadata, additional
control design is exposed by `well_type_label`; the two named control compounds
are separate compounds and are not silently reclassified as empty controls.

## Annotation semantics and known limitations

The target table has one row per compound/target with a reported binding or
activity value in nM and source/measurement descriptors. The official EFAAR
implementation uses `nM_value <= 1,000` as active, values in `(1,000, 10,000]`
as ineligible, and samples at least 20 negatives (or twice the active count)
from remaining annotated targets. It evaluates absolute cosine, with maximum
score across concentrations for the reference DTI result. The table contains
only 779 of 1,674 query compounds and has no target-class labels. Its compound
names originate from multiple literature/database sources; annotation noise
and incomplete target coverage are therefore expected.

The publication reports 736 genetic knockouts, while the Hugging Face README
states 735 unblinded genes. The observed metadata supports 735 distinct
non-control CRISPR labels and one additional `EMPTY_control`; the 734 query
guide labels are a subset, not the full map's CRISPR profile count. Reported
benchmark counts in this project will state the precise inclusion rule.
