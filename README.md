# rxrx3-dti

Zero-shot drug-target interaction (DTI) retrieval using Recursion's RxRx3-core
OpenPhenom-S/16 profiles. This repository reproduces the EFAAR reference
benchmark, tests leakage-aware pipeline variants, and evaluates a small
contrastive two-tower model under gene- and compound-cold splits.

## Motivation

If a compound perturbs cells in a way that resembles knockout of one of its
known targets, its embedding may retrieve that gene's knockout profile. This
project tests that hypothesis against the published RxRx3-core benchmark and
asks whether careful alignment, concentration selection, or a learned metric
helps retrieval. It uses precomputed well-level embeddings only; no microscopy
images are downloaded.

## Dataset and provenance

The public [RxRx3-core Hugging Face dataset](https://huggingface.co/datasets/recursionpharma/rxrx3-core)
provides HUVEC metadata and 384-dimensional OpenPhenom-S/16 embeddings. The
audited release contains 222,601 metadata/embedding rows, 735 non-control
CRISPR labels plus `EMPTY_control`, 1,674 query compounds, 180 experiments, and
eight official compound doses (0.0025–10 µM). The benchmark annotations are
from the official [EFAAR benchmarking repository](https://github.com/recursionpharma/EFAAR_benchmarking):
the Hugging Face repository itself does not include compound-target labels.
Only 779 compounds have annotation rows, and the benchmark filtering leaves
484 compounds in the selected Phase 2 comparison. Schema, control handling,
and release discrepancies are documented in [docs/data_notes.md](docs/data_notes.md).

Primary citation: Kraus et al., [“RxRx3-core: Benchmarking drug-target
interactions in High-Content Microscopy”](https://arxiv.org/abs/2503.20158),
arXiv:2503.20158. The implementation and definitions are based on the official
[EFAAR benchmark code](https://github.com/recursionpharma/EFAAR_benchmarking).

## Method

The reference DTI pipeline uses control-fitted PCA-CS alignment, absolute
cosine similarity, and maximum score over official concentrations. DTI
evaluation follows EFAAR's active cutoff (≤1,000 nM), ineligible band
(1,000–10,000 nM], and sampled-negative protocol; the reported DTI score is
macro mean per-compound average precision (AP). The gene-gene evaluation
reports the five relationship sources in the official code defaults.

The 120 Phase 2 configurations vary control-only alignment, concentration
aggregation, and cosine handling. The top configuration uses PCA-CS, the
single 1.0 µM concentration, and cosine. It is selected from the same
benchmark used to report its score, so its intervals do not adjust for
configuration selection. Comparisons in the analysis are matched to the
same evaluated compounds and negative-sampling seed.

The Phase 3 model uses two small MLP towers trained with InfoNCE. Genes are
held out as complete groups in one evaluation; in the separate compound
evaluation, highly similar compound profiles (cosine ≥0.98) are clustered and
whole clusters are held out. Feature scalers are fitted only on training
entities; validation groups select the pipeline and test groups are reserved
for evaluation. Random and popularity baselines are included.

## Results

### Reference reproduction

| Evaluation | Result |
|---|---:|
| RxRx3-core reference DTI AP (100 seeds) | 0.2744 (SD 0.0165; 95% CI for seed mean 0.2711–0.2776) |
| Paper reference | 0.277 ± 0.016 (published spread, not a CI) |
| Random DTI AP (100 seeds) | 0.2212 (SD 0.0061) |

The reproduced mean is 0.0026 below the paper's point estimate and within two
published spreads. Exact identity is not claimed; possible release and
evaluation-sampling differences are noted in
[results/baseline_reproduction.md](results/baseline_reproduction.md).

### Ablations and matched baseline comparison

The best of 120 configurations has AP **0.2647** (95% compound-bootstrap CI
0.2445–0.2855; 484 compounds). Against the seed-42 reference on the same
compounds, the paired mean AP difference is **+0.0177** (95% paired
compound-bootstrap CI **−0.0013 to +0.0379**). This interval includes zero:
the ablations do not establish an improvement over the reference. The best
configuration's AP interval is also unadjusted for choosing the maximum among
120 settings.

![Reference and selected pipeline comparison](figures/baseline_vs_best.png)

![Phase 2 ablation heatmap](figures/ablation_heatmap.png)

### Cold-start metric learning

Values below are five-seed mean AP ± SD. The paired comparison intervals are
over seeds and use identical held-out subsets for the two methods.

| Split | Two-tower | Best Phase 2 | Popularity | Paired two-tower − Phase 2, 95% CI |
|---|---:|---:|---:|---:|
| Compound-cluster disjoint | 0.3041 ± 0.0117 | 0.2626 ± 0.0138 | 0.3638 ± 0.0525 | +0.0414 [ +0.0120, +0.0708 ] |
| Gene disjoint | 0.2071 ± 0.0209 | 0.2192 ± 0.0184 | 0.0645 ± 0.0036 | −0.0121 [ −0.0543, +0.0302 ] |

The learned metric beats Phase 2 on the compound-cluster test, but popularity
is higher there. On gene-disjoint retrieval, the model does not show a clear
gain over Phase 2. Random AP is 0.2266 on the compound-cluster split and
0.1799 on the gene-disjoint split.

![Cold-start comparisons](figures/learned_metric_cold_start.png)

### Analysis

Across 484 evaluated compounds, maximum signal magnitude has a modest positive
rank association with AP (Spearman ρ=0.130, p=0.0041). Annotated target count
has a stronger positive association (ρ=0.306, p=6.4×10⁻¹²); neither
association implies causation. The top-20 success and failure tables are
provided in [results/top_20_successes.csv](results/top_20_successes.csv) and
[results/top_20_failures.csv](results/top_20_failures.csv). The official target
annotation has no target-class field, so no class breakdown is reported.

![Signal magnitude and retrieval success](figures/signal_magnitude_vs_success.png)

![Retrieval by concentration](figures/concentration_vs_retrieval.png)

![UMAP of control, gene, and compound profiles](figures/umap_profiles.png)

## What worked / what did not

- The reference pipeline reproduces the paper's DTI AP closely.
- Control-only PCA-CS and dose-specific evaluation provide a modular,
  reproducible ablation framework; the chosen configuration does not show a
  statistically clear gain over a matched reference comparison.
- Two-tower learning improves over Phase 2 for unseen compound clusters in
  these splits, but a popularity ranker performs better on that split.
- The learned model does not improve the gene-disjoint result.
- Signal strength alone is a weak predictor of retrieval; broader target
  annotation correlates more strongly, but annotation coverage and quality
  limit interpretation.

## Limitations

The assay contains one cell type (HUVEC), and phenotype similarity is not
evidence of a direct mechanism. Compound-target annotations are incomplete
and noisy, with only 779 annotated compounds and no target-class metadata.
The benchmark itself samples negatives, and the maximum Phase 2 configuration
was selected from 120 variants without selection-adjusted intervals. Cold-start
estimates use five seeds and remain limited by the number and distribution of
held-out groups. UMAP is a visualization, not a validation metric.

`scripts/run_analysis.py` also writes
[compound_retrieval_ranks.csv](results/compound_retrieval_ranks.csv). It ranks
each compound's best active annotated target against every non-control CRISPR
knockout; ties share the best (competition) rank. Signal magnitude is measured
at the selected 1.0 µM dose under the best pipeline. The Streamlit app defaults
to the best-ranked compound with exactly one active target, and its “Demo
picks” selector offers a success, worst-rank failure, and median-rank example.

## Reproduction

Python 3.10+ is required. From the repository root, install the pinned project
dependencies and run:

```powershell
python -m pip install -e . -r requirements.txt
python scripts/download_data.py
python scripts/audit_data.py
python -m pytest -q
python scripts/run_baseline.py --seeds 100
python scripts/run_ablations.py
python scripts/run_learned.py
python scripts/run_analysis.py
python scripts/run_validation.py
python -m streamlit run app/app.py
```

The data download fetches metadata, embeddings, and annotations, not image
shards. `make all` runs the automated test and full pipeline targets on systems
with GNU Make. Generated figures and tables are written to `figures/` and
`results/`; raw and processed data are locally cached and git-ignored.
The validation script writes tie diagnostics, a 1,000-permutation null,
proteasome comparisons, signal-bin summaries, and four validation figures to
`results/validation/`.
Per-phase design decisions are in [docs/decisions.md](docs/decisions.md).

## References

- Kraus et al., *RxRx3-core: Benchmarking drug-target interactions in
  High-Content Microscopy*, arXiv:2503.20158.
- Recursion, [EFAAR benchmarking repository](https://github.com/recursionpharma/EFAAR_benchmarking).
- [RxRx3-core on Hugging Face](https://huggingface.co/datasets/recursionpharma/rxrx3-core).
