# rxrx3-dti

Zero-shot drug-target interaction (DTI) retrieval using Recursion's RxRx3-core
OpenPhenom-S/16 profiles. This repository reproduces the EFAAR reference
benchmark, tests leakage-aware pipeline variants, and evaluates a small
contrastive two-tower model under gene- and compound-cold splits.

## Motivation

If a compound perturbs cells in a way that resembles knockout of one of its
known targets, its embedding may retrieve that gene's knockout profile. This
project tests that hypothesis against the published RxRx3-core benchmark and
assesses careful alignment, concentration selection, and a learned metric for
retrieval. It uses precomputed well-level embeddings only; no microscopy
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

## Findings

The following values are read from the generated result files. AP confidence
intervals are identified by their resampling unit; a permutation-null interval
describes the null distribution, not uncertainty in the observed fraction.

### 1. Baseline reproduction

| Result | Macro mean AP | SD | 95% CI |
|---|---:|---:|---:|
| RxRx3-core reference, 100 seeds | 0.274366 | 0.016543 | [0.271084, 0.277648] |
| Matched random, 100 seeds | 0.221210 | 0.006111 | [0.219998, 0.222423] |
| Paper reference | 0.277 | 0.016 published spread | Not reported as a CI |

The reproduced reference mean is 0.002634 below the paper's reference mean.
The paper's ±0.016 is a reported spread, not a confidence interval. Details
and gene-gene recall values are in
[baseline_reproduction.md](results/baseline_reproduction.md).

### 2. Ablations: no statistically clear advantage over the reference

Among 120 configurations, the selected PCA-CS / single 1.0 µM / cosine
configuration has mean AP **0.264714** (95% compound-bootstrap CI
**[0.244505, 0.285460]**, 484 compounds). On the same compounds, the seed-42
reference has AP **0.246969** (95% compound-bootstrap CI
**[0.228279, 0.265932]**). The paired difference (selected minus reference) is
**+0.017744** (95% paired compound-bootstrap CI **[−0.001342, 0.037921]**).
Because this interval includes zero, the ablation does not establish a
reliable advantage. Intervals do not adjust for selecting the maximum among
120 configurations.

![Reference and selected pipeline comparison](figures/baseline_vs_best.png)

![Phase 2 ablation heatmap](figures/ablation_heatmap.png)

### 3. Learned model versus popularity

AP means, SDs, and 95% t intervals below summarize five seeds. The paired
two-tower-minus-Phase-2 interval is also a t interval over the five paired
seed results.

| Split | Method | Mean AP ± SD | 95% CI for seed mean |
|---|---|---:|---:|
| Compound-cluster | Two-tower | 0.304061 ± 0.011691 | [0.289545, 0.318577] |
| Compound-cluster | Popularity | 0.363753 ± 0.052509 | [0.298555, 0.428951] |
| Compound-cluster | Best Phase 2 | 0.262643 ± 0.013805 | [0.245502, 0.279784] |
| Compound-cluster | Random | 0.226610 ± 0.015698 | [0.207119, 0.246101] |
| Gene-disjoint | Two-tower | 0.207138 ± 0.020853 | [0.181246, 0.233030] |
| Gene-disjoint | Popularity | 0.064549 ± 0.003563 | [0.060125, 0.068973] |
| Gene-disjoint | Best Phase 2 | 0.219196 ± 0.018405 | [0.196344, 0.242049] |
| Gene-disjoint | Random | 0.179909 ± 0.011749 | [0.165321, 0.194496] |

The checked-in `results/learned_metric_splits.json` records the compound-cluster
and gene partitions for all five seeds. The runner validates coverage and
disjointness, then reuses those partitions so small floating-point changes do
not reshuffle compounds near the clustering threshold.

The compound-cluster paired difference versus Phase 2 is **+0.041418**
(95% CI **[0.011992, 0.070845]**); popularity has the highest mean AP on
that split. The gene-disjoint paired difference is **−0.012059** (95% CI
**[−0.054318, 0.030200]**). These split-specific results do not establish a
general improvement over the reference pipeline. Source values are in
[learned_metric_summary.csv](results/learned_metric_summary.csv) and
[learned_metric_report.json](results/learned_metric_report.json).

![Cold-start comparisons](figures/learned_metric_cold_start.png)

### 4. Tail metrics versus the permutation null

The global null uses 1,000 shared gene-label permutations (seed 42), preserving
each compound's number of active targets. There are 735 non-control knockouts;
rank ≤37 is the top 5% cutoff.

| Group | n | Cutoff | Observed fraction | Null mean | Null 95% interval |
|---|---:|---:|---:|---:|---:|
| All compounds | 484 | ≤10 | 0.086777 | 0.037531 | [0.020661, 0.057851] |
| All compounds | 484 | ≤37 | 0.163223 | 0.128128 | [0.097107, 0.159143] |
| Single-target | 203 | ≤10 | 0.073892 | 0.013640 | [0.000000, 0.034483] |
| Single-target | 203 | ≤37 | 0.093596 | 0.050360 | [0.024631, 0.083744] |

![Tail metrics versus permutation null](results/validation_v2/figures/tail_metrics.png)

### 5. Proteasome retrieval failure against random sets

Each observed value is the best rank among 12 PSM* knockouts. Each of 1,000
null replicates samples a shared set of 12 non-PSM knockouts without
replacement. Lower rank is better; the empirical tail probability is the
fraction of random sets with an equal-or-better rank.

| Compound | Observed best PSM* rank | Random-set null mean | Null 95% interval | Empirical probability |
|---|---:|---:|---:|---:|
| MLN2238 | 216 | 57.173 | [2.000, 211.025] | 0.978 |
| MLN9708 | 256 | 56.983 | [2.000, 203.075] | 0.992 |
| Carfilzomib | 174 | 57.043 | [2.000, 193.025] | 0.962 |
| Bortezomib | 164 | 57.060 | [2.000, 203.025] | 0.955 |

For all four compounds, random non-PSM sets commonly attain an equal-or-better
rank; the PSM* set is not unusually well retrieved by this test.

![Proteasome ranks versus random-set null](results/validation_v2/figures/proteasome_random_set_null.png)

### Additional analysis

In the signal-matched analysis, median rank decreases from 256 in target-signal
quartile Q1 to 98 in Q4. The observed high-minus-low contrast is **−158**;
the within-signal-bin null mean is **−101.392** (95% interval
**[−173.525, −30.000]**, one-sided empirical p=**0.0609**). The monotone
descriptive trend does not pass the pre-specified test for an improvement
beyond that null. Results also stratified by compound signal are in
[signal_matched_compound_signal_grid.csv](results/validation_v2/signal_matched_compound_signal_grid.csv).

![Signal-matched target and compound signal strata](results/validation_v2/figures/signal_matched_bins.png)

For 484 compounds, maximum signal magnitude has Spearman ρ=**0.130287**
(p=**0.004090**) with AP; active annotated target count has ρ=**0.305575**
(p=**6.4078×10⁻¹²**). These associations are descriptive, not causal. The
top-20 success/failure tables are
[top_20_successes.csv](results/top_20_successes.csv) and
[top_20_failures.csv](results/top_20_failures.csv). The official annotation
has no target-class field, so no class breakdown is reported.

![Signal magnitude and retrieval success](figures/signal_magnitude_vs_success.png)

![Retrieval by concentration](figures/concentration_vs_retrieval.png)

![UMAP of control, gene, and compound profiles](figures/umap_profiles.png)

`scripts/run_analysis.py` writes
[compound_retrieval_ranks.csv](results/compound_retrieval_ranks.csv), ranking
each compound's best active annotated target among all non-control CRISPR
knockouts. Ties use competition rank. The Streamlit app defaults to the
best-retrieved compound with one active target and offers labeled success,
failure, and median demo picks.

## Limitations

- The dataset contains HUVEC cells only; results do not establish transfer to
  other cell types.
- Compound-target annotations are incomplete and potentially noisy. The
  official annotation includes 779 compounds and has no target-class field.
- Ablations and retrieval validations are exploratory and not corrected for
  multiple comparisons. In particular, the best of 120 Phase 2 configurations
  is selected without a selection-adjusted interval.
- Cold-start learned-model results use five seeds; their intervals are
  correspondingly uncertain. The reference reproduction uses 100 seeds.
- Phenotypic similarity and retrieval are not causal evidence of direct
  molecular interaction.
- UMAP is descriptive visualization, not a validation metric.

## Reproduction

Python 3.10+ is required. From a clean checkout, run the complete workflow
with Bash (Git Bash on Windows):

```bash
bash scripts/run_all.sh
```

The script installs dependencies, downloads metadata, embeddings, and
annotations (not image shards), runs tests and all benchmark/analysis stages,
including both validation runners. Generated figures and tables are written
to `figures/` and `results/`; raw and processed data are locally cached and
git-ignored. To run the demo separately after the workflow:

```bash
python -m streamlit run app/app.py
```

Per-phase design decisions are in [docs/decisions.md](docs/decisions.md).

## References

- Kraus et al., *RxRx3-core: Benchmarking drug-target interactions in
  High-Content Microscopy*, arXiv:2503.20158.
- Recursion, [EFAAR benchmarking repository](https://github.com/recursionpharma/EFAAR_benchmarking).
- [RxRx3-core on Hugging Face](https://huggingface.co/datasets/recursionpharma/rxrx3-core).
