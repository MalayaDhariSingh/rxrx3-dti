# What do cell phenotypes say about drug targets?

## The retrieval question

High-content microscopy measures cellular responses to perturbations. A
genetic knockout and a small molecule provide different ways to perturb a
cell. This project tests whether an embedding of a compound-treated well
places an annotated active target's knockout profile near the top of a
similarity ranking. The task is retrieval, not proof of a molecular
mechanism.

The analysis uses precomputed 384-dimensional OpenPhenom-S/16 embeddings
from Recursion's public RxRx3-core release. The audited metadata has 222,601
rows, 735 non-control CRISPR labels, and 1,674 query compounds. All profiles
are from HUVEC cells. Compound-target labels come from the EFAAR benchmark
annotations rather than the Hugging Face dataset repository; 484 compounds
enter the selected Phase 2 comparison. Dataset schema and release details
are in [data_notes.md](data_notes.md).

The benchmark uses control-fitted PCA-CS alignment, the official EFAAR
activity thresholds and sampled-negative protocol, and macro average
precision (AP). The Phase 2 search evaluated 120 alignment, concentration,
and similarity configurations. The selected setting is PCA-CS, single
1.0 µM concentration, and cosine similarity. Cold-start evaluation uses a
two-tower InfoNCE model with complete gene holdouts and compound-similarity
clusters held out as groups.

## Findings

### 1. Baseline reproduction

| Evaluation | Mean AP | SD | 95% confidence interval |
|---|---:|---:|---:|
| RxRx3-core reference, 100 seeds | 0.274366 | 0.016543 | [0.271084, 0.277648] |
| Matched random, 100 seeds | 0.221210 | 0.006111 | [0.219998, 0.222423] |
| Paper reference | 0.277 | 0.016 published spread | Not reported as a CI |

The reproduced mean differs from the paper's point estimate by **−0.002634**.
The paper's ±0.016 is a reported spread, not a confidence interval. The
reference run is close numerically, but exact identity is not claimed because
the paper does not isolate release and sampling differences. The full
reproduction notes and official gene-gene recall results are in
[baseline_reproduction.md](../results/baseline_reproduction.md).

### 2. Ablations: no statistically clear advantage

The selected configuration, the highest-AP member of 120 settings, has mean
AP **0.264714** (95% compound-bootstrap CI **[0.244505, 0.285460]**; 484
compounds). On the same compounds, the seed-42 reference AP is **0.246969**
(95% compound-bootstrap CI **[0.228279, 0.265932]**). The paired
selected-minus-reference difference is **+0.017744** (95% paired
compound-bootstrap CI **[−0.001342, 0.037921]**). Since the paired interval
includes zero, these ablations do not establish a reliable difference. The
intervals are not adjusted for selecting the maximum configuration.

![Matched reference and selected pipeline AP](../figures/baseline_vs_best.png)

![Phase 2 ablation heatmap](../figures/ablation_heatmap.png)

The complete 120-row table is
[ablation_table.csv](../results/ablation_table.csv).

### 3. Learned model versus popularity

The table gives five-seed mean AP, standard deviation, and the 95% t interval
for the seed mean.

| Split | Method | Mean AP ± SD | 95% CI |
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

The paired two-tower-minus-Phase-2 difference is **+0.041418** (95% CI
**[0.011992, 0.070845]**) on the compound-cluster split and **−0.012059**
(95% CI **[−0.054318, 0.030200]**) on the gene-disjoint split. Popularity
has the highest mean AP on the compound-cluster split. These results are
split-specific and do not establish general model superiority. See
[learned_metric_summary.csv](../results/learned_metric_summary.csv) and
[learned_metric_report.json](../results/learned_metric_report.json) for the
generated values and paired intervals.

![Cold-start AP over five seeds](../figures/learned_metric_cold_start.png)

### 4. Tail metrics versus a permutation null

For each of 1,000 replicates (seed 42), a shared permutation shuffles gene
labels over the knockout set while preserving every compound's active-target
count. There are 735 non-control knockouts; rank ≤37 is the top-5% cutoff.
Null intervals are the empirical 2.5th–97.5th percentiles of the simulated
fractions.

| Group | n | Rank cutoff | Observed fraction | Null mean | Null 95% interval |
|---|---:|---:|---:|---:|---:|
| All compounds | 484 | ≤10 | 0.086777 | 0.037531 | [0.020661, 0.057851] |
| All compounds | 484 | ≤37 | 0.163223 | 0.128128 | [0.097107, 0.159143] |
| Single-target | 203 | ≤10 | 0.073892 | 0.013640 | [0.000000, 0.034483] |
| Single-target | 203 | ≤37 | 0.093596 | 0.050360 | [0.024631, 0.083744] |

![Tail retrieval rates and permutation null](../results/validation_v2/figures/tail_metrics.png)

### 5. Proteasome retrieval against random gene sets

For each inhibitor, the observed statistic is its best rank among the 12
PSM* knockouts. Each null replicate samples a shared set of 12 non-PSM
knockouts without replacement. The interval is the empirical 2.5th–97.5th
percentile of the best ranks; the final column is the fraction of random sets
with an equal-or-better (lower) rank.

| Compound | Observed best PSM* rank | Random-set null mean | Null 95% interval | Equal-or-better fraction |
|---|---:|---:|---:|---:|
| MLN2238 | 216 | 57.173 | [2.000, 211.025] | 0.978 |
| MLN9708 | 256 | 56.983 | [2.000, 203.075] | 0.992 |
| Carfilzomib | 174 | 57.043 | [2.000, 193.025] | 0.962 |
| Bortezomib | 164 | 57.060 | [2.000, 203.025] | 0.955 |

Random non-PSM sets commonly achieve an equal-or-better rank for all four
compounds. The PSM* set is not unusually well retrieved under this comparison.

![Proteasome ranks versus random-set null](../results/validation_v2/figures/proteasome_random_set_null.png)

## Signal and other exploratory analyses

Best-target knockout signal quartiles have observed median ranks of **256,
190, 163, and 98** from Q1 through Q4. Under a signal-matched label
permutation, the high-minus-low contrast is **−158**, compared with null mean
**−101.392** (95% null interval **[−173.525, −30.000]**; one-sided empirical
p=**0.0609**). The observed medians decrease monotonically, but the
pre-specified criterion for a trend beyond the signal-matched null is not
met. The 4×3 target-signal by compound-signal grid is in
[signal_matched_compound_signal_grid.csv](../results/validation_v2/signal_matched_compound_signal_grid.csv).

![Signal-matched target and compound signal analysis](../results/validation_v2/figures/signal_matched_bins.png)

Across 484 compounds, maximum signal magnitude has Spearman ρ=**0.130287**
(p=**0.004090**) with AP; active annotated target count has ρ=**0.305575**
(p=**6.4078×10⁻¹²**). These are associations, not causal effects. The
annotation provides no target-class field, so no class breakdown is
available. Top-ranked and lowest-ranked compound lists are
[top_20_successes.csv](../results/top_20_successes.csv) and
[top_20_failures.csv](../results/top_20_failures.csv).

![Signal magnitude versus retrieval](../figures/signal_magnitude_vs_success.png)

![Dose-specific retrieval](../figures/concentration_vs_retrieval.png)

![UMAP of controls, gene profiles, and compound profiles](../figures/umap_profiles.png)

## Limitations

- The dataset contains HUVEC cells only; transfer to other cell types has not
  been evaluated.
- Compound-target annotations are incomplete and potentially noisy. The
  annotation covers 779 compounds and contains no target-class metadata.
- Ablations and validation analyses are exploratory and are not corrected for
  multiple comparisons. In particular, the best of 120 Phase 2 configurations
  is selected without a selection-adjusted interval.
- Learned cold-start estimates use five seeds and have limited precision.
  Baseline reproduction uses 100 negative-sampling seeds.
- Retrieval and phenotype similarity do not establish causality or a direct
  molecular mechanism.
- UMAP is descriptive visualization, not a validation metric.

## Reproduction

From the repository root, run `bash scripts/run_all.sh` (Git Bash on Windows).
The script installs dependencies, downloads metadata, embeddings, and
annotations without image shards, runs tests, and regenerates the baseline,
ablations, learned evaluation, analysis, and both validation result folders.
The Streamlit app reads the generated caches and results; it is started
separately with `python -m streamlit run app/app.py`.

## References

- Kraus et al., *RxRx3-core: Benchmarking drug-target interactions in
  High-Content Microscopy*, arXiv:2503.20158.
- Recursion, [EFAAR benchmarking repository](https://github.com/recursionpharma/EFAAR_benchmarking).
- [RxRx3-core on Hugging Face](https://huggingface.co/datasets/recursionpharma/rxrx3-core).
