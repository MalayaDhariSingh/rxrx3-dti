# When does a cell phenotype point back to a drug target?

## The retrieval question

High-content microscopy measures how cells look after a perturbation. A
genetic knockout gives one way to perturb a cell; a small molecule gives
another. If a compound inhibits a gene product, perhaps its cellular
phenotype will resemble the phenotype of knocking that gene out. This project
tests that idea as a retrieval problem: given a compound profile, rank
candidate gene-knockout profiles and ask where the compound's known targets
appear.

The experiment is intentionally based on precomputed OpenPhenom-S/16
embeddings rather than images. This makes the benchmark practical to rerun
while preserving the core question about phenotype representations. All
observations come from the HUVEC cell type in RxRx3-core, so a successful
retrieval is evidence about this assay and representation—not proof of a
causal mechanism or a guarantee of transfer to another cell type.

## Building a trustworthy reference

The public RxRx3-core release provides 222,601 metadata rows matched one to
one with 384-dimensional well-level embeddings. There are 180 experiments,
1,744 experiment/plate combinations, 735 non-control CRISPR labels plus the
`EMPTY_control` control, and 1,674 query compounds. Eight concentrations are
part of the benchmark grid, from 0.0025 to 10 µM. Four additional off-grid
values appear in a small number of metadata rows; they are excluded from the
official dose evaluation.

The dataset repository does not contain compound-target labels. We therefore
use the annotation distributed with Recursion's EFAAR benchmark code. It
contains 2,921 unique compound-target pairs, spanning 779 compounds and 351
target symbols, with binding/activity values in nanomolar units. Under the
official filtering and sampled-negative rules, 484 compounds participate in
the selected Phase 2 evaluation.

The reference DTI pipeline follows the official PCA-CS alignment, using
`EMPTY_control` profiles to fit the shared PCA and per-experiment control
statistics. DTI scores use absolute cosine similarity and take the maximum
score across concentrations. An annotation is active at or below 1,000 nM;
the interval above 1,000 through 10,000 nM is ineligible; remaining targets
form the sampled negatives. Average precision and ROC AUC are calculated per
compound, then macro-averaged. The gene-gene benchmark follows the official
code defaults for CORUM, HuMAP, Reactome, SIGNOR, and StringDB.

With 100 negative-sampling seeds, reference DTI AP is **0.2744 ± 0.0165 SD**;
the 95% t interval for the seed mean is **0.2711–0.2776**. The paper reports
**0.277 ± 0.016**. This close match supports the implementation, but it does
not show that every release or sampling detail is identical. The full
reproduction notes and gene-gene values are in
[baseline_reproduction.md](../results/baseline_reproduction.md).

## What changes the ranking?

The ablation evaluates 120 combinations of alignment, concentration
aggregation, and similarity. Alignment statistics are control-only: no target
labels enter PCA-CS, centering, scaling, or whitening. The highest-AP
configuration uses PCA-CS, the single 1.0 µM dose, and cosine similarity. Its
mean AP is **0.2647**, with a 95% compound-bootstrap interval of
**0.2445–0.2855**.

That result should not be read as a demonstrated improvement. The selected
configuration is the winner among 120 alternatives, and its reported
compound-bootstrap interval does not correct for that selection. More
importantly, the matched seed-42 comparison uses the same 484 compounds for
the reference and selected pipeline. The reference scores **0.2470**
(95% compound-bootstrap interval **0.2283–0.2659**), while the selected
pipeline scores **0.2647** (**0.2441–0.2855**). The paired difference is
**+0.0177**, with a 95% interval of **−0.0013 to +0.0379**. Since the paired
interval includes zero, this comparison does not establish a reliable gain.

![Matched reference and selected pipeline AP](../figures/baseline_vs_best.png)

The dose analysis and ablation heatmap expose how sensitive retrieval is to
pipeline choices. A single dose can be competitive with max-over-dose
aggregation; there is no one concentration strategy that should be treated as
universally optimal. The complete configuration table is in
[ablation_table.csv](../results/ablation_table.csv).

![Ablation heatmap](../figures/ablation_heatmap.png)

## A small learned metric, tested cold

The learned model has separate two-layer MLP towers for compound and gene
profiles. Both map to a shared normalized embedding space and are trained with
InfoNCE over known compound-target pairs, using in-batch and sampled
negatives. The model is deliberately small for CPU execution.

Two kinds of cold-start evaluation ask different questions. In the
gene-disjoint split, entire genes are held out. In the compound split,
compound mean-dose vectors are clustered by cosine similarity, and whole
clusters are held out at threshold 0.98 to reduce the chance that close
analogs straddle train and test. Both splits are checked programmatically for
disjointness. Feature scalers use training entities only; validation groups
select settings; test groups are reserved for measurement.

Over five seeds, the two-tower model reaches AP **0.3041 ± 0.0117 SD** on the
compound-cluster split, compared with **0.2626 ± 0.0138** for the selected
Phase 2 pipeline. The paired gain is **+0.0414**, with a 95% interval of
**+0.0120 to +0.0708**. But the popularity baseline reaches **0.3638 ±
0.0525**, so metric learning is not the strongest method on this evaluation.

For gene-disjoint retrieval, the model scores **0.2071 ± 0.0209**, compared
with **0.2192 ± 0.0184** for Phase 2. The paired difference is **−0.0121**
(95% interval **−0.0543 to +0.0302**): there is no evidence of an improvement.
Random baselines score 0.2266 on the compound-cluster split and 0.1799 on the
gene-disjoint split. These results suggest that the learned representation
generalizes better to held-out compound clusters than the no-learning
alternative in this setup, but does not solve unseen-gene retrieval.

![Cold-start AP over five seeds](../figures/learned_metric_cold_start.png)

## Signal, annotation breadth, and examples

The best Phase 2 compound summary relates AP to signal magnitude, defined as
Euclidean distance from the aligned `EMPTY_control` centroid at the dose with
the strongest measured signal. Across 484 compounds, the association with AP
is positive but modest (Spearman **ρ=0.130**, **p=0.0041**). The number of
annotated targets per compound has a stronger positive association
(Spearman **ρ=0.306**, **p=6.4×10⁻¹²**). These are associations, not causes:
broader annotations can create more opportunities for a hit, and the assay
signal may reflect off-target or general cellular effects.

All 20 highest-ranked compounds in the generated table have AP 1.0; the
lowest-ranked examples range from 0.0476 to 0.05. The low-performing set
includes compounds with one to seven annotated targets and a wide range of
signal magnitudes, so neither annotation count nor raw signal alone explains
the misses. The ranked lists are available in
[top_20_successes.csv](../results/top_20_successes.csv) and
[top_20_failures.csv](../results/top_20_failures.csv). The annotation has no
target-class field; consequently, there is no target-class stratification.
The best active-target rank among all knockout profiles, alongside the number
of active targets and selected-dose signal magnitude, is recorded for each
eligible compound in
[compound_retrieval_ranks.csv](../results/compound_retrieval_ranks.csv).

![Signal magnitude versus retrieval](../figures/signal_magnitude_vs_success.png)

![Dose-specific retrieval](../figures/concentration_vs_retrieval.png)

![UMAP of controls, gene profiles, and compound profiles](../figures/umap_profiles.png)

The UMAP contains 2,410 entity-level profiles: the control centroid, gene
profiles, and mean-dose compound profiles. The control is displayed as a
distinct star marker so it remains visible if its coordinate overlaps a
profile point. The map is descriptive only; separation in two dimensions is
not evidence of target retrieval.

## What we learned—and what remains open

The strongest outcome is a close reproduction of the published reference
result with documented data quirks and exact metric behavior. The ablations
show that pipeline and dose choices matter, but the selected Phase 2
configuration does not have a statistically clear matched advantage. The
two-tower model helps over Phase 2 on the compound-cluster cold split, while
popularity still wins; on the more difficult gene-disjoint test, the learned
model does not clearly improve on the baseline.

There are several reasons to be cautious. The study has one cell type,
incomplete and potentially noisy compound-target labels, and sampled
negatives. The best ablation is selected from 120 settings, and five seeds
provide limited uncertainty characterization for learned cold-start results.
Finally, phenotypic resemblance does not establish a direct molecular
interaction. Follow-up work should test external cell types or assays, improve
annotation coverage, and pre-register a smaller set of model/pipeline choices
before comparing generalization.

## Reproducing the project

The repository README provides install and run commands for the full workflow.
Run `python scripts/download_data.py` to fetch metadata, embeddings, and
annotations; image shards are not required. Then run the baseline,
ablations, learned evaluation, and analysis scripts in order. The Streamlit
demo reads the cached PCA-CS features, annotation file, best-pipeline
configuration, and generated UMAP coordinates; it does not refit alignment or
UMAP.
