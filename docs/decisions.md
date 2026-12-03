# Decisions

- The Hugging Face inventory contains no compound-target annotation file. Use
  the curated `compound_gene_interactions.csv` distributed with the official
  EFAAR benchmark and record its schema and provenance.
- Follow the official RxRx3-core notebook's per-well embedding mean,
  control-fitted PCA-CS alignment by `experiment_name`, and perturbation /
  concentration aggregation as the reference pipeline.
- Report all five gene-gene relationship sources selected by the official
  benchmark code defaults; the paper's summary table discusses four sources.
- Use the exact eight official query concentrations for baseline dose-specific
  comparisons. Exclude the four off-grid query concentrations observed in the
  metadata, and keep missing-concentration CRISPR profiles for the gene map.
- For the compound-cold split, cluster cosine-similar compound profiles from
  PCA-CS mean-dose embeddings at a fixed 0.98 similarity threshold, then split
  whole clusters. This uses features only, not target labels.
- Use seed 42 for no-learning ablations and match baseline and selected
  pipeline comparisons on that sampled-target seed. For learned cold-start
  runs, choose the pipeline on validation groups with the corresponding split
  seed, and reserve test labels for final evaluation.
- Treat the maximum-scoring Phase 2 configuration as exploratory: the
  compound-bootstrap intervals are not adjusted for selecting among 120
  configurations. Cold-start comparisons use the disjoint validation/test
  groups and report their own multi-seed uncertainty.
- Skip target-class stratification because the official compound-target file
  contains no target-class field.
