# Decisions

- The Hugging Face inventory contains no compound-target annotation file. Use
  the curated `compound_gene_interactions.csv` distributed with the official
  EFAAR benchmark and record its schema and provenance.
- Follow the official RxRx3-core notebook's per-well embedding mean,
  control-fitted PCA-CS alignment by `experiment_name`, and perturbation /
  concentration aggregation as the reference pipeline.
