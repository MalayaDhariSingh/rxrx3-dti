# Baseline reproduction

All values below were generated from the downloaded RxRx3-core
OpenPhenom-S/16 embeddings and the official EFAAR annotations/code
definitions. The reference pipeline uses PCA-CS, the official active
and inactivity thresholds, absolute cosine, and max-over-concentration
DTI scoring. The random baseline uses matched sampled target labels.

## DTI (max over eight concentrations)

| Run summary | Mean AP | SD across seeds | 95% t interval for seed mean |
|---|---:|---:|---:|
| OpenPhenom | 0.2744 | 0.0165 | [0.2711, 0.2776] |
| Random | 0.2212 | 0.0061 | [0.2200, 0.2224] |
| Paper OpenPhenom reference | 0.277 | — | ±0.016 (published spread) |

Difference from the paper AP mean: -0.0026. Within two reported spreads: **True**.
The paper's reported ± value is not treated as a confidence interval; the seed-mean intervals above describe this reproduction's negative-sampling variation.

## Gene-gene recall

| EFAAR source | Null pairs | Matched relationships | Recall (outer 5% tails) |
|---|---:|---:|---:|
| CORUM | 270480 | 1209 | 0.3259 |
| HuMAP | 270480 | 958 | 0.3883 |
| Reactome | 270480 | 569 | 0.1705 |
| SIGNOR | 270480 | 495 | 0.1556 |
| StringDB | 270480 | 1737 | 0.2965 |

## Reproduction notes

- Negative-sampling seeds: 100. Per-seed aggregate outputs are in `baseline_dti_runs.csv`; per-compound details for reference seed 42 are in `baseline_dti_per_compound.csv`.
- The official EFAAR implementation averages per-compound AP/AUC (macro) and also reports AP quantiles; this report preserves both macro mean and median in the CSV outputs.
- EFAAR's default gene-gene benchmark includes CORUM, HuMAP, Reactome, SIGNOR, and StringDB. The paper's summary table describes four sources; this reproduction records the full official code default.
- RxRx3-core profile counts and the 735 non-control CRISPR label convention are documented in `docs/data_notes.md`.
- The small residual difference from the paper may reflect release or evaluation-sampling details; the published summary does not isolate those effects, so exact numerical identity is not claimed.
