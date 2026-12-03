# Retrieval-rank validation v2

All scores use the existing best Phase 2 pipeline and the full set of 735 non-control knockout profiles. These analyses write only to `results/validation_v2/`; earlier outputs are unchanged.

Permutation analyses use 1,000 replicates and seed 42. Exact retrieval ranks use minimum/competition ranking for ties.

## 1. Tail retrieval rates

The global null shuffles gene labels across the knockout set, preserving each compound's active-target count and overlap among target sets. Top 5% is rank ≤ 37 of 735 knockouts.

| group         | threshold | n_compounds | Observed | Null mean | Null 2.5% | Null 97.5% |
| ------------- | --------- | ----------- | -------- | --------- | --------- | ---------- |
| all_compounds | 10        | 484         | 0.0868   | 0.0375    | 0.0207    | 0.0579     |
| all_compounds | 37        | 484         | 0.1632   | 0.1281    | 0.0971    | 0.1591     |
| single_target | 10        | 203         | 0.0739   | 0.0136    | 0.0000    | 0.0345     |
| single_target | 37        | 203         | 0.0936   | 0.0504    | 0.0246    | 0.0837     |

![Tail retrieval rates](figures/tail_metrics.png)

## 2. Proteasome random-set comparison

For each inhibitor, the observed value is its best rank among the 12 PSM* knockouts. Each null replicate uses the same uniformly sampled set of 12 non-PSM knockouts for all four compounds; sampling is without replacement. The empirical lower-tail p-value is the fraction of null sets with an equal-or-better (lower) rank, with the +1 correction.

| compound    | observed_best_psm_rank | null_mean_best_rank | null_95ci_lower | null_95ci_upper | empirical_lower_tail_p |
| ----------- | ---------------------- | ------------------- | --------------- | --------------- | ---------------------- |
| MLN2238     | 216                    | 57.17               | 2.00            | 211.02          | 0.98                   |
| MLN9708     | 256                    | 56.98               | 2.00            | 203.07          | 0.99                   |
| Carfilzomib | 174                    | 57.04               | 2.00            | 193.02          | 0.96                   |
| Bortezomib  | 164                    | 57.06               | 2.00            | 203.02          | 0.96                   |

The observed best PSM* ranks are worse (higher) than the random-set means for all four compounds; their lower-tail p-values above 0.95 indicate random non-PSM sets commonly achieve an equal-or-better rank.
![Proteasome random-set null](figures/proteasome_random_set_null.png)

## 3. Signal-matched null and compound signal

Target-signal bins use the same quartile cutpoints derived from compounds' best-target knockout signal; null permutations move gene labels only among knockout profiles in the same target-signal bin. This preserves each compound's target count and target-signal-bin composition. The 2D grid further divides compounds into tertiles of their own signal magnitude.

| target_signal_bin | n_compounds | target_signal_min | target_signal_max | observed_median_rank | null_mean_median_rank | null_95ci_lower | null_95ci_upper |
| ----------------- | ----------- | ----------------- | ----------------- | -------------------- | --------------------- | --------------- | --------------- |
| Q1                | 122         | 1.98              | 3.00              | 256.00               | 265.68                | 211.99          | 328.01          |
| Q2                | 120         | 3.00              | 3.48              | 190.00               | 232.64                | 180.99          | 286.01          |
| Q3                | 123         | 3.49              | 4.82              | 163.00               | 186.04                | 146.00          | 233.00          |
| Q4                | 119         | 4.83              | 39.13             | 98.00                | 164.28                | 121.00          | 213.02          |

- Observed median ranks strictly decrease across target-signal bins: **True**.
- Observed high-minus-low median-rank contrast: **-158.00**; signal-matched null mean **-101.39** (95% interval [-173.53, -30.00]).
- Improving trend beyond the signal-matched null under the pre-specified decision rule: **No** (one-sided empirical p=0.0609).

Compound-signal tertile grid reports observed median rank / within-bin null mean rank:

| target_signal_bin | compound_signal_tertile | observed/null (n) |
| ----------------- | ----------------------- | ----------------- |
| Q1                | S1                      | 165/203 (n=49)    |
| Q1                | S2                      | 211/253 (n=42)    |
| Q1                | S3                      | 373/378 (n=31)    |
| Q2                | S1                      | 158/191 (n=50)    |
| Q2                | S2                      | 274/235 (n=48)    |
| Q2                | S3                      | 256/341 (n=22)    |
| Q3                | S1                      | 314/237 (n=37)    |
| Q3                | S2                      | 194/186 (n=37)    |
| Q3                | S3                      | 104/161 (n=49)    |
| Q4                | S1                      | 364/360 (n=26)    |
| Q4                | S2                      | 119/241 (n=33)    |
| Q4                | S3                      | 60/98 (n=60)      |

![Signal-matched rank strata](figures/signal_matched_bins.png)

Results are descriptive of this dataset and annotation set; the permutation nulls test label-assignment baselines, not causal mechanisms.
