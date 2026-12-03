# Retrieval-rank validation

All retrieval scores use the selected Phase 2 pipeline (PCA-CS, 1.0 uM, cosine) and rank against the complete non-control CRISPR knockout set.

## 1. Rank-one results and ties

- **11 / 484 compounds (2.3%)** have best-target rank 1.
- Of rank-one compounds, **0 (0.0%)** have exact top-score ties across multiple knockout labels.
- Across all compounds, **0** have multiple known active targets with exactly equal best similarity (0 tied target pairs); 0 of those pairs have elementwise identical aligned knockout profiles.
- There are 0 exact tied knockout pairs at rank one. Tied scores are checked at full float64 precision; feature-vector identity is checked separately, so a score tie is not assumed to mean duplicate knockout profiles.
- Tie policy: Competition/min rank: 1 + the number of knockout scores strictly greater than the best active-target score; exact ties share rank. If multiple active targets tie for best score, best_target is the alphabetically first label.
- Exact equality of the computed float64 cosine scores. Pair-level details are in `rank_one_tie_details.csv`.

## 2. Global gene-label permutation null

Used 1,000 permutations (seed 42). Each replicate applies one shared random permutation of gene labels to the knockout set, preserving each compound's active-target count and overlap pattern with other compounds. Ranks use the same competition rule as observed data.

| Group | n | Observed median rank | Null median rank | Null 95% interval | Observed in interval? |
|---|---:|---:|---:|---:|:---:|
| all_compounds | 484 | 175.5 | 207.5 | [182.0, 239.0] | no |
| single_target | 203 | 369.0 | 368.0 | [308.0, 424.0] | yes |

## 3. Proteasome inhibitors and PSM* knockouts

The knockout set contains 12 PSM* profiles. The table lists every PSM* profile's rank among all 735 non-control knockouts for each requested compound; `proteasome_compound_psm_ranks.csv` contains the numeric scores and active-target annotations.

| Compound | PSM* knockout ranks |
|---|---|
| MLN2238 | PSMA1:348, PSMA3:368, PSMA4:692, PSMA5:419, PSMA6:328, PSMB1:366, PSMB2:361, PSMB3:216, PSMB4:294, PSMB5:345, PSMB7:440, PSMB8:591 |
| MLN9708 | PSMA1:386, PSMA3:359, PSMA4:722, PSMA5:515, PSMA6:490, PSMB1:407, PSMB2:367, PSMB3:256, PSMB4:304, PSMB5:438, PSMB7:568, PSMB8:413 |
| Carfilzomib | PSMA1:319, PSMA3:486, PSMA4:690, PSMA5:362, PSMA6:439, PSMB1:230, PSMB2:237, PSMB3:174, PSMB4:252, PSMB5:192, PSMB7:326, PSMB8:413 |
| Bortezomib | PSMA1:411, PSMA3:263, PSMA4:691, PSMA5:548, PSMA6:444, PSMB1:363, PSMB2:269, PSMB3:164, PSMB4:394, PSMB5:354, PSMB7:314, PSMB8:353 |

Among the 66 unique PSM*-PSM* knockout pairs, the median percentile in the official signed-cosine gene-gene distribution is 0.998; 55 (83.3%) lie in its upper 5% tail. This percentile distribution uses all 270,480 unique CRISPR-profile pairs, including the official EMPTY_control profile. `proteasome_gene_gene_summary.csv` reports PSM* pair annotation counts and upper-tail membership for all five official sources.

| EFAAR source | Annotated PSM*-PSM* pairs | Annotated pairs in upper 5% | All PSM*-PSM* pairs in upper 5% |
|---|---:|---:|---:|
| CORUM | 55 | 55 | 55 / 66 |
| HuMAP | 66 | 55 | 55 / 66 |
| Reactome | 0 | 0 | 55 / 66 |
| SIGNOR | 0 | 0 | 55 / 66 |
| StringDB | 66 | 55 | 55 / 66 |

- Separate profile name containing "ixazomib": none; the released metadata uses MLN2238 and MLN9708 labels.

## 4. Retrieval by target-knockout signal

Each compound is assigned the signal magnitude of its best-ranked active target knockout, measured as Euclidean distance from the aligned EMPTY_control centroid. Compounds are grouped into quartile bins by this target signal.

| Target-signal bin | n compounds | Signal range | Median best-target rank |
|---|---:|---:|---:|
| (1.979, 2.996] | 122 | 1.980-2.996 | 256.0 |
| (2.996, 3.487] | 120 | 2.996-3.483 | 190.0 |
| (3.487, 4.82] | 123 | 3.491-4.820 | 163.0 |
| (4.82, 39.126] | 119 | 4.828-39.126 | 98.0 |

The signal-stratified ranks distinguish weak observed knockout phenotypes from high-signal cases where this embedding-based retrieval still ranks the known target poorly; this is descriptive, not causal.

## Figures

1. [Rank-one and exact-tie counts](figures/rank_tie_validation.png)
2. [Observed versus permutation-null median ranks](figures/permutation_null.png)
3. [Proteasome inhibitor ranks for every PSM* knockout](figures/proteasome_knockout_ranks.png)
4. [Median rank by target-knockout signal quartile](figures/target_signal_rank_bins.png)
