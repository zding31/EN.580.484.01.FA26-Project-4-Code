# Set 7 · Pairwise spike-time correlations

All 17 accepted units contributed 136 unordered pairs. The primary test compared the whole-recording CCH with 9,999 interval-jitter surrogates and applied Holm correction across pairs. 0 pairs passed. The separate stimulus-conditioned shift test yielded 0 corrected positives. The exploratory covariance screen flagged 36 pairs. Positive lag means unit B fired after unit A.

## Main figures

- [Fig2_pair_overview.png](results/main_figures/Fig2_pair_overview.png) — Compare test outcomes across the full set of unit pairs.
- [Fig3_pair_examples.png](results/main_figures/Fig3_pair_examples.png) — Inspect the lag structure of example cross-correlograms alongside their reference distributions.

## Supplementary figures

[Open supplementary figures](results/supplementary_figures). All_pairs contains the complete paginated CCH atlas for all 136 pairs. Each plot is labeled with both unit IDs.

## Tables

| File | What to look for |
|---|---|
| [pair_summary.csv](results/tables/pair_summary.csv) | Primary jitter test for all pairs, including lag of the largest deviation and corrected p-value. |
| [method_comparison.csv](results/tables/method_comparison.csv) | One pair per row. jitter_pass, shift_pass and covariance_screen_candidate refer to three different decision rules. |
| [correlated_pairs.csv](results/tables/correlated_pairs.csv) | Subset passing the primary corrected jitter test. A header-only table means zero pairs passed. |
| [correlograms.csv](results/tables/correlograms.csv) | Observed and jitter-reference counts by pair and lag. |
| [covariance_cch.csv](results/tables/covariance_cch.csv) | Binned results for the exploratory covariance screen. |
| [shift_predictor_cch.csv](results/tables/shift_predictor_cch.csv) | Stimulus-conditioned shift-predictor counts by pair and lag. |

## Code and source run

Run order in the reconstructed project: [stage8.py](code/stage8.py) → [plot_stage8.py](code/plot_stage8.py). [Reproduction instructions](../../REPRODUCE.md).

Source folder in the original project: `Set7_Stage8/Result/2026-11-23_17-49-23_453192_Set7_pairs`.

[Original run settings and provenance](results/run_metadata).

[Detailed method and formulas](code/FORMULAS.md).

[Set 7 overview](../README.md) · [Compare both recordings](../../README.md)
