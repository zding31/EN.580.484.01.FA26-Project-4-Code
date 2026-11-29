# Set 7 · Sorting events into candidate units

Local three-dimensional principal-component pools were clustered across a range of Gaussian mean-shift bandwidths. Recursive splits and cross-pool comparisons were used to reconcile candidate clusters. Of 65,260 input events, 60,386 were assigned to 118 candidate units. Step 4 checks their isolation.

## Main figures

- [Fig2b_nine_channel_PCA.png](results/main_figures/Fig2b_nine_channel_PCA.png) — Inspect local event distributions and candidate partitions across nine owner channels.
- [Fig4_array_outcomes.png](results/main_figures/Fig4_array_outcomes.png) — Read the array-wide candidate counts and compare their waveform templates.

## Supplementary figures

[Open supplementary figures](results/supplementary_figures). The workflow and pair-review examples show how local clusters were reconciled. The CH44 scan and recursive tree show a single pool in detail.

## Tables

| File | What to look for |
|---|---|
| [candidate_units.csv](results/tables/candidate_units.csv) | Candidate ID, peak channel, spike count, source clusters and separation status. |
| [spike_trains.csv](results/tables/spike_trains.csv) | One sorted event per row, including candidate ID, aligned sample and recording time in seconds. |
| [CH44_bandwidth_scan.csv](results/tables/CH44_bandwidth_scan.csv) | Bandwidth in µV, cluster counts and iteration counts for CH44. |
| [actions.csv](results/tables/actions.csv) | Merge and reassignment history during candidate review. |
| [final_pairs.csv](results/tables/final_pairs.csv) | Final pairwise decisions at the sorting stage. |
| [source_events.csv](results/tables/source_events.csv) | Mapping from upstream event IDs into the candidate export. |
| [split_history.csv](results/tables/split_history.csv) | History of recursive splits for CH44. |

## Code and source run

Run order in the reconstructed project: [stage3.py](code/stage3.py) → [plot_stage3.py](code/plot_stage3.py). [Reproduction instructions](../../REPRODUCE.md).

Source folder in the original project: `Set7_Stage3/Result/2026-11-22_02-17-30_336245_Set7_all63`.

[Original run settings and provenance](results/run_metadata).

[Detailed method and formulas](code/FORMULAS.md).

[Set 7 overview](../README.md) · [Compare both recordings](../../README.md)
