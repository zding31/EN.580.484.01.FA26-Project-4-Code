# Set 7 · Reconstructing multichannel spike events

We grouped nearby detections using their timing, voltage and spatial footprint. Each accepted event has one representative channel. Of 184,969 channel detections, 65,526 represented reconstructed events, 90,083 were linked detections and 29,360 remained unresolved (15.9%). Trough alignment won the held-out landmark comparison. After alignment, 65,260 events had finite PCA features for sorting. The second-ring review contributed zero additional links to this run.

## Main figures

- [Fig2_channel_outcomes.png](results/main_figures/Fig2_channel_outcomes.png) — Read the fate of each channel’s detections, including events linked to a neighbor and unresolved detections.
- [Fig3_event_examples.png](results/main_figures/Fig3_event_examples.png) — Trace individual decisions across neighboring waveforms. The example IDs are in Fig3_examples.csv.
- [Fig3b_alignment_and_PCA.png](results/main_figures/Fig3b_alignment_and_PCA.png) — Follow waveform alignment into principal-component space before clustering.

## Supplementary figures

[Open supplementary figures](results/supplementary_figures). The workflow, all-channel PCA grid, channel screening bars and alignment search document the reconstruction and its sensitivity. The second-ring panel displays review proposals.

## Tables

| File | What to look for |
|---|---|
| [array_channel_summary.csv](results/tables/array_channel_summary.csv) | One row per owner channel. Follow neo_detections, linked_detections, unresolved_detections and finite_pca_events. |
| [alignment_selection.csv](results/tables/alignment_selection.csv) | Across-channel ranks and the selected landmark. |
| [Fig3_examples.csv](results/tables/Fig3_examples.csv) | Identifiers for the illustrated multichannel events. |
| [alignment_comparison.csv](results/tables/alignment_comparison.csv) | Per-channel waveform alignment scores used to rank landmarks. |
| [association_sensitivity.csv](results/tables/association_sensitivity.csv) | Effect of tested timing and weak-support settings in the sensitivity review. |
| [channel_screen.csv](results/tables/channel_screen.csv) | Channel screening indicators behind the channel QC figure. |
| [event_attribution.csv](results/tables/event_attribution.csv) | Event-level audit. Look up a Step 1 detection to see its assignment or reason for deferral. |
| [second_ring_review.csv](results/tables/second_ring_review.csv) | Proposed second-ring associations from the diagnostic review. |

## Code and source run

Run order in the reconstructed project: [stage2.py](code/stage2.py) → [plot_step2_report.py](code/plot_step2_report.py). [Reproduction instructions](../../REPRODUCE.md).

Source folder in the original project: `Set7_Stage2/Result/2026-11-22_01-42-43_507914`.

[Original run settings and provenance](results/run_metadata).

[Detailed method and formulas](code/FORMULAS.md).

[Set 7 overview](../README.md) · [Compare both recordings](../../README.md)
