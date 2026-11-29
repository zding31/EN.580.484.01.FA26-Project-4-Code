# Set 7 · Which candidates pass single-unit quality control?

Each candidate was screened for waveform consistency, stability of its spatial footprint, short interspike intervals and separation from other candidates. 17 of 118 candidates (14.4%) passed as putative single units. The other 101 are marked uncertain. To audit a decision, find the unit in curation.csv, then look up its waveform and timing measurements in unit_quality.csv.

## Main figures

- [Fig2_unit_outcomes.png](results/main_figures/Fig2_unit_outcomes.png) — Start with the number of candidates that pass and the reasons other candidates require review.
- [Fig3_pair_separation.png](results/main_figures/Fig3_pair_separation.png) — Check what evidence separates candidates recorded on overlapping contacts.
- [Fig4_unit_examples.png](results/main_figures/Fig4_unit_examples.png) — Compare waveform, spatial and timing evidence for example candidates.

## Supplementary figures

[Open supplementary figures](results/supplementary_figures). Use the cluster-size and waveform checks to see why high spike count alone cannot establish isolation. The autocorrelograms plot timing evidence.

## Tables

| File | What to look for |
|---|---|
| [accepted_units.csv](results/tables/accepted_units.csv) | Authoritative list of putative single units passed to the stimulus analyses. The spike_train path resolves relative to this table. |
| [curation.csv](results/tables/curation.csv) | Every candidate, final status, reasons and paired candidates that prompted review. |
| [unit_quality.csv](results/tables/unit_quality.csv) | Spike count, rate, waveform consistency, footprint and refractory-interval measurements per candidate. |
| [pair_decisions.csv](results/tables/pair_decisions.csv) | Recorded curation decisions for candidate pairs. |
| [pair_quality.csv](results/tables/pair_quality.csv) | Pairwise footprint, waveform and common-PC evidence used to assess separation. |

## Code and source run

Run order in the reconstructed project: [stage4.py](code/stage4.py) → [plot_stage4.py](code/plot_stage4.py). [Reproduction instructions](../../REPRODUCE.md).

Source folder in the original project: `Set7_Stage4/Result/2026-11-22_08-11-58_973584_Set7_QC`.

[Original run settings and provenance](results/run_metadata).

[Detailed method and formulas](code/FORMULAS.md).

[Set 7 overview](../README.md) · [Compare both recordings](../../README.md)
