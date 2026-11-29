# Set 7 · Spike trains aligned to tone onset

For the 17 accepted units, the acquisition TTL rising edge defines time zero. The presentation order from stimuli.m assigns a frequency to each onset. All 410 trials were included (41 frequencies × 10 repeats). The raster keeps one row per trial, including quiet trials. The exported PSTH divides spike counts in 5 ms bins by the observation time. The population heatmap combines these into 20 ms display bins. The window starts 200 ms before onset and ends 300 ms after nominal tone offset.

## Main figures

- [Fig2_population_response.png](results/main_figures/Fig2_population_response.png) — Compare stimulus-aligned firing across the accepted cohort. Time zero is the electrical onset marker.
- [Fig3_unit_by_tone.png](results/main_figures/Fig3_unit_by_tone.png) — Compare responses by tone for the illustrated unit, then look up other units in the supplementary rasters.

## Supplementary figures

[Open supplementary figures](results/supplementary_figures). Accepted_Units contains one raster/PSTH sheet for every accepted unit. Match the filename to the unit_id in the CSVs.

## Tables

| File | What to look for |
|---|---|
| [trials.csv](results/tables/trials.csv) | One row per sound presentation, with condition, repetition, TTL timing and inclusion status. |
| [raster_spikes.csv](results/tables/raster_spikes.csv) | One spike in an analysis window per row. relative_ms is measured from that trial’s electrical onset. |
| [psth.csv](results/tables/psth.csv) | Count, exposure and firing rate in each time bin. Use group to distinguish pooled and frequency-specific estimates. |
| [unit_trials.csv](results/tables/unit_trials.csv) | One unit × trial per row, including silent trials. pre_spikes, tone_spikes and post_spikes are counts. |

## Code and source run

Run order in the reconstructed project: [stage6.py](code/stage6.py) → [plot_stage6.py](code/plot_stage6.py). [Reproduction instructions](../../REPRODUCE.md).

Source folder in the original project: `Set7_Stage6/Result/2026-11-22_10-04-10_382884_Set7_stimulus`.

[Original run settings and provenance](results/run_metadata).

[Detailed method and formulas](code/FORMULAS.md).

[Set 7 overview](../README.md) · [Compare both recordings](../../README.md)
