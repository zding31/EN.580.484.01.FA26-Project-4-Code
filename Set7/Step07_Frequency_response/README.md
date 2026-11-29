# Set 7 · Frequency tuning and spike timing

For each of the 17 units and 41 frequencies (4–16 kHz), the analysis pairs tone-period and pre-tone rates within each repetition. Positive Δrate means increased firing during the tone and negative Δrate means suppression. Curves describe responses at 40 dB attenuation. Estimating a sound-level threshold would require recordings at multiple levels. Vector strength uses nominal carrier phase referenced to the electrical TTL. Acoustic delay was uncalibrated.

## Main figures

- [Fig2_population_tuning.png](results/main_figures/Fig2_population_tuning.png) — Read baseline-subtracted responses across the tested frequencies for every accepted unit.
- [Fig4_synchronization.png](results/main_figures/Fig4_synchronization.png) — Read nominal carrier vector strength alongside spike count. Sparse conditions can give large values.

## Supplementary figures

[Open supplementary figures](results/supplementary_figures). The paginated frequency-response curves cover every accepted unit, including those with weak or mixed responses.

## Tables

| File | What to look for |
|---|---|
| [unit_properties.csv](results/tables/unit_properties.csv) | One row per accepted unit, including the extrema of its frequency response. Tied frequencies are separated by a vertical bar. |
| [frequency_responses.csv](results/tables/frequency_responses.csv) | One unit × frequency per row. delta_rate_hz is tone rate minus baseline rate, paired_sem_hz its trial-level SEM. |

## Code and source run

Run order in the reconstructed project: [plot_stage7.py](code/plot_stage7.py). [Reproduction instructions](../../REPRODUCE.md).

Source folder in the original project: `Set7_Stage7/Result/2026-11-23_17-16-05_718523_Set7_frequency`.

[Original run settings and provenance](results/run_metadata).

[Detailed method and formulas](code/FORMULAS.md).

[Set 7 overview](../README.md) · [Compare both recordings](../../README.md)
