# Set 7 · Noise reduction and spike detection

The probe map identifies 63 connected contacts. We subtracted their mean voltage at each time point, applied a zero-phase 300–3,000 Hz band-pass filter and detected channel-specific nonlinear energy operator (NEO) crossings with K = 25. The reference reduced the array-wide count from 567,216 to 184,969. Step 2 starts with these channel detections.

## Main figures

- [01_raw_voltage_power_spectra.png](results/main_figures/01_raw_voltage_power_spectra.png) — Inspect the raw power spectrum relative to the 300–3,000 Hz filter band.
- [05_CH44_NEO_K25.png](results/main_figures/05_CH44_NEO_K25.png) — Follow the detector on CH44 from filtered voltage to nonlinear energy and threshold crossings.
- [06_neo_detection_counts.png](results/main_figures/06_neo_detection_counts.png) — Compare detection counts before and after common-mean subtraction across the connected array.

## Supplementary figures

[Open supplementary figures](results/supplementary_figures). The probe map identifies the disconnected contact. The workflow, common-mean and spectral diagnostics show what the preprocessing changed.

## Tables

| File | What to look for |
|---|---|
| [06_neo_detection_counts.csv](results/tables/06_neo_detection_counts.csv) | One row per connected channel and a final Total row. Use mean_subtracted_bandpass for the Step 2 input count. |
| [channel_noise.csv](results/tables/channel_noise.csv) | Noise in µV and NEO threshold in µV² by channel and processing condition. |
| [candidate_events.csv](results/tables/candidate_events.csv) | One row per channel detection with its sample, elapsed time and signed voltage. Neighboring rows may describe the same physical event. |

## Code and source run

Run order in the reconstructed project: [stage1.py](code/stage1.py). [Reproduction instructions](../../REPRODUCE.md).

Source folder in the original project: `Set7_Stage1/Result/2026-11-14_18-52-21_157387`.

[Set 7 overview](../README.md) · [Compare both recordings](../../README.md)
