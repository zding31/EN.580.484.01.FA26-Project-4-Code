# Spike sorting and auditory responses · Sets 7 and 8

Start with the comparison below. To see how a number was obtained, open the corresponding step in either recording. Each step contains the analysis code, report figures, supporting figures and source tables. The step guides explain the figures and identify the relevant table columns.

[Set 7 guide](Set7/README.md) · [Set 8 guide](Set8/README.md) · [Rerun the analysis](REPRODUCE.md)

## From channel detections to tested unit pairs

| Measurement | Set 7 | Set 8 |
|---|---:|---:|
| Connected contacts | 63 | 63 |
| Recording duration (s) | 331.40 | 332.83 |
| Channel detections after mean subtraction and filtering | 184,969 | 141,461 |
| Reconstructed events before alignment | 65,526 | 79,314 |
| Unresolved channel detections | 29,360 (15.9%) | 13,571 (9.6%) |
| Aligned events with PCA features | 65,260 | 79,224 |
| Candidate units after clustering | 118 | 95 |
| Putative single units passing QC | **17 (14.4%)** | **7 (7.4%)** |
| Included trials / tone frequencies | 410 / 41 | 410 / 41 |
| Net enhancement / suppression / unclear direction | 9 / 1 / 7 | 3 / 0 / 4 |
| Median unit response across tested tones (tone minus baseline, spikes/s) | +0.57 | +0.23 |
| Unit pairs tested | 136 | 21 |
| Pairs passing interval jitter with Holm correction | **0** | **0** |
| Pairs passing the separate shift test with Holm correction | 0 | 0 |
| Pairs flagged by the exploratory covariance screen | 36 | 8 |

Set 7 produced more channel detections, yet fewer events reached clustering. During multichannel reconstruction, 90,083 Set 7 detections and 48,576 Set 8 detections were linked to another event representative. The first two steps therefore count different things. QC yield uses all Step 3 candidates as the denominator.

Net direction summarizes firing across 41 tones at one attenuation. Each complete sweep contributes one mean paired firing-rate change to a unit’s 95% interval. A near-zero average can coexist with frequency-specific responses. The median above gives each accepted unit one vote. These are descriptive comparisons of two recordings.

[Comparison figure](Fig1_recording_comparison.png) · [Recording-level table](recording_summary.csv) · [Per-unit rate changes](unit_responses.csv)

## Where to find each result

| Question | Set 7 | Set 8 |
|---|---|---|
| How were candidate spikes detected in the voltage traces? | [Step 1](Set7/Step01_Detection/README.md) | [Step 1](Set8/Step01_Detection/README.md) |
| Which neighboring detections describe one event? | [Step 2](Set7/Step02_Multichannel_events/README.md) | [Step 2](Set8/Step02_Multichannel_events/README.md) |
| How did local PCA and clustering produce candidates? | [Step 3](Set7/Step03_Spike_sorting/README.md) | [Step 3](Set8/Step03_Spike_sorting/README.md) |
| Which units passed QC and why were others uncertain? | [Step 4](Set7/Step04_Unit_quality/README.md) | [Step 4](Set8/Step04_Unit_quality/README.md) |
| When did units fire relative to sound onset? | [Step 6](Set7/Step06_Stimulus_alignment/README.md) | [Step 6](Set8/Step06_Stimulus_alignment/README.md) |
| How did firing and spike phase vary with tone frequency? | [Step 7](Set7/Step07_Frequency_response/README.md) | [Step 7](Set8/Step07_Frequency_response/README.md) |
| Which pairs showed evidence of correlated spike timing? | [Step 8](Set7/Step08_Cross_correlation/README.md) | [Step 8](Set8/Step08_Cross_correlation/README.md) |
| Where are the tuning, phase and raster plots for one unit? | [17-unit atlas](Set7/Summary_Unit_figures/README.md) | [7-unit atlas](Set8/Summary_Unit_figures/README.md) |

The numbering follows the assignment. Item 5 invites optional methodological innovation. The multichannel reconstruction and its diagnostics are documented in Step 2. Item 9 belongs to the group’s written discussion. This folder supplies the figures, tables and code for that report.

## Using the figures and tables

- Each step’s README gives a short caption for every main figure and a description of each table. The supplementary folders hold diagnostic plots, individual-unit sheets or full CCH pages.
- To trace one neuron, carry its full unit ID from Step 4 to Steps 6–8. IDs refer to units within their own recordings. The two atlases link each accepted unit’s tuning curve, phase plot and trial raster.
- In Step 8, the header-only correlated_pairs.csv records a completed primary test with zero positives. method_comparison.csv identifies the exploratory candidates and both corrected test results.
- The source run is listed at the foot of every step guide. For a raw-data replay, use the original course recordings. The reproduction instructions rebuild the large intermediate waveform caches from those recordings.
