# Set 7 · Step 6 | Stimulus-aligned spike trains

## Run

From the project root, run the following command with Python and NumPy. The analysis reads the latest completed Step 4 QC export. Use `--stage4-run PATH` to select a particular run and `--bin-ms 10` to change the default 5 ms PSTH bin width. When installing from the ZIP, extract `Set7_Stage6` beside `Set7_Stage1`, `Set7_Stage4` and `raw_data`.

~~~powershell
python .\Set7_Stage6\code\stage6.py
~~~

## Identify and align trials

The stimulus table in `raw_data/Set 7/stimuli.m` identifies tone frequency, attenuation, duration and repetition count. The DATA table gives presentation order. Its six log channels represent the same trial. Contiguous rows with the same stimulus ID and repetition form one presentation. The supplied Set 7 protocol contains 41 tones from 4 to 16 kHz, ten presentations each, at 40 dB attenuation.

Each presentation in log order is paired with one electrical pulse from Rhythm FPGA processor 100, TTL channel 0 in `Spike Data/all_channels.events`. The code checks presentation coverage, edge order, pulse count, recording boundaries and agreement between TTL width and nominal tone duration (within three acquisition samples). Frequency assignment relies on presentation order. The pulses carry timing only. Sound arrival at the ear was not measured.

Let $a_i$ be the acquisition sample of trial $i$'s rising edge, $a_0$ the first acquisition sample stored by Step 1, $f_s$ the sample rate, and $q_j$ the recording-relative spike time in Step 4 tenth-sample ticks. The raster time in milliseconds is

$$
\tau_{ij}=\frac{1000}{10f_s}\left(q_j-10(a_i-a_0)\right).
$$

Set 7 uses 200 ms before the rising edge, a nominal 200 ms tone, and 300 ms after the nominal offset. The analysis uses $[-200,500)$ ms relative to onset, including the left edge and excluding the right edge. A trial whose window crosses a recording boundary or includes part of an adjacent tone is flagged in the trial log and excluded from both rasters and PSTHs. Within an included trial, the measured falling edge separates tone and post-tone counts.

## Count spikes across repeated presentations

Each accepted `putative_single_unit` gets a PSTH for every stimulus condition and a pooled PSTH over all included presentations. For bin $[b_k,b_{k+1})$, let $C_{uk}$ be the total number of spikes for unit $u$ in the selected trials and $N_k$ the number of included trials covering that bin. With bin edges in milliseconds the unsmoothed firing rate is

$$
R_{uk}=\frac{C_{uk}}{N_k(b_{k+1}-b_k)/1000}\quad \mathrm{spikes/s}.
$$

An included trial with zero spikes contributes to $N_k$. Zero exposure gives a blank rate. Bins are anchored at zero, and exact protocol endpoints are retained if the requested bin width leaves a partial bin. The 5 ms default is a project setting. This single-unit analysis follows the use of trial rasters and peri-event time histograms for repeated auditory stimuli in Luczak, Barthó and Harris (2009), Figure 1. [Article](https://doi.org/10.1016/j.neuron.2009.03.014) · [Open Ephys event format](https://open-ephys.github.io/gui-docs/User-Manual/Data-formats/Open-Ephys-format.html)

## Results

A completed run is saved in `Set7_Stage6/Result/<timestamp>_Set7_stimulus/`.

| File | Contents |
|---|---|
| `trials.csv` | One row per presentation in recorded order, with tone ID, repetition, frequency, attenuation, measured TTL timing and inclusion status. |
| `raster_spikes.csv` | One row per aligned spike. Includes source event ID, absolute recording-relative tick, trial-relative tick and time in milliseconds. Join on `trial_id` to get frequency and attenuation. |
| `unit_trials.csv` | One row per accepted unit and included trial, including silent trials. Gives total, pre-tone, tone and post-tone spike counts. |
| `psth.csv` | One row per unit, group and bin, with bin edges in milliseconds, spike count, contributing trial count, exposure in seconds and firing rate in Hz. |
| `run_summary.json` | Source run, clock reference, protocol and bin settings, numbers of units and trials, and the number of raster rows for each unit. |

## Figures included in the submission

The `figures/` folder contains five PNGs. For a short results section, use the population figure and the single-tone raster/PSTH together. The first gives the context across accepted units. The second shows how one unit's firing rate arises from spikes on individual trials.

| File in `figures/` | Suggested use |
|---|---|
| `Fig1_workflow.png` | Methods. Show how the analysis aligns Stage 4 spike times to the stimulus TTL and constructs the PSTH. |
| `Fig2_population_response.png` | Main result. Compare the time course and pre-tone and during-tone firing rates for the 17 units that passed all QC. |
| `Slide_single_tone.png` | Main result or slide. At 9.19 kHz, U0014 fired at 2.5 spikes/s before the tone and 22.5 spikes/s during it across 10 presentations. The two panels show the individual spikes and their trial-averaged PSTH. The condition was selected for illustration. |
| `Fig3_unit_by_tone.png` | Additional report figure if discussing frequency. Show U0014 across all 41 tone conditions and locate the 9.19 kHz example within that set. |
| `Slide_all_candidates.png` | Optional cohort overview. The shared color scale shows all 31 pairwise-distinct candidates. The panels identify the 17 that passed all QC and the 14 with unresolved individual QC flags. |

For appendix-level inspection, the full per-candidate PSTH and frequency grids remain in the run's `Report_Figures/Pairwise_Distinct/` folder. The pooled PSTH grid uses a different rate axis for each panel. For comparing response magnitude across candidates, use the shared scale in `Slide_all_candidates.png`.

## Generating report and slide figures

After Stage 6 finishes, run the following from the project root with Python 3.10+, NumPy and Matplotlib 3.7+. The plotting script reads the saved CSV and JSON files. It uses the latest completed Stage 6 run by default and writes four PNGs to its `Report_Figures` folder. Use `--run PATH` to select another completed run. Use `--unit Set7_U0014 --stimulus-id 25` to set the highlighted example explicitly for Set 7.

~~~powershell
python .\Set7_Stage6\code\plot_stage6.py
~~~

The same command also saves one PNG per accepted Stage 4 unit under `Report_Figures/Accepted_Units/`, named `<unit_id>_raster_psth.png`. Each appendix figure pairs a raster of all included trials grouped by tone frequency with a frequency-by-time PSTH. Silent repetitions retain their raster rows. The rate color scale is shared across the appendix figures. To generate only this set, run `python .\Set7_Stage6\code\plot_stage6.py --appendix-only`.

| Figure | How to read it |
|---|---|
| `Fig1_workflow.png` | Six processing steps from Stage 4 unit selection through TTL alignment and PSTH construction. |
| `Fig2_population_response.png` | Each row is one unit, ordered by its during-tone minus pre-tone mean rate. The time course uses a common diverging asinh color scale with a linear width of 1 spike/s. Tick labels give the actual change from baseline in spikes/s. The paired points show absolute rates on a linear axis. The example unit appears in bold. |
| `Fig3_unit_by_tone.png` | The raster and rate heatmap share frequency and time axes. Each frequency occupies one band. Every included presentation has a position within its band, including silent trials. Orange marks the condition enlarged on the slide. |
| `Slide_single_tone.png` | A 16:9 slide shows the example condition's spike raster and PSTH on the same time axis. The raster panel title gives the trial count and attenuation. The caption gives the tone duration and the mean firing rates before and during the tone. |

All rate plots use 20 ms display bins when the source grid permits. With the default 5 ms export, each full display bin spans four saved bins. Its rate equals the sum of their counts divided by the sum of their exposure times. The code anchors the display grid at TTL onset, preserves epoch and window boundaries, and falls back to the source grid when the boundaries do not align. Raster marks retain individual spike times. The orange bar spans the nominal tone interval. The dashed line marks electrical TTL onset and the dotted line marks nominal offset when duration is shared.

Epoch means divide summed counts by summed pre-tone or measured TTL-high duration, respectively. The default example uses the unit with the largest pooled increase in mean rate during the tone. Within that unit, the script selects the largest increase among conditions with the most included repetitions. The selection illustrates a response observed in this recording. It does not test frequency preference or response significance.

## Figures for all pairwise-distinct candidates

From the project root, run the following after completing the primary Stage 6 export. Use `--run PATH` to select an earlier Stage 6 result. The script reads its saved trial windows and the spike trains from the Stage 4 run recorded in that result.

~~~powershell
python .\Set7_Stage6\code\plot_stage6_distinct.py
~~~

The selection follows the Stage 4 “Distinct from all others” bar. It includes every candidate with `unresolved_pairs == 0`. In this recording, 17 of the 31 candidates passed all QC and 14 retained individual unit QC flags. Each grid shows one panel per candidate, with an asterisk marking the second group. Candidates are ordered within QC group by mean tone rate minus mean pre-tone rate. Trial alignment, the contributing trials, and the exposure-weighted display bins follow the primary Stage 6 analysis.

The three PNGs go in `Report_Figures/Pairwise_Distinct/` inside the selected Stage 6 run.

| Figure | Contents |
|---|---|
| `Fig1_all_pooled_PSTHs.png` | All candidate PSTHs pooled over the included presentations. Each panel has its own labeled rate axis to show timing in low-rate candidates. |
| `Fig2_all_frequency_PSTHs.png` | One frequency-by-time heatmap per candidate. The shared color scale gives absolute firing rates in spikes/s across all panels. |
| `Slide_all_candidates.png` | Each candidate occupies one row. The two QC groups appear side by side with one color scale for firing-rate change from each candidate's own pre-tone baseline. |
