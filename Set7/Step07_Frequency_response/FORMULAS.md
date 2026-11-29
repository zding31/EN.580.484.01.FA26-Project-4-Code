# Set 7 | Step 7 | Frequency-response properties

Run `python .\Set7_Stage7\code\plot_stage7.py` from the project root after Step 6. Use `--run PATH` to select a particular Step 6 result. The script requires Python 3.10+, NumPy and Matplotlib 3.7+. A completed run appears under `Set7_Stage7/Result/<timestamp>_Set7_frequency/`, with tables at the top level and PNGs in `Report_Figures/`.

## Frequency response and response magnitude

Each included repetition contributes one paired observation, including trials with zero spikes. Divide its pre-tone count by baseline duration to get $B_j$ and its tone count by measured TTL-high duration to get $T_j$, both in spikes/s. Average $D_j=T_j-B_j$ within each tested frequency. The curve shows the signed response magnitude. Its band is the standard error of the paired differences across repetitions, $s_D/\sqrt{n}$. The unit-wide mean averages the paired differences over all included trials.

At the recorded attenuation, the descriptive best frequency is the tested frequency with the largest positive mean rate increase. The most suppressive frequency has the most negative mean change. All numerically tied extrema are recorded (absolute tolerance $10^{-9}$ spikes/s). A flat curve has no preferred frequency. A curve without enhancement has no excitatory best frequency, and a curve without suppression has no suppressive frequency. These summaries describe the observations without testing statistical significance.

All 41 tested frequencies (4–16 kHz) were presented at 40 dB attenuation. The stimulus file gives a reference of 90 dB SPL at 1 kHz and 0 dB attenuation. Subtracting the 40 dB setting gives a nominal **50 dB SPL at the 1 kHz reference**. The stimulus file supplies no frequency-specific calibration for the tested tones. Figure labels therefore use the recorded attenuation.

Estimating a sound-level response threshold requires testing the same frequency at multiple levels. Set 7 supports a descriptive best frequency at the tested setting. The sound-level threshold and the characteristic frequency at threshold are unavailable. The output tables use `not_estimable_single_level` for threshold status.

## Synchronization index

For spikes between the TTL rising edge (inclusive) and falling edge (exclusive), let $t_k$ be the time in seconds from the rising edge, calculated from the original aligned spike ticks. At each nominal pure-tone frequency $f$, pool spikes across its repetitions and compute

$$
\mathrm{VS}(f)=\frac{1}{N}\left|\sum_{k=1}^{N}\exp(2\pi i f t_k)\right|.
$$

The CSV retains every defined value, the total number of in-tone spikes, and the number of repetitions contributing at least one in-tone spike. Zero in-tone spikes yields a blank index. One spike yields 1 by construction. Figure 4 displays values from conditions with at least 10 pooled spikes because small counts can inflate vector strength. The reported counts of units and frequency conditions describe display coverage. A claim of significant phase locking would require a separate statistical test. Interpretation assumes a reproducible carrier phase relative to each electrical TTL onset. The recording has a 30 kHz sampling rate, Step 4 timestamps use sub-sample alignment, and no calibrated acoustic phase trace is available. Timing uncertainty matters at these 4–16 kHz carrier frequencies.

## Report and slide figures

| Output | Contents |
|---|---|
| Fig1 | Step 7 workflow in the same format as Steps 1–6 |
| Fig2 | A shows mean tone-minus-baseline firing rate by unit and frequency. B shows the mean paired change across all included trials. The counts below B describe how many unit means fall above or below baseline, with exact zeros reported separately when present. |
| Fig3 pages | Each panel shows one unit across all tested frequencies on its own firing-rate scale. Shading shows ±1 paired-trial SEM. Triangles mark the largest observed increase and decrease in mean rate, including ties. These are descriptive extrema. |
| Fig4 | A shows in-tone spike counts for every accepted unit. B shows nominal carrier vector strength where at least 10 spikes were recorded across repetitions. The caption counts displayed pairs and represented units across the full dataset. Gray cells in B fall below the display cutoff. |
| Slide | A compares both example units on a shared rate axis. B shows each unit's signed mean change across trials. C enlarges the unit with the smaller maximum absolute response and shows ±1 paired-trial SEM. |
| frequency_responses.csv | Rates, signed response, SEM, vector strength, total tone spikes, total repetitions and repetitions with tone spikes per unit and frequency |
| run_summary.json | Run and unit selection, number of tones and trials, attenuation and 1 kHz calibration reference, sound-level threshold status and synchronization settings |
| unit_properties.csv | Unit-wide mean, peak and trough magnitudes, tied best and most suppressive frequencies, and threshold availability |

For the vector-strength definition and the small-count interpretation, see [*Ergodicity and parameter estimates in auditory neural circuits*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5908860/) and [*Active engagement improves primary auditory cortical neurons’ ability to discriminate temporal modulation*](https://pmc.ncbi.nlm.nih.gov/articles/PMC3410753/).
