# Set 7 | Step 8 | Pairwise spike-time correlations

## Run order

From the Group Project directory, use Python 3.10 or newer with NumPy 1.22+ and Matplotlib 3.7+.

```powershell
python ".\Set7_Stage8\code\stage8.py"
python ".\Set7_Stage8\code\plot_stage8.py"
```

The analysis follows the latest completed Set 7 Step 7 result back through its recorded Step 6 and Step 4 sources. Use `stage8.py --stage7-run PATH` to select an earlier cohort and `plot_stage8.py --run PATH` to plot an existing Step 8 result. When using the submission copies, keep the sibling Set 7 stages beside the Stage 8 folder. Each analysis creates a new timestamped directory under `Set7_Stage8/Result`. Replotting reads the saved tables.

Read the three counts in the console and use `method_comparison.csv` for pair identities, effect directions and p-values. Run `plot_stage8.py` on those saved outputs for the three-method figures.

## Cross-correlation histograms

All distinct unordered pairs of Step 4 putative single units are included. The Step 7 cohort contains 17 units, yielding 136 pairs. The input for each unit is its complete, aligned spike train on the common recording clock. The analysis includes the tone periods and the time between them. Each physical spike enters its train once.

For each pair, A is the alphabetically first unit ID and B the second. For bin center $k$, bin width $w=1$ ms, and spike times $t_i^A$ and $t_j^B$, the observed count is

$$
C_{AB}(k)=\sum_{i,j}\mathbf{1}\{k-w/2\le t_j^B-t_i^A < k+w/2\}.
$$

The 101 bin centers range from −50 to +50 ms. The zero bin spans [−0.5, +0.5) ms. Positive lags put B after A. The vertical axis measures spike-pair counts. The saved table retains bins containing zero counts.

## Identifying correlated pairs

The null model conditions on A's observed train and B's observed spike count in each fixed 20 ms interval starting at recording time zero. Within each interval, each B spike is assigned an independent uniform integer tick. An interval clipped by the end of the recording uses its actual length. The same surrogate B spike time is used for every reference spike it can match. The null thus preserves coarse changes in B's rate, including changes shared with A on that scale. It assumes exchangeability of B's spike positions within each interval and does not model its fine-scale refractory structure.

For each bin, the expected count $E_{AB}(k)$ is obtained by summing the fractions of eligible jitter ticks falling in that bin for all candidate A–B spike pairs. A two-sided statistic scans the complete plotted lag range:

$$
T_{AB}=\max_k |C_{AB}(k)-E_{AB}(k)|.
$$

The same statistic is computed for each of 9,999 jitter draws by default (seed 484). The pairwise Monte Carlo $p$ is $(1+\#\{T^\ast\ge T_{AB}\})/(1+9999)$. Both peaks and troughs and the search across lags are included in the test. Holm correction across all unit pairs controls the family-wise error rate at 0.05 under the stated nulls. The analysis lists a pair as correlated when its adjusted $p\le0.05$. If no pair passes, the list has a header and zero data rows.

The extremum lag and sign describe the largest observed deviation. Ties select the lag closest to zero and then the earlier lag. A significant pair supports a fine-timescale temporal association under this null. Shared input, time locking to a common tone onset, and residual sorting artifacts can also contribute, particularly near zero lag. The lag and sign alone cannot establish synaptic connectivity or excitation/inhibition. An undetected pair can still have a broad rate association or insufficient spikes for a fine-timescale test.

## Outputs

### Literature comparisons in the main analysis

All three methods use the same accepted cohort and the same B-minus-A lag convention. The primary analysis above tests fine-scale timing over the whole recording. The two additional analyses answer different questions.

**Tone-matched shift predictor (adapted from Eggermont, 1994).** Extract spike times relative to each included electrical tone onset from the original sorted trains and the Step 6 trial log. Group trials by frequency, attenuation and nominal tone duration. Within each group use the shortest measured TTL-high duration for all repetitions so that every pairing has identical exposure. Silent repetitions enter as zeros. Each group needs at least two included repetitions; the summary records which groups were used.

Let H(i,j) be the lag histogram between A on trial i and B on trial j in the same tone condition. For n repetitions, the same-trial histogram sums H(i,i). The predictor sums all ordered off-diagonal H(i,j) and divides by n−1. For ten repetitions this gives ten same-trial comparisons and ninety cross-trial comparisons divided by nine. Both curves are expressed on the same count scale. Sum these curves across conditions, then subtract the predictor from the observed curve. The tone window excludes spontaneous and post-tone activity.

For our inference extension, randomly permute whole B repetitions within each condition, preserving their spike times relative to tone onset. Recompute the same-minus-cross curve under each relabeling, including its new off-diagonal predictor. The test statistic is the maximum absolute residual over the 101 lag bins. Use the same Monte Carlo plus-one rule as above, then apply Holm across pairs within this analysis. This assumes exchangeable repetitions within each condition. A difference can reflect shared trial-to-trial state as well as fine timing. Jitter and shift decisions are reported separately; treating a hit in either family as a single confirmatory discovery would require an additional multiplicity plan.

**Two-consecutive-bin cross-covariance screen (adapted from Atencio & Schreiner, 2013).** Bin the full recording into 0.5 ms binary occupancy bins, dropping only the final partial bin. For integer lag k, let D be the number of complete bins, C the overlap count, and pA and pB the occupied fractions for the two units. The baseline expected count is E = (D − |k|) pA pB. Export the edge-adjusted binary covariance C/(D − |k|) − pA pB. Flag a candidate if two adjacent bins both exceed E + 3√E, or both fall below E − 3√E, within ±20 ms. Mark every bin in each qualifying run. The pair summary reports the lag with largest absolute covariance within those runs. This is a count-domain implementation of the authors' approximate stationary Poisson limits, with explicit overlap correction.

The original study examined nearby units isolated on the same electrode contact. We apply the screen to all pairs and also report the subset with the same Step 4 peak channel. Peak-channel identity is a proxy for recording proximity. Nonstationary rates and small expected counts can affect the analytic limits. The column `covariance_expected_pairs_zero_lag` documents the scale of the expected counts. The screen yields exploratory candidates without a familywise significance claim.

### Files

| File | Contents |
|---|---|
| correlograms.csv | Observed count, conditional expected count and pointwise 95% jitter bounds for every pair and lag bin. The shaded bounds are descriptive. Pair decisions use the maximum statistic and Holm correction. |
| pair_summary.csv | All pairs with spike counts, extremum lag, observed and expected counts at the extremum, raw pairwise p, Holm-adjusted p and decision. |
| correlated_pairs.csv | Rows passing the prespecified corrected threshold. |
| method_comparison.csv | One row per pair with primary jitter and tone-shuffle unadjusted and Holm-adjusted p-values, the signed shift residual at its largest absolute deviation, and the two-bin screen decision and sign flags. |
| shift_predictor_cch.csv | Same-trial counts, normalized cross-trial predictor, and signed residual for each lag and pair in the tone windows. |
| covariance_cch.csv | Binary-bin counts, expected counts, three-SD limits in count-deviation units, cross-covariance, and direction of qualifying runs (+1, −1, or 0) for each lag and pair. |
| run_summary.json | Upstream runs, unit IDs, full-recording duration, timing and test settings, and total and detected pair counts. |
| Fig1_workflow.png | Six steps from the accepted cohort and correlograms to the two timing controls, the adjacent-bin screen and the final pairwise decisions. |
| Fig2_pair_overview.png | Counts passing each Holm test, the number of exploratory candidates, the largest observed count per candidate across its marked bins, and a symmetric candidate map with same-peak-channel pairs circled. The diagonal excludes self-pairs. Each pair contributes once to the support distribution. |
| Fig3_pair_examples.png | Up to two example pairs in columns, with interval jitter, the shift predictor and the covariance screen in separate rows. Each panel uses its own count scale. The first example illustrates sparse counts among candidates, preferring same-peak-channel candidates and then the smallest total and peak count in marked bins. The next example has the lowest raw shift-predictor p among remaining pairs. If no candidate exists, show the lowest raw shift p and then the lowest raw jitter p among remaining pairs. Ties resolve by unit ID. Both tests display Holm-adjusted p. |
| Slide_pair_examples.png | The first report pair shown over the full covariance lag range and in a nine-bin detail around the selected lag. When the screen finds a candidate, the detail centers on its reported extremum where the range permits. Otherwise it centers on the largest absolute count deviation. Triangles identify qualifying bins. Shading gives Poisson limits on the count scale, clipped at zero. A third panel shows both Holm-adjusted p-values and the decision threshold for this pair. |
| All_pairs/CCH_page_*.png | Whole-recording interval-jitter histograms for every tested pair, with up to 12 panels per page. |

The plotting script reads the saved tables and places all figures in the selected run's `Report_Figures` folder. A three-method run copies the four report and slide PNGs into `Submission/figures`. The all-pairs gallery stays with the run. An older jitter-only run retains its original three figures and gallery in its own folder.

Interval-jitter reference: Amarasingham A, Harrison MT, Hatsopoulos NG, Geman S (2012). *Conditional modeling and the jitter method of spike resampling*. Journal of Neurophysiology 107, 517–531. [DOI](https://doi.org/10.1152/jn.00633.2011)

Eggermont JJ (1994). *Neural interaction in cat primary auditory cortex. II. Effects of sound stimulation.* Journal of Neurophysiology 71, 246–270. [DOI](https://doi.org/10.1152/jn.1994.71.1.246)

Atencio CA, Schreiner CE (2013). *Auditory cortical local subnetworks are characterized by sharply synchronous activity.* Journal of Neuroscience 33, 18503–18514. [DOI](https://doi.org/10.1523/JNEUROSCI.2014-13.2013)
