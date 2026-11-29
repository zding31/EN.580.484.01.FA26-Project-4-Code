# Set 7 · Step 4 | Candidate-unit quality

## Run

From the same project root, run the following command after Step 3. It reads the latest completed whole-array export, evaluates QC, and then calls `plot_stage4.py` for that exact run. The default analysis uses `duplicate_review.py` for timing comparisons. The plotting script imports the shared style and PNG writer from `Set7_Stage3/code/plot_stage3.py`. To redraw an existing completed result, run `python Set7_Stage4/code/plot_stage4.py`.

~~~powershell
python Set7_Stage4/code/stage4.py --plot
~~~

## Waveforms and stability

Flatten all contacts and time samples of event $i$ to form $w_i$. Let $m$ be the pointwise median waveform. The event–template correlation is

$$
r_i=\frac{(w_i-\bar w_i)\cdot(m-\bar m)}
           {\|w_i-\bar w_i\|\,\|m-\bar m\|}.
$$

All event correlations must be defined and their median must be at least 0.80. The spatial footprint of the exported mean template $T$ has contact amplitudes $F_c=\max_t T_c(t)-\min_t T_c(t)$.

Divide the whole recording into three equal time intervals. Each third needs at least 10 spikes and each pair of epoch mean templates must have correlation at least 0.80. Let $A_e$ be the median event peak-to-peak voltage on the unit's overall peak contact during epoch $e$, and $F_e$ the vector of peak-to-peak amplitudes of the epoch mean template. The amplitude and multichannel footprint checks are

$$
\frac{\min_e A_e}{\max_e A_e}\ge0.50,\qquad
\min_{e<f}\frac{F_e\cdot F_f}{\|F_e\|\|F_f\|}\ge0.90.
$$

A change in peak contact triggers review unless the epoch templates meet the correlation threshold and the original peak contact retains at least 90% of each supported epoch's maximum amplitude. Amplitude panels display an epoch median only for thirds meeting the minimum spike count.

## Spike timing

For ordered final spike times $t_i$ in seconds, $\mathrm{ISI}_i=1000(t_{i+1}-t_i)$ in ms. With $N\ge2$ spikes, the observed refractory-violation fraction is

$$
f_{\rm RP}=\frac{\sum_{i=1}^{N-1}\mathbf{1}\{\mathrm{ISI}_i<2\,{\rm ms}\}}{N-1}.
$$

A zero interval or any positive interval below 2 ms triggers review. An interval of exactly 2 ms is outside the violation count. For the autocorrelogram, each bar counts ordered pairs of distinct events:

$$
H_k=\sum_{i\ne j}\mathbf{1}\{1000(t_j-t_i)\text{ falls in bin }k\}.
$$

The bin width is 1 ms and the centers run from −50 to +50 ms. Distinct events with identical timestamps contribute to the central bin. The refractory fraction uses the exact adjacent intervals.

## Pair separation and final classification

Use the Step 3 definitions of the footprint, template RMS $Q_{ab}$ and common-PC overlap $O_{ab}$. A pair passes if its footprints satisfy the spatial rule, its verified templates give $Q_{ab}>25\,\mu{\rm V}$, or its verified common-fit membership and valid scores give $O_{ab}<0.05$. Other surviving pairs remain uncertain.

$$
\mathrm{putative\ single\ unit}(u)
\iff \bigl[\text{all unit QC checks pass}\bigr]\ \land\
     \bigl[\text{all pairs involving }u\text{ are distinct}\bigr].
$$
