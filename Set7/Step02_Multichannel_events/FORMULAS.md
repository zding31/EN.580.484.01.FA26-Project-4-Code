# Set 7 · Step 2 | Multichannel event reconstruction

## Run

From the project root, with NumPy, SciPy and Matplotlib installed, run the two commands in order. Extract the submission ZIP beside the existing `Set7_Stage1` directory. The input is `Set7_Stage1/Result/Step2_Input/set7_stage1.npz`. The second command draws the report figures. The other seven Python files in this stage are modules used by these two scripts.

~~~powershell
python Set7_Stage2/code/stage2.py
python Set7_Stage2/code/plot_step2_report.py
~~~

## Associate detections across contacts

For filtered voltage $v_c$ on contact $c$, the noise estimate is $\hat\sigma_c=\operatorname{median}_t|v_c(t)|/0.6745$. Within $\pm0.5$ ms of a local NEO detection, a strong extremum must exceed $5\hat\sigma_c$ in absolute voltage and satisfy the time and spatial extremum checks. The first-ring neighborhood includes connected contacts within $25\,\mu\mathrm m$.

For extremum $j$, scale its coordinates as $p_j=(x_j/25,\;y_j/25,\;t_j/0.25)$ using micrometres and milliseconds. A point $z$ moves toward the voltage-weighted local density mode according to

$$
w_j(z)=|v_j|\exp(-\|p_j-z\|^2),\qquad
z_{\rm new}=\frac{\sum_{j:\|p_j-z\|\le4}w_j(z)p_j}
                   {\sum_{j:\|p_j-z\|\le4}w_j(z)}.
$$

For a single stable mode with at most one trigger per contact, the strict association window is $0.25$ ms with a connected trigger footprint. The waveform-supported route extends the span to $0.50$ ms when a continuous same-polarity voltage component at $3\hat\sigma_c$ supports all triggers. The largest local absolute voltage peak identifies the representative detection. The default command records proposed second-ring links for inspection and excludes them from the final handoff.

## Align waveforms and extract features

For event $i$, let $W_i$ be its multichannel clip and $T$ its template. Using the selected contacts and the $[-0.4,0.6]$ ms fit window, select the translation

$$
\delta_i^*=\arg\min_{|\delta|\le0.2\,{\rm ms}}
\sqrt{\operatorname{mean}_{c,t}\!\left(\left[W_i(c,t+\delta)-T(c,t)\right]^2\right)}.
$$

The implementation tests shifts in tenths of one sample with Lanczos-windowed sinc interpolation. Four alignment landmarks are ranked by held-out median RMS within each channel. The lowest mean rank across eligible channels selected the voltage trough in the final run. After fitting, a common offset centers the updated template at the time centroid of $\sum_c|\Delta^2 T_c(t)|$ over the selected contacts.

Form $X$ from the aligned waveform values in the core window, retaining up to 100 contact–time features with highest across-event variance. For the centered matrix $X_c=U\Sigma V^\top$, the first three score columns are $(U\Sigma)_{:,1:3}$. Each exported representative contributes one event ID to its owner's pool in `Step3_Input`. Step 3 reads events with three finite scores.
