# Set 7 · Step 3 | Spike sorting

## Run

Use the same project root as Steps 1 and 2. Step 3 reads the Step 1 voltage file and the most recent completed Step 2 event pools. It imports alignment routines from `Set7_Stage2/code` and calls `pair_review.py` during the whole-array analysis.

~~~powershell
python Set7_Stage3/code/stage3.py
python Set7_Stage3/code/plot_stage3.py
~~~

## Cluster in local PC space

For a scout $z$ and fixed reference observations $x_j$ in three-dimensional PC space, Gaussian mean shift updates the scout as

$$
w_j=\exp\!\left(-\frac{\|z-x_j\|^2}{2\sigma^2}\right),\qquad
z_{\rm new}=\frac{\sum_jw_jx_j}{\sum_jw_j},\qquad
\sigma_k=5(1.10)^k\,\mu{\rm V},\quad k=0,1,\ldots
$$

At each iteration, scouts within one bandwidth of a surviving representative are combined. A surviving scout must move less than $0.001\,\mu{\rm V}$ for 25 consecutive iterations to settle. The bandwidth scan ends when one group remains.

A cluster with size $n$ and center $\mu$ can continue a track from the preceding scale when $|n'-n|/n<0.05$ and $\|\mu'-\mu\|<0.14\sigma_k$. The stability score is the number of linked scales. A split requires a score above 8 and at least 50 events in the selected subcluster. Eligible branches are recursively realigned and rescored.

## Compare candidate pairs across the array

Let $F_a,F_b$ be the two contact footprints. If $2|F_a\cap F_b|<\min(|F_a|,|F_b|)$ the pair is spatially distinct. For the remaining pairs, compare their mean templates over the union of their contacts and the core time window. Also refit their events in common PC space.

$$
Q_{ab}=\sqrt{\operatorname{mean}_{c,t}\!\left(\left[T_a(c,t)-T_b(c,t)\right]^2\right)},\qquad
O_{ab}=\frac{1-p_{\rm same}}{1-n_s/(n_a+n_b)}.
$$

For $O_{ab}$, $n_a,n_b$ are the two common-fit sample counts, $n_s$ is the smaller count, and $p_{\rm same}$ is the mean same-group nearest-neighbor vote for events in the smaller group in the first two common PCs. The query event is excluded. Tied neighbors contribute fractional votes. The index is normalized to expected mixing and can exceed one.

| Evidence | Stage 3 decision |
|---|---|
| Spatial separation or $Q_{ab}>25\,\mu{\rm V}$ | Distinct |
| Remaining pair with incomplete membership or undefined overlap | Insufficient evidence |
| $O_{ab}<0.05$ | Distinct |
| $Q_{ab}<5\,\mu{\rm V}$ and $O_{ab}>0.90$ | Merge candidate, subject to merge checks |
| $0.05\le O_{ab}<0.15$ | Test reassignment |
| Remaining pair | Ambiguous |

The output `Step4_Input` contains candidate units and final spike trains. The companion `pair_review` directory contains the pair evidence used in Step 4.
