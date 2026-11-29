"""Make report, slide and supplementary CCH figures from a completed Set 7 Step 8 run."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MaxNLocator

from stage8 import STAGE, table


BLUE, ORANGE, INK = "#216da1", "#b64a23", "#334754"
NEUTRAL, BAND = "#dce3e8", "#c9deeb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.weight": "normal", "text.color": "black",
    "figure.titlesize": 18, "figure.titleweight": "bold", "figure.labelsize": 12,
    "axes.titlesize": 14, "axes.titleweight": "normal", "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def read_result(run):
    if run is None:
        runs = sorted((STAGE/"Result").glob("*_Set7_pairs/run_summary.json"))
        if not runs:
            raise FileNotFoundError("Run stage8.py to save the correlograms first.")
        run = runs[-1].parent
    meta = json.loads((run/"run_summary.json").read_text(encoding="utf-8"))
    rows = table(run/"pair_summary.csv")
    keys = [(r["unit_a"], r["unit_b"]) for r in rows]
    if (meta["dataset"] != "Set7" or len(rows) != meta["n_pairs"]
            or len(keys) != len(set(keys)) or set(keys) != set(combinations(meta["units"], 2))
            or sum(int(r["correlated"]) for r in rows) != meta["n_correlated_pairs"]):
        raise ValueError("Pair summary and unit cohort disagree.")
    hist = defaultdict(list)
    cols = ("lag_ms", "observed_count", "jitter_expected_count", "jitter_pointwise_low", "jitter_pointwise_high")
    for r in table(run/"correlograms.csv"):
        hist[(r["unit_a"], r["unit_b"])].append(tuple(float(r[k]) for k in cols))
    grid = np.arange(-meta["max_lag_center_ms"], meta["max_lag_center_ms"]+1, meta["bin_ms"])
    if set(hist) != set(keys):
        raise ValueError("Missing or unexpected correlogram pairs.")
    arrays = {key: np.asarray(values).T for key, values in hist.items()}
    for key, row in zip(keys, rows):
        lag, counts, expected, lo, hi = arrays[key]
        if (not np.array_equal(lag, grid) or not np.isfinite(arrays[key]).all()
                or np.any(counts < 0) or np.any(lo > hi) or np.any(expected < 0)
                or counts.sum() != int(row["cch_total"])):
            raise ValueError(f"Inconsistent saved correlogram for {key}")
    return run, meta, rows, arrays


def pair_key(row):
    return row["unit_a"], row["unit_b"]


def read_method_curves(run, filename, columns, grid, pairs):
    curves = defaultdict(list)
    for row in table(run / filename):
        curves[pair_key(row)].append(tuple(float(row[col]) for col in ("lag_ms", *columns)))
    if curves.keys() != pairs:
        raise ValueError(f"{filename} and pair_summary.csv list different pairs.")
    result = {}
    for key, values in curves.items():
        curve = np.asarray(sorted(values)).T
        if not np.array_equal(curve[0], grid) or not np.isfinite(curve).all():
            raise ValueError(f"Invalid lag grid or nonfinite values in {filename} for {key}.")
        result[key] = curve
    return result


def read_comparison(run, meta, primary, jitter):
    comparison = table(run / "method_comparison.csv")
    pairs = set(jitter)
    if len(comparison) != len(pairs) or {pair_key(r) for r in comparison} != pairs:
        raise ValueError("method_comparison.csv and pair_summary.csv list different pairs.")
    shift = read_method_curves(run, "shift_predictor_cch.csv",
                               ("same_trial_count", "cross_trial_expected_count", "same_minus_cross_count"),
                               next(iter(jitter.values()))[0], pairs)
    half = round(meta["covariance_max_lag_ms"] / meta["covariance_bin_ms"])
    cov = read_method_curves(run, "covariance_cch.csv",
                             ("observed_binary_pairs", "poisson_expected_pairs",
                              "count_deviation_3sd_limit", "two_bin_direction"),
                             np.arange(-half, half + 1) * meta["covariance_bin_ms"], pairs)
    primary_by_pair = {pair_key(r): r for r in primary}
    totals = Counter()
    for r in comparison:
        key = pair_key(r)
        j = primary_by_pair[key]
        _, observed, predicted, residual = shift[key]
        _, binary_count, baseline, limit, direction = cov[key]
        same = int(r["same_peak_channel"])
        candidate = int(r["covariance_screen_candidate"])
        if (int(r["jitter_pass"]) != int(j["correlated"])
                or not np.isclose(float(r["jitter_p_holm"]), float(j["p_holm"]))
                or int(r["shift_pass"]) != (float(r["shift_p_holm"]) <= meta["alpha"])
                or np.any(observed < 0) or np.any(predicted < 0)
                or not np.allclose(observed - predicted, residual)
                or np.any(binary_count < 0) or np.any(baseline < 0) or np.any(limit < 0)
                or not np.isin(direction, [-1, 0, 1]).all()
                or int(r["covariance_excess"]) != np.any(direction > 0)
                or int(r["covariance_deficit"]) != np.any(direction < 0)
                or candidate != np.any(direction) or same != (r["peak_channel_a"] == r["peak_channel_b"])):
            raise ValueError(f"Saved decisions and curves disagree for {key}.")
        totals.update(pairs=1, jitter_holm_pass=int(r["jitter_pass"]), shift_holm_pass=int(r["shift_pass"]),
                      covariance_candidates=candidate, same_peak_pairs=same,
                      same_peak_covariance_candidates=same * candidate)
    if any(meta["method_counts"][k] != v for k, v in totals.items()):
        raise ValueError("Method totals disagree with run_summary.json.")
    return comparison, shift, cov


def save(fig, folder, filename, title):
    fig.suptitle(f"Set 7 | Stage 8 | {title}")
    try:
        fig.savefig(folder/filename, dpi=220, facecolor="white")
    finally:
        plt.close(fig)


def workflow(out, meta):
    if "method_counts" in meta:
        steps = [
            ("Select accepted units", f"{len(meta['units'])} Step 4 units with full-recording spike trains"),
            ("Form all unit pairs", f"{meta['n_pairs']} unique pairs on a shared recording clock"),
            ("Construct cross-correlograms", "Count spike pairs by the time between their spikes"),
            ("Test timing against two controls", "Use interval jitter and a tone-matched shift predictor"),
            ("Screen the same pairs for adjacent bins", "Flag two bins beyond the same 3 SD limit"),
            ("Summarize pairwise evidence", "Report Holm decisions and exploratory candidates"),
        ]
    else:
        steps = [
            ("Select accepted units", f"{len(meta['units'])} full-recording spike trains from Step 4"),
            ("Form all unit pairs", f"{meta['n_pairs']} distinct pairs from the Step 7 cohort"),
            ("Count spike-time differences", f"{meta['bin_ms']} ms bins centered from −{meta['max_lag_center_ms']} to +{meta['max_lag_center_ms']} ms"),
            ("Estimate chance coincidences", f"Jitter target spikes within fixed {meta['jitter_interval_ms']} ms intervals"),
            ("Test each correlogram", "Compare the largest excess or deficit with the jitter null"),
            ("Identify correlated pairs", f"Apply Holm correction across {meta['n_pairs']} pairs"),
        ]
    fig, ax = plt.subplots(figsize=(6.8, 5.9), layout="constrained")
    renderer = fig.canvas.get_renderer()
    fonts = FontProperties(size=14, weight="bold"), FontProperties(size=11)
    width = 20 + 72/fig.dpi * max(renderer.get_text_width_height_descent(txt, font, False)[0]
                                  for step in steps for txt, font in zip(step, fonts))
    height, pitch = 42, 57
    ax.set(xlim=(-10, width+10), ylim=(-height/2-5, (len(steps)-1)*pitch+height/2+5), aspect="equal")
    ax.axis("off")
    for j, (name, detail) in enumerate(steps):
        y = (len(steps)-1-j)*pitch
        ax.add_patch(FancyBboxPatch((0, y-height/2), width, height, boxstyle="round,pad=0,rounding_size=7",
                                    facecolor="white", edgecolor="black", linewidth=1.2))
        ax.text(width/2, y+8, name, ha="center", va="center", fontproperties=fonts[0])
        ax.text(width/2, y-9, detail, ha="center", va="center", fontproperties=fonts[1])
        if j+1 < len(steps):
            ax.annotate("", xy=(width/2, y-pitch+height/2), xytext=(width/2, y-height/2),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
    save(fig, out, "Fig1_workflow.png", "Processing workflow")


def short(uid):
    return uid.removeprefix("Set7_")


def pair_map(out, meta, rows):
    units = meta["units"]
    index = {u: i for i, u in enumerate(units)}
    matrix = np.full((len(units), len(units)), np.nan)
    for row in rows:
        value = 0
        if int(row["correlated"]):
            value = 1 if row["extremum"] == "excess" else -1
        matrix[index[row["unit_b"]], index[row["unit_a"]]] = value
    cmap = ListedColormap([BLUE, NEUTRAL, ORANGE]).with_extremes(bad="white")
    fig, ax = plt.subplots(figsize=(9, 8.2), layout="constrained")
    ax.imshow(matrix, cmap=cmap, norm=BoundaryNorm([-1.5, -.5, .5, 1.5], 3), interpolation="nearest")
    ticks = np.arange(len(units))
    ax.set_xticks(ticks, list(map(short, units)), rotation=55, ha="right")
    ax.set_yticks(ticks, list(map(short, units)))
    ax.set_xticks(np.arange(len(units)+1)-.5, minor=True)
    ax.set_yticks(np.arange(len(units)+1)-.5, minor=True)
    ax.grid(which="minor", color="white", lw=.8)
    ax.tick_params(which="both", length=0)
    ax.set(xlabel="Reference unit A", ylabel="Target unit B")
    ax.set_title(f"{meta['n_correlated_pairs']} of {meta['n_pairs']} pairs passed Holm correction "
                 f"(α = {meta['alpha']:g})", pad=10)
    key = [Patch(color=c, label=s) for c,s in [(ORANGE, "Excess"), (BLUE, "Deficit"), (NEUTRAL, "Did not pass")]]
    ax.legend(handles=key, loc="upper right", frameon=False)
    save(fig, out, "Fig2_pair_overview.png", "Temporal correlations across unit pairs")


def histogram_legend():
    return [Patch(facecolor=INK, label="Observed count"),
            Line2D([], [], color=BLUE, lw=1.7, label="Jitter mean"),
            Patch(facecolor=BAND, label="95% pointwise jitter interval")]


def style_axes(ax, *, grid_axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#e7ecf0", lw=.65)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#95a5af")
    ax.tick_params(length=3, color="#95a5af")


def comparison_overview(out, meta, rows, cov):
    stats = meta["method_counts"]
    units = meta["units"]
    n = len(rows)
    fig = plt.figure(figsize=(12.8, 7.5))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.35, 1), height_ratios=(1, 1),
                            left=.075, right=.96, top=.86, bottom=.19, hspace=.72, wspace=.42)
    ax = fig.add_subplot(grid[:, 0])
    index = {u: i for i, u in enumerate(units)}
    matrix = np.full((len(units), len(units)), np.nan)
    same_channel = []
    peaks = Counter()
    for row in rows:
        key = pair_key(row)
        a, b = (index[u] for u in key)
        status = int(row["covariance_excess"]) + 2 * int(row["covariance_deficit"])
        matrix[a, b] = matrix[b, a] = status
        if int(row["same_peak_channel"]):
            same_channel.extend([(a, b), (b, a)])
        if status:
            _, count, _, _, direction = cov[key]
            peaks[min(4, int(count[direction != 0].max()))] += 1

    colors = [NEUTRAL, ORANGE, BLUE, "#775284"]
    cmap = ListedColormap(colors).with_extremes(bad="white")
    ax.imshow(matrix, cmap=cmap, vmin=-.5, vmax=3.5, interpolation="nearest")
    if same_channel:
        x, y = zip(*same_channel)
        ax.scatter(x, y, s=37, facecolors="none", edgecolors=INK, lw=1.15)
    ticks = np.arange(len(units))
    names = [short(uid) for uid in units]
    ax.set_xticks(ticks, names, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_yticks(ticks, names)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(np.arange(len(units)+1)-.5, minor=True)
    ax.grid(which="minor", color="white", lw=.7)
    ax.tick_params(which="both", length=0, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.set_title("A   Covariance screen by unit pair", loc="left", pad=9)
    labels = ["No candidate", "Excess", "Deficit", "Both signs"]
    handles = [Patch(color=colors[i], label=labels[i]) for i in range(4) if np.any(matrix == i)]
    if same_channel:
        handles.append(Line2D([], [], ls="", marker="o", markerfacecolor="none",
                              markeredgecolor=INK, label="Same peak channel"))
    pos = ax.get_position()
    fig.legend(handles=handles, ncol=min(3, len(handles)), frameon=False, loc="upper center",
               bbox_to_anchor=(pos.x0+pos.width/2, .091), handlelength=1.2, columnspacing=1.3)

    outcome = fig.add_subplot(grid[0, 1])
    names = ["Interval jitter", "Shift predictor", "Two-bin screen"]
    counts = [stats["jitter_holm_pass"], stats["shift_holm_pass"], stats["covariance_candidates"]]
    style_axes(outcome, grid_axis="x")
    bars = outcome.barh(names, counts, height=.50, color=[BLUE, BLUE, ORANGE])
    for bar, count, color in zip(bars, counts, [BLUE, BLUE, ORANGE]):
        if count == 0:
            outcome.plot(0, bar.get_y()+bar.get_height()/2, "o", ms=4.5, color=color, clip_on=False)
    outcome.bar_label(bars, labels=[f"{v}/{n}" for v in counts], padding=5, fontsize=10)
    outcome.invert_yaxis()
    outcome.set_xlim(0, max(1, *counts)*1.31)
    outcome.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    outcome.set_xlabel("Unit pairs")
    outcome.set_title("B   Holm passes and screen candidates", loc="left", pad=9)

    support = fig.add_subplot(grid[1, 1])
    bins = list(range(0 if peaks[0] else 1, 5))
    heights = [peaks[k] for k in bins]
    style_axes(support)
    bars = support.bar(range(len(bins)), heights, width=.62, color="#7695ab")
    support.bar_label(bars, padding=3, fontsize=10)
    support.set_xticks(range(len(bins)), [str(k) if k < 4 else "4+" for k in bins])
    support.set(xlabel=f"Largest count in a marked {meta['covariance_bin_ms']:g} ms bin",
                ylabel="Candidate pairs", ylim=(0, max(1, *heights)*1.24))
    support.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    support.set_title("C   Counts supporting candidates", loc="left", pad=9)
    same, hits = stats["same_peak_pairs"], stats["same_peak_covariance_candidates"]
    other = stats["covariance_candidates"]-hits
    pos = support.get_position()
    fig.text(pos.x0+pos.width/2, .059, f"Candidates among pairs with the same peak channel: {hits}/{same}"
             f"\nDifferent peak channels: {other}/{n-same}", fontsize=10, ha="center")
    save(fig, out, "Fig2_pair_overview.png", f"Pairwise spike timing across {len(units)} units")


def comparison_examples(rows, cov):
    candidates = [r for r in rows if int(r["covariance_screen_candidate"])]
    chosen = []
    if candidates:
        def support_order(r):
            _, count, _, _, direction = cov[pair_key(r)]
            marked = count[direction != 0]
            return (not int(r["same_peak_channel"]), marked.sum(), marked.max(), pair_key(r))

        chosen.append(min(candidates, key=support_order))
    for method in ("shift", "jitter"):
        remaining = [r for r in rows if r not in chosen]
        if remaining and len(chosen) < 2:
            chosen.append(min(remaining, key=lambda r: (float(r[f"{method}_p_pair"]), pair_key(r))))
    return chosen


def count_histogram(ax, data, method, *, window=None):
    """Draw the saved count scale. A zoom selects bins and leaves their heights intact."""
    lag, count, expected = data[:3]
    width = lag[1]-lag[0]
    if window is not None:
        select = (lag >= window[0]) & (lag <= window[1])
        data = data[:, select]
        lag, count, expected = data[:3]
    style_axes(ax)
    top = max(1, count.max(), expected.max())
    if method == "jitter":
        low, high = data[3:]
    elif method == "covariance":
        limit, direction = data[3:]
        low, high = np.maximum(0, expected-limit), expected+limit
    if method != "shift":
        ax.fill_between(lag, low, high, step="mid", color=BAND, alpha=.72, lw=0, zorder=1)
        top = max(top, high.max())
    ax.bar(lag, count, width=.84*width, color=INK, lw=0, zorder=2)
    ax.plot(lag, expected, color=BLUE, lw=1.4, zorder=3)
    if method == "covariance":
        marked = direction != 0
        # Draw the marker above the bar (including a zero-count deficit).
        ax.scatter(lag[marked], count[marked], marker="^", color=ORANGE, s=29,
                   edgecolor="white", lw=.45, clip_on=False, zorder=4)
    if lag[0] <= 0 <= lag[-1]:
        ax.axvline(0, ls=":", lw=.8, color="#667681", zorder=1.5)
    ax.set(xlim=(lag[0]-width/2, lag[-1]+width/2), ylim=(0, 1.18*top))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=4))
    if window is None:
        ax.set_xticks(np.linspace(lag[0], lag[-1], 5))
    else:
        ax.set_xticks(lag[::2])


def count_key():
    return [Patch(color=INK, label="Observed pairs"),
            Line2D([], [], color=BLUE, lw=1.5, label="Expected pairs"),
            Patch(facecolor=BAND, label="Reference limits"),
            Line2D([], [], ls="", marker="^", color=ORANGE, label="Screened bin")]


def report_examples(out, meta, examples, jitter, shift, cov):
    fig = plt.figure(figsize=(12.8 if len(examples) > 1 else 8.3, 8.8))
    grid = fig.add_gridspec(4, 1+len(examples), left=.04, right=.97, top=.84, bottom=.12,
                            width_ratios=[1.06]+[2.45]*len(examples), height_ratios=(.34, 1, 1, 1),
                            hspace=.60, wspace=.23)
    fig.legend(handles=count_key(), ncol=4, loc="upper center", bbox_to_anchor=(.5, .93),
               frameon=False, handlelength=1.45, columnspacing=1.9)
    bin_ms = meta["bin_ms"]
    methods = [
        ("A   Interval jitter", f"Full recording · {bin_ms:g} ms bins", "Pointwise 95% limits", "jitter", jitter),
        ("B   Shift predictor", f"Tone trials · {bin_ms:g} ms bins", "Tone-matched predictor", "shift", shift),
        ("C   Two-bin screen", f"Full recording · {meta['covariance_bin_ms']:g} ms bins", "Poisson ±3 SD limits",
         "covariance", cov),
    ]
    for col, row in enumerate(examples, 1):
        key = pair_key(row)
        ax = fig.add_subplot(grid[0, col])
        ax.axis("off")
        ax.text(.5, .90, " / ".join(short(uid) for uid in key), transform=ax.transAxes,
                ha="center", va="center", fontsize=14)
        channels = (f"Same peak channel · CH{row['peak_channel_a']}" if int(row["same_peak_channel"]) else
                    f"CH{row['peak_channel_a']} and CH{row['peak_channel_b']}")
        ax.text(.5, .09, channels, transform=ax.transAxes, ha="center", va="center", fontsize=10)
        for i, (name, timing, limits, method, curves) in enumerate(methods, 1):
            if col == 1:
                label = fig.add_subplot(grid[i, 0])
                label.axis("off")
                for y, text, size in [(.68, name, 14), (.45, timing, 10), (.29, limits, 10)]:
                    label.text(0, y, text, va="center", fontsize=size, transform=label.transAxes)
            chart = fig.add_subplot(grid[i, col])
            count_histogram(chart, curves[key], method)
            if method == "covariance":
                n_marked = np.count_nonzero(curves[key][-1])
                detail = f"Candidate · {n_marked} marked bins" if n_marked else "No candidate"
            else:
                pvalue = float(row[f"{method}_p_holm"])
                detail = f"Holm p = {pvalue:.4g}" + (" · passed" if int(row[f"{method}_pass"]) else "")
            chart.set_title(detail, loc="left", fontsize=11, pad=3)
            if col == 1:
                chart.set_ylabel("Pair count")
    fig.supxlabel("Lag (ms)", y=.057)
    fig.text(.5, .026, f"Positive lags place the second unit after the first. Each panel has its own count scale."
             f" Holm decisions use α = {meta['alpha']:g}.", ha="center", fontsize=10)
    save(fig, out, "Fig3_pair_examples.png", "Cross-correlograms of example pairs")


def example_slide(out, meta, row, cov):
    key = pair_key(row)
    data = cov[key]
    lag, count, expected, _, direction = data
    candidate = bool(int(row["covariance_screen_candidate"]))
    center = (float(row["covariance_candidate_lag_ms"]) if candidate else
              lag[np.argmax(np.abs(count-expected))])
    # Nine adjacent bins keep the two-bin criterion visible, even at a lag boundary.
    n = min(9, len(lag))
    start = int(np.clip(np.argmin(np.abs(lag-center))-n//2, 0, len(lag)-n))
    window = lag[start], lag[start+n-1]
    width = meta["covariance_bin_ms"]
    fig = plt.figure(figsize=(12.8, 7.2))
    grid = fig.add_gridspec(2, 2, left=.072, right=.965, top=.815, bottom=.14,
                            width_ratios=(1.43, 1), height_ratios=(1.38, .85), wspace=.32, hspace=.70)
    fig.legend(handles=count_key(), ncol=4, loc="upper center", bbox_to_anchor=(.5, .93),
               frameon=False, handlelength=1.45, columnspacing=1.9)
    full = fig.add_subplot(grid[:, 0])
    count_histogram(full, data, "covariance")
    for boundary in (window[0]-width/2, window[1]+width/2):
        full.axvline(boundary, color=ORANGE, ls="--", lw=1, zorder=3)
    full.set_title("A   Whole-recording covariance screen", loc="left", pad=9)
    full.set(xlabel="Lag (ms)", ylabel=f"Spike-pair count per {width:g} ms")

    zoom = fig.add_subplot(grid[0, 1])
    count_histogram(zoom, data, "covariance", window=window)
    zoom.set_title("B   Expanded lag window", loc="left", pad=9)
    zoom.set(xlabel="Lag (ms)", ylabel="Pair count")

    tests = fig.add_subplot(grid[1, 1])
    style_axes(tests, grid_axis="x")
    tests.set_title("C   Holm tests for this pair", loc="left", pad=9)
    tests.set_yticks([0, 1], ["Interval jitter", "Shift predictor"])
    tests.set(xlim=(-.015, 1.06), ylim=(1.65, -.70), xlabel="Holm-adjusted p")
    tests.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    alpha = meta["alpha"]
    tests.axvline(alpha, ls="--", color="#667681", lw=1.1)
    for y, method in enumerate(("jitter", "shift")):
        p = float(row[f"{method}_p_holm"])
        tests.plot(p, y, "o", ms=7, color=BLUE, zorder=3)
        align, dx = ("right", -8) if p > .82 else ("left", 8)
        tests.annotate(f"{p:.4g}", (p, y), xytext=(dx, 0), textcoords="offset points",
                       ha=align, va="center", fontsize=10)
    in_view = (lag >= window[0]) & (lag <= window[1]) & (direction != 0)
    if np.count_nonzero(in_view) == 2:
        detail = " and ".join(f"{x:g} at {t:+g} ms" for x, t in zip(count[in_view], lag[in_view]))
        note = f"Marked bin counts: {detail}."
    else:
        note = f"{np.count_nonzero(direction)} bins meet the screen across the full lag range."
    fig.text(.5, .037, f"{note}   Dashed lines in A delimit B. The dashed line in C marks α = {alpha:g}.",
             ha="center", fontsize=10)
    save(fig, out, "Slide_pair_examples.png", "Spike timing in " + " / ".join(short(u) for u in key))


def panel(ax, row, data, compact=False):
    key = row["unit_a"], row["unit_b"]
    lag, count, expected, lo, hi = data[key]
    width = lag[1]-lag[0]
    ax.fill_between(lag, lo, hi, step="mid", color=BAND, linewidth=0)
    ax.bar(lag, count, width=width*.86, color=INK, linewidth=0)
    ax.plot(lag, expected, color=BLUE, lw=1.3)
    ax.axvline(0, lw=.8, color=".45", ls=":", zorder=0)
    ax.set(xlim=(lag[0]-width/2,lag[-1]+width/2), ylim=(0,max(1, np.max([count,expected,hi]))*1.14))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.spines[["top","right"]].set_visible(False)
    status = int(row["correlated"])
    if status:
        k = np.flatnonzero(lag == float(row["extremum_lag_ms"]))[0]
        ax.scatter(lag[k], count[k], s=35, color=ORANGE, zorder=4, clip_on=False)
    label = f"{short(key[0])} → {short(key[1])}"
    detail = "Passed Holm" if status else "Did not pass Holm"
    ax.set_title(f"{label}   |   adjusted p = {float(row['p_holm']):.3g}" if compact else
                 f"{label}   |   {detail} (adjusted p = {float(row['p_holm']):.3g})",
                 fontsize=10 if compact else 13, loc="left")


def selected_rows(rows):
    ranked = sorted(rows, key=lambda r: (float(r["p_pair"]), -float(r["max_abs_count_difference"]),
                                         r["unit_a"], r["unit_b"]))
    passed = [row for row in ranked if int(row["correlated"])]
    examples = []
    for direction in ("excess", "deficit"):
        match = next((row for row in passed if row["extremum"] == direction), None)
        if match is not None:
            examples.append(match)
    for row in ranked:
        if row not in examples and len(examples) < 2:
            examples.append(row)
    return examples


def histogram_pages(out, rows, data, *, gallery):
    per_page = 12 if gallery else 2
    for start in range(0, len(rows), per_page):
        group = rows[start:start+per_page]
        cols = min(3 if gallery else 2, len(group))
        nrows = (len(group)+cols-1)//cols
        size = (12, 2.5*nrows+1.65) if gallery else (12.8, 5.4)
        fig, axes = plt.subplots(nrows, cols, figsize=size, squeeze=False)
        fig.subplots_adjust(left=.084, right=.977, top=.880 if gallery else .77,
                            bottom=.087 if nrows>1 else .18, wspace=.24, hspace=.55)
        for ax,row in zip(axes.flat, group):
            panel(ax, row, data, compact=gallery)
        for ax in list(axes.flat)[len(group):]:
            ax.set_visible(False)
        fig.legend(handles=histogram_legend(), loc="upper center", bbox_to_anchor=(.5,.944 if gallery else .90),
                   ncol=3, frameon=False)
        fig.supxlabel("Lag (ms)   |   Positive lags place target B after reference A", y=.018)
        fig.supylabel("Spike-pair count", x=.009)
        page = start//per_page+1
        if gallery:
            save(fig, out, f"CCH_page_{page:02d}.png", f"Whole-recording interval jitter | Page {page}")
        else:
            save(fig, out, "Slide_pair_examples.png", "Example cross-correlograms")


def publish_copy(source, folder):
    """Replace only this named figure; leave an existing copy intact if the write fails."""
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
    try:
        shutil.copyfile(source, temp)
        temp.replace(folder/source.name)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Use a specific Step 8 result (default: latest)")
    args = parser.parse_args()
    run, meta, rows, data = read_result(args.run)
    dest = run/"Report_Figures"
    submission = STAGE/"Submission"/"figures"
    multi_method = "method_counts" in meta
    if not multi_method and any((run/name).exists() for name in
                                ("method_comparison.csv", "shift_predictor_cch.csv", "covariance_cch.csv")):
        raise ValueError("Comparison tables are present but method_counts is missing from run_summary.json.")
    publish_submission = multi_method or not (submission/"Fig3_pair_examples.png").exists()
    with TemporaryDirectory(dir=run) as tmp:
        out = Path(tmp)
        gallery = out/"All_pairs"
        gallery.mkdir()
        workflow(out, meta)
        if multi_method:
            comparison, shift, cov = read_comparison(run, meta, rows, data)
            examples = comparison_examples(comparison, cov)
            comparison_overview(out, meta, comparison, cov)
            report_examples(out, meta, examples, data, shift, cov)
            example_slide(out, meta, examples[0], cov)
        else:
            pair_map(out, meta, rows)
            histogram_pages(out, selected_rows(rows), data, gallery=False)
        histogram_pages(gallery, rows, data, gallery=True)
        for file in sorted(out.glob("*.png")):
            publish_copy(file, dest)
            if publish_submission:
                publish_copy(file, submission)
        for file in sorted(gallery.glob("*.png")):
            publish_copy(file, dest/"All_pairs")
    print(f"Report figures and all-pairs gallery: {dest}")
    if publish_submission:
        print(f"Report/slide PNGs: {submission}")
    else:
        print("Jitter-only figures saved in this run. Submission contains a three-method figure set.")


if __name__ == "__main__":
    main()
