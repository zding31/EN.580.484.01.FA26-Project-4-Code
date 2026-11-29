"""Plot the Set 7 Stage 4 workflow, unit outcomes and QC evidence for reports and slides."""

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from duplicate_review import timing

STAGE = Path(__file__).resolve().parents[1]
# Use the same Agg backend, typography, palette and PNG writer as Stage 3.
sys.path.insert(0, str(STAGE.parent / "Set7_Stage3" / "code"))
from plot_stage3 import BLUE, GRAY, GREEN, ORANGE, plt, read_csv, write_figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MaxNLocator


REASONS = {
    "unresolved_pair": "Unresolved neighbor",
    "variable_or_undefined_waveform": "Variable / undefined waveform",
    "short_or_undefined_isi": "Short / undefined ISI",
    "undefined_isi": "Too few spikes for an ISI",
    "positive_refractory_violation": "Positive sub-refractory ISI",
    "zero_lag_events": "Identical spike timestamps",
    "insufficient_epoch_evidence": "Insufficient epoch evidence",
    "peak_channel_change": "Peak contact changed",
    "epoch_template_change": "Epoch template changed",
    "epoch_amplitude_change": "Amplitude changed / undefined",
    "epoch_footprint_change": "Spatial footprint changed / undefined",
}


def save(fig, path, title):
    fig.suptitle(f"Set 7 | Stage 4 | {title}")
    try:
        write_figure(fig, path)
    finally:
        plt.close(fig)


def workflow_figure(out, meta, curated):
    counts = Counter(r["status"] for r in curated)
    steps = (
        ("Stage 3 candidate units", f"{len(curated):,} candidates with waveforms and spike times"),
        ("Waveform and spatial footprint", "Compare waveform shape and amplitude across contacts"),
        ("Stability over time", "Compare templates and amplitudes across recording thirds"),
        ("Refractory-period check", f"Count final spike intervals shorter than {meta['refractory_ms']:g} ms"),
        ("Pairwise cluster separation", "Compare footprints, template RMS and common-PC overlap"),
        ("Unit classification", f"{counts['putative_single_unit']:,} putative single units  |  "
                                f"{counts['uncertain']:,} uncertain"),
    )
    # Match Stage 3's six-box figure in point units, including font metrics and arrow spacing.
    fig, ax = plt.subplots(figsize=(6.8, 5.9), constrained_layout=True)
    renderer = fig.canvas.get_renderer()
    name_font = FontProperties(size=14, weight="bold")
    detail_font = FontProperties(size=11)
    widest = max(renderer.get_text_width_height_descent(line, font, False)[0]
                 for name, detail in steps for line, font in ((name, name_font), (detail, detail_font)))
    width = widest * 72 / fig.dpi + 20
    height, gap = 42, 15
    pitch = height + gap
    ax.set(xlim=(-10, width + 10), ylim=(-height/2 - 5, (len(steps)-1)*pitch + height/2 + 5),
           aspect="equal")
    ax.axis("off")
    for i, (name, detail) in enumerate(steps):
        y = (len(steps) - 1 - i) * pitch
        ax.add_patch(FancyBboxPatch((0, y-height/2), width, height,
                     boxstyle="round,pad=0,rounding_size=7", facecolor="white", edgecolor="black", linewidth=1.2))
        ax.text(width/2, y+8, name, ha="center", va="center", fontproperties=name_font)
        ax.text(width/2, y-9, detail, ha="center", va="center", fontproperties=detail_font)
        if i < len(steps)-1:
            ax.annotate("", xy=(width/2, y-height/2-gap), xytext=(width/2, y-height/2),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
    save(fig, out / "Fig1_workflow.png", "Processing workflow")


def count_bars(ax, labels, counts, colors, xlabel, denominator=None):
    positions = np.arange(len(labels))
    bars = ax.barh(positions, counts, height=.6, color=colors)
    ax.set_yticks(positions, labels)
    ax.invert_yaxis()
    axis_max = max(1, max(counts, default=0))
    ax.set(xlim=(0, axis_max * (1.48 if denominator else 1.22)), xlabel=xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    values = [f"{n:,}  ({n/denominator:.1%})" if denominator else f"{n:,}" for n in counts]
    ax.bar_label(bars, labels=values, padding=4, fontsize=11)
    ax.tick_params(axis="y", length=0)
    ax.spines[["right", "top"]].set_visible(False)


def outcomes_figure(rows, out):
    # Each candidate occurs once in the 2-by-2 combination of the pair and unit checks.
    groups = Counter()
    for row in rows:
        pair_flag = int(row["unresolved_pairs"]) > 0
        unit_flag = bool(row["unit_review_reasons"])
        expected = "uncertain" if pair_flag or unit_flag else "putative_single_unit"
        if row["curation_status"] != expected:
            raise ValueError(f"{row['unit_id']}: QC flags and automated curation disagree")
        groups[pair_flag, unit_flag] += 1
    passed = groups[False, False]
    separate = passed + groups[False, True]
    total = len(rows)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 5.3), constrained_layout=True)
    count_bars(left, ["Stage 3 candidates", "Distinct from all others", "Passed all QC"],
               [total, separate, passed], [GRAY, BLUE, GREEN], "Candidate units", total)
    left.set_title("A   From candidates to putative single units", loc="left")
    count_bars(right, ["Pair separation only", "Unit QC only", "Both"],
               [groups[True, False], groups[False, True], groups[True, True]],
               [BLUE, ORANGE, GRAY], "Uncertain units")
    right.set_title(f"B   Why {total-passed:,} units remain uncertain", loc="left")
    save(fig, out / "Fig2_unit_outcomes.png", "Outcome of automated unit selection")


def cluster_event_figure(rows, out):
    # Each Step 4 spike is one event assigned to this final Stage 3 candidate.
    ranked = sorted(rows, key=lambda row: (-int(row["spikes"]), row["unit_id"]))
    counts = np.array([int(row["spikes"]) for row in ranked])
    passed = np.array([row["curation_status"] == "putative_single_unit" for row in ranked])
    fig, (size, qc) = plt.subplots(1, 2, figsize=(13.2, 5.5), width_ratios=(1.65, 1),
                                   constrained_layout=True)
    size.bar(np.arange(1, len(rows)+1), counts, width=.88, color=np.where(passed, GREEN, GRAY),
             linewidth=0)
    size.set(xlim=(.25, len(rows)+.75), ylim=(0, max(1, counts.max())*1.07),
             xlabel="Candidate rank by event count", ylabel="Assigned events per candidate")
    size.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    size.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    size.set_title(f"A   Event counts across {len(rows)} candidates", loc="left")
    handles = []
    for label, color, values in (("Passed all QC", GREEN, counts[passed]),
                                 ("Uncertain", GRAY, counts[~passed])):
        if values.size:
            handles.append(Patch(facecolor=color, label=f"{label} (n = {values.size}, median {np.median(values):g})"))
    size.legend(handles=handles, frameon=False, loc="upper right")

    # A candidate may have several flags, but contributes at most once to each reason.
    distinct = [row for row in ranked if int(row["unresolved_pairs"]) == 0]
    flagged = [row for row in distinct if row["curation_status"] == "uncertain"]
    reasons = Counter(reason for row in flagged
                      for reason in set(row["unit_review_reasons"].split("|")) if reason)
    n_pass = len(distinct)-len(flagged)
    ordered = sorted(reasons, key=lambda reason: (-reasons[reason], reason))
    reason_names = {**REASONS, "insufficient_epoch_evidence": "Too few spikes in a recording third",
                    "positive_refractory_violation": "Sub-refractory interval",
                    "zero_lag_events": "Identical spike times"}
    labels = ["Passed all QC"] + [reason_names.get(reason, reason.replace("_", " ")) for reason in ordered]
    values = [n_pass] + [reasons[reason] for reason in ordered]
    bars = qc.barh(labels, values, color=[GREEN]+[ORANGE]*len(ordered))
    qc.invert_yaxis()
    qc.bar_label(bars, padding=3, fontsize=11)
    qc.set(xlabel="Candidates", xlim=(0, max(1, max(values))*1.19))
    qc.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    qc.set_title(f"B   Unit QC after pair separation (n = {len(distinct)})", loc="left")
    for ax in (size, qc):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
    size.grid(axis="y", color=".90", lw=.6)
    qc.tick_params(axis="y", length=0)
    fig.supxlabel(f"Panel A includes {int(counts.sum()):,} assigned events from the full recording.  "
                  f"Orange bars count QC flags in {len(flagged)} uncertain candidates. Flags can overlap.",
                  fontsize=10)
    save(fig, out / "Fig2b_cluster_event_counts.png", "Cluster size and unit quality")


def legacy_summary(rows, out):
    status = Counter(r["screening_status"] for r in rows)
    reasons = Counter(reason for r in rows for reason in r["review_reasons"].split("|") if reason)
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.3), constrained_layout=True)
    pair_only = sum(r["review_reasons"] == "unresolved_pair" for r in rows)
    bars = left.bar(["Passed", "Pair only", "Other flags\n± pair"],
                    [status["passes_screen"], pair_only, status["review_needed"] - pair_only],
                    color=[GREEN, BLUE, ORANGE])
    left.bar_label(bars, padding=3)
    left.margins(y=.15)
    left.set(ylabel="Candidates", title=f"Initial screening (n = {len(rows)})")
    flags = sorted(reasons, key=lambda k: reasons[k])
    bars = right.barh([REASONS.get(k, k) for k in flags], [reasons[k] for k in flags], color=BLUE)
    right.bar_label(bars, padding=3)
    right.margins(x=.15)
    right.set(xlabel="Candidates flagged", title="Review reasons (can overlap)")
    save(fig, out / "Fig1_QC_summary.png", "Candidate unit quality")


def split_panel(ax, ratios):
    fig = ax.figure
    grid = ax.get_subplotspec().subgridspec(2, 1, height_ratios=ratios)
    ax.remove()
    top = fig.add_subplot(grid[0])
    bottom = fig.add_subplot(grid[1], sharex=top)
    top.tick_params(labelbottom=False)
    return top, bottom


def plot_epoch_amplitudes(ax, data, color, min_epoch_events, point_size):
    edges = data["epoch_edges_s"]
    counts = data["epoch_counts"]
    medians = data["epoch_median_peak_channel_ptp_uV"]
    times = data["time_s"]
    amplitudes = data["event_peak_channel_ptp_uV"]
    # Use the same boundary convention as Stage 4 when an event lands exactly on a third.
    epochs = np.searchsorted(edges[1:-1], times, side="right")
    for i, count in enumerate(counts):
        if count == 0:
            continue
        selected = epochs == i
        supported = count >= min_epoch_events
        ax.scatter(times[selected], amplitudes[selected], color=color,
                   s=point_size if supported else 28, alpha=.45 if supported else 1, linewidths=0)
        if supported and np.isfinite(medians[i]):
            ax.hlines(medians[i], edges[i], edges[i+1], color="black", lw=1.8)


def unit_comparison(run, units, duration, out, filename="Fig2_unit_comparison.png", *, min_epoch_events=10):
    fig = plt.figure(figsize=(16, 5.3 * len(units)), constrained_layout=True)
    grid = fig.add_gridspec(2*len(units), 4, height_ratios=[.14, 1] * len(units))
    data = []
    for row in units:
        with np.load(run / "units" / (row["unit_id"] + ".npz")) as z:
            data.append(dict(z))
    vmax = max(float(d["footprint_ptp_uV"].max()) for d in data)
    amp_max = max(float(d["event_peak_channel_ptp_uV"].max()) for d in data)
    spacing = max(float(np.max(d["waveform_quantiles_uV"][2]) -
                        np.min(d["waveform_quantiles_uV"][0])) for d in data) * 1.15 or 1
    for i, (row, d) in enumerate(zip(units, data)):
        header = fig.add_subplot(grid[2*i, :])
        header.axis("off")
        wave, spatial, isi, drift = (fig.add_subplot(grid[2*i+1, col]) for col in range(4))
        modern = "waveform_residual_sd_uV" in d
        if modern:
            wave, residual = split_panel(wave, (2.1, 1))
            drift, rate = split_panel(drift, (2.1, 1))
        uid = row["unit_id"].split("_")[-1]
        status = row.get("curation_status", row["screening_status"])
        color = {"passes_screen": GREEN, "putative_single_unit": GREEN, "redundant": BLUE}.get(status, ORANGE)
        flags = [REASONS.get(k, k) for k in row["review_reasons"].split("|") if k]
        reason = " · " + ", ".join(flags[:2]) if flags else ""
        if len(flags) > 2:
            reason += f" (+{len(flags)-2} more)"
        header.text(0, .5, f"{chr(65+i)}   {uid} · CH{row['peak_channel']}   |   "
                    f"{status.replace('_',' ')}   |   {int(row['spikes']):,} spikes{reason}",
                    fontsize=14, weight="bold", color=color, va="center", transform=header.transAxes)
        # Show the strongest three contacts at a common voltage scale.
        # The adjacent footprint still displays every exported contact.
        order = np.argsort(-d["footprint_ptp_uV"], kind="stable")[:3]
        for lane, idx in enumerate(order):
            low, mid, high = d["waveform_quantiles_uV"][:, idx]
            offset = -lane * spacing
            wave.fill_between(d["offsets_ms"], low + offset, high + offset, color=color, alpha=.2)
            wave.plot(d["offsets_ms"], mid + offset, color=color, lw=1.2)
        wave.set_yticks(-np.arange(len(order)) * spacing, [f"CH{c}" for c in d["channels"][order]])
        wave.margins(y=.12)
        wave.set(xlabel="Time from alignment (ms)", title="Median waveform · 10–90% band")
        wave.set_ylabel(f"Contacts · {spacing:.0f} µV spacing")
        if modern:
            correlation = float(row["median_event_template_correlation"])
            wave.set_title(f"Median waveform · 10–90% band\nMedian multichannel r = {correlation:.2f}")
            residual.plot(d["offsets_ms"], d["waveform_residual_sd_uV"][order[0]], color=color)
            residual.set(xlabel="Time from alignment (ms)", ylabel="Residual SD (µV)",
                         title="Peak-contact waveform variability")
            wave.set_xlabel("")
        xy = d["coordinates_um"]
        dots = spatial.scatter(*xy.T, c=d["footprint_ptp_uV"], s=110, cmap="viridis", vmin=0, vmax=vmax)
        for (x, y), ch in zip(xy, d["channels"]):
            spatial.annotate(str(ch), (x, y), xytext=(6, 1), textcoords="offset points", fontsize=8)
        spatial.margins(.25)
        spatial.set_aspect("equal", adjustable="datalim")
        spatial.set(xlabel="Probe x (µm)", ylabel="Probe y (µm)", title="Template footprint")
        fig.colorbar(dots, ax=spatial, label="Peak-to-peak (µV)", shrink=.78)
        gaps = d["isi_ms"]
        isi.hist(gaps[gaps <= 20], bins=np.arange(0, 20.5, .5), color=color)
        refractory_ms = float(row.get("refractory_ms", 2))
        isi.axvspan(0, refractory_ms, color=ORANGE, alpha=.12)
        isi.axvline(refractory_ms, color=ORANGE, lw=1, ls="--")
        violations = int(row.get("refractory_count", row["isi_lt2ms_count"]))
        isi.set(xlim=(0, 20), xlabel="ISI (ms)", ylabel="Intervals per 0.5 ms",
                title=(f"Interspike intervals\n{violations:,}/{int(row['isi_count']):,} below {refractory_ms:g} ms"))
        plot_epoch_amplitudes(drift, d, color, min_epoch_events, point_size=5)
        counts = d["epoch_counts"]
        drift.set(xlim=(0, duration), ylim=(0, amp_max * 1.05 or 1), xlabel="Recording time (s)",
                  ylabel="Peak-to-peak (µV)", title=f"Median amplitude for n ≥ {min_epoch_events}\n"
                  f"Spikes per third: {counts[0]} / {counts[1]} / {counts[2]}")
        if modern:
            bins = np.linspace(0, duration, 31)
            values, _ = np.histogram(d["time_s"], bins=bins)
            rate.stairs(values / np.diff(bins), bins, color=color)
            rate.set(xlabel="Recording time (s)", ylabel="Rate (Hz)")
            drift.set_xlabel("")
    save(fig, out / filename, "Waveform, spatial and temporal evidence")


def autocorrelogram_counts(time_s):
    """Ordered pairs of distinct events, in 1 ms bins centered at -50 through +50 ms."""
    # Integer time avoids losing pairs at bin edges to floating-point subtraction.
    times_ns = np.rint(np.asarray(time_s, dtype=float) * 1e9).astype(np.int64)
    bin_ns = 1_000_000
    half_bins = 50
    half_width_ns = half_bins * bin_ns + bin_ns // 2
    stops = np.searchsorted(times_ns, times_ns + half_width_ns, side="left")
    positive = np.zeros(half_bins + 1, dtype=np.int64)
    for i, stop in enumerate(stops):
        if stop <= i + 1:
            continue
        later_lags = times_ns[i+1:stop] - times_ns[i]
        bins = (later_lags + bin_ns // 2) // bin_ns
        positive += np.bincount(bins, minlength=len(positive))
    # Each chronological pair contributes in both directions, including two counts
    # in the central bin if the events coincide or are less than half a bin apart.
    counts = np.concatenate((positive[:0:-1], [2 * positive[0]], positive[1:]))
    edges_ms = np.arange(-half_bins, half_bins + 2) - .5
    return edges_ms, counts


def autocorrelogram_figure(run, units, out):
    fig, axes = plt.subplots(1, len(units), figsize=(5.8 * len(units), 4.3),
                             sharey=True, squeeze=False, constrained_layout=True)
    max_count = 0
    for ax, row in zip(axes[0], units):
        with np.load(run / "units" / (row["unit_id"] + ".npz"), allow_pickle=False) as data:
            edges, counts = autocorrelogram_counts(data["time_s"])
        max_count = max(max_count, int(counts.max()))
        refractory_ms = float(row["refractory_ms"])
        ax.axvspan(-refractory_ms, refractory_ms, color=ORANGE, alpha=.13, zorder=0)
        ax.stairs(counts, edges, fill=True, color=".25", linewidth=0)
        for boundary in (-refractory_ms, refractory_ms):
            ax.axvline(boundary, color=ORANGE, ls="--", lw=.9)
        uid = row["unit_id"].split("_")[-1]
        status = row["curation_status"].replace("_", " ")
        ax.set(xlim=(edges[0], edges[-1]), xticks=[-50, -25, 0, 25, 50],
               xlabel="Lag (ms)", title=f"{uid} · CH{row['peak_channel']} · {status}\n"
               f"{int(row['spikes']):,} spikes  |  refractory window ±{refractory_ms:g} ms")
    axes[0, 0].set(ylim=(0, max(1, max_count * 1.08)), ylabel="Spike-pair count per 1 ms bin")
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, out / "Fig5_unit_autocorrelograms.png", "Candidate-unit autocorrelograms")


def high_count_summary(ranked, meta, out):
    ref = float(meta["refractory_ms"])
    fig, (bars_ax, table_ax) = plt.subplots(1, 2, figsize=(13, 4.7), constrained_layout=True,
                                            gridspec_kw={"width_ratios": [1, 1.55]})
    labels = [r["unit_id"].split("_")[-1] for r in ranked]
    colors = [GREEN if r["curation_status"] == "putative_single_unit" else GRAY for r in ranked]
    count_bars(bars_ax, labels, [int(r["spikes"]) for r in ranked], colors, "Assigned events")
    bars_ax.set_title("A   Candidates with the most events", loc="left")
    bars_ax.legend(handles=[Patch(color=GREEN, label="Passed"), Patch(color=GRAY, label="Uncertain")],
                   loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False)
    table_ax.axis("off")
    table_ax.set_title("B   Unit and pairwise checks", loc="left")
    cells = []
    for label, r in zip(labels, ranked):
        n, total = int(r["refractory_count"]), int(r["isi_count"])
        fraction = f"{100*n/total:.2f}%" if total else "n/a"
        cells.append([label, f"{n} ({fraction})", r["zero_isi_count"],
                      f"{float(r['median_event_template_correlation']):.3f}", r["unresolved_pairs"]])
    table = table_ax.table(cellText=cells, colLabels=["Unit", f"ISI < {ref:g} ms", "Zero ISIs",
                            "Median r", "Unresolved\nneighbors"], cellLoc="center",
                           colWidths=[.15, .25, .17, .17, .26], bbox=[0, .08, 1, .90])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        cell.visible_edges = "B"
        cell.set_edgecolor(".75" if i == 0 else ".88")
        if i == 0:
            cell.get_text().set_weight("bold")
    fig.supxlabel("Zero intervals are included in short ISIs. Median r measures event-to-template waveform correlation.",
                  fontsize=10)
    save(fig, out / "Fig2c_high_count_QC.png", "Quality checks in the largest clusters")


def high_count_comparison(run, examples, meta, out):
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2), sharex="col", sharey="col", constrained_layout=True)
    for i, (r, (wave, acg)) in enumerate(zip(examples, axes)):
        uid = r["unit_id"]
        name = uid.split("_")[-1]
        ok = r["curation_status"] == "putative_single_unit"
        color = GREEN if ok else ORANGE
        with np.load(run / "units" / f"{uid}.npz", allow_pickle=False) as z:
            idx = int(np.flatnonzero(z["channels"] == int(r["peak_channel"]))[0])
            low, mid, high = z["waveform_quantiles_uV"][:, idx]
            wave.fill_between(z["offsets_ms"], low, high, color=color, alpha=.22)
            wave.plot(z["offsets_ms"], mid, color=color, lw=2)
            edges, counts = autocorrelogram_counts(z["time_s"])
        letter = chr(65+2*i)
        wave.set_title(f"{letter}   {name} | {'Passed' if ok else 'Uncertain'} | {int(r['spikes']):,} events\n"
                       f"CH{r['peak_channel']} waveform | median r = {float(r['median_event_template_correlation']):.3f}",
                       loc="left")
        wave.set_ylabel("Voltage (µV)")
        limit = float(r["refractory_ms"])
        acg.axvspan(-limit, limit, color=ORANGE, alpha=.14)
        acg.stairs(counts, edges, baseline=0, fill=True, color=".25", lw=0)
        for boundary in (-limit, limit):
            acg.axvline(boundary, color=ORANGE, ls="--", lw=.9)
        acg.set(xlim=(edges[0], edges[-1]), ylabel="Spike pairs per 1 ms bin")
        acg.set_title(f"{chr(ord(letter)+1)}   {name} autocorrelogram\n"
                      f"Short ISIs: {int(r['refractory_count']):,}/{int(r['isi_count']):,} | "
                      f"Unresolved neighbors: {r['unresolved_pairs']}", loc="left")
    axes[-1, 0].set_xlabel("Time from alignment (ms)")
    axes[-1, 1].set_xlabel("Lag (ms)")
    cutoff = meta["screening_settings"]["min_median_event_correlation"]
    fig.supxlabel(f"Shading shows the 10th–90th waveform percentiles and the refractory window. "
                  f"Waveform QC requires a median multichannel r of at least {cutoff:g}.", fontsize=10)
    save(fig, out / "Fig4b_high_count_waveforms_ACGs.png", "Waveform and timing evidence in two large clusters")


@dataclass
class RawClip:
    event_ids: np.ndarray
    anchors: np.ndarray
    channels: list
    center: float
    samples: np.ndarray
    traces: dict = field(default_factory=dict)


def zero_lag_figure(run, row, meta, out):
    uid, scope = row["unit_id"], meta["scope"]
    fs = float(scope["sampling_rate_Hz"])
    with np.load(run / "units" / f"{uid}.npz", allow_pickle=False) as z:
        ticks = z["aligned_ticks"]
        event_ids = z["representative_event_id"].astype(str)
    left = np.flatnonzero(np.diff(ticks) == 0)
    if len(left) != int(row["zero_isi_count"]) or not len(left):
        raise ValueError(f"{uid}: zero-interval count disagrees with the sorted spike train.")
    needed = set(event_ids[left]) | set(event_ids[left+1])
    step2 = Path(scope["step2_input"]).parent
    if not step2.is_dir():
        step2 = STAGE.parent / "Set7_Stage2" / "Result" / scope["step2_run"]
    with (step2 / "Event_Waveforms" / "events.csv").open(encoding="utf-8-sig", newline="") as stream:
        anchors = {r["event_id"]: (int(r["anchor_sample"]), int(r["owner_ch"]))
                   for r in csv.DictReader(stream) if r["event_id"] in needed}
    if set(anchors) != needed:
        raise ValueError(f"{uid}: Step 2 anchor missing for a coincident event.")
    # Preserve each pair of adjacent events, including separate intervals in a triple.
    delays = np.array([abs(anchors[event_ids[i]][0]-anchors[event_ids[i+1]][0]) for i in left])
    contacts = Counter(tuple(sorted((anchors[event_ids[i]][1], anchors[event_ids[i+1]][1]))) for i in left)
    step1 = STAGE.parent / "Set7_Stage1"
    with np.load(step1 / "Result" / "Step2_Input" / "set7_stage1.npz", allow_pickle=False) as z:
        origin = int(z["first_acquisition_sample"].item())
        if str(z["run_id"].item()) != scope["stage1_run_id"] or float(z["fs"].item()) != fs:
            raise ValueError("Stage 1 and Stage 4 refer to different recordings.")
    loader = step1 / "code" / "stage1.py"
    if not loader.is_file():
        raise FileNotFoundError(2, "Stage 1 raw-channel reader is unavailable", str(loader))
    sys.path.insert(0, str(step1 / "code"))
    try:
        from stage1 import load_channel
    finally:
        sys.path.pop(0)
    # Use the first same-anchor pair and the pair nearest the median nonzero gap (earliest tie).
    examples = []
    for group in (np.flatnonzero(delays == 0), np.flatnonzero(delays > 0)):
        idx = group[np.argmin(abs(delays[group]-np.median(delays[group])))] if group.size else None
        examples.append(None if idx is None else int(left[idx]))
    clips = []
    for i in examples:
        if i is None:
            clips.append(None)
            continue
        keys = event_ids[i:i+2]
        samples = np.array([anchors[k][0] for k in keys])
        chs = [anchors[k][1] for k in keys]
        center = ticks[i]/10.0  # Stage 4 timestamps are on the tenth-sample grid.
        pad = max(2, round(.001*fs))
        sample_idx = np.arange(max(0, int(np.floor(min(samples.min(), center)))-pad),
                               min(scope["recording_samples"], int(np.ceil(max(samples.max(), center)))+pad+1))
        clips.append(RawClip(keys, samples, chs, center, sample_idx))
    channels = {ch for clip in clips if clip is not None for ch in clip.channels}
    for ch in sorted(channels):
        voltage, first, _ = load_channel(ch, fs)
        if first != origin or len(voltage) != scope["recording_samples"]:
            raise ValueError(f"Raw CH{ch} and the saved recording clock disagree.")
        for clip in clips:
            if clip is not None and ch in clip.channels:
                values = voltage[clip.samples]
                baseline = clip.samples < min(clip.anchors.min(), clip.center)-.0005*fs
                clip.traces[ch] = values-(np.median(values[baseline]) if baseline.any() else np.median(values))
        del voltage

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    hist, owners = axes[0]
    totals = np.bincount(np.minimum(delays, 5), minlength=6)
    bars = hist.bar(range(6), totals, color=[ORANGE]+[BLUE]*5)
    hist.bar_label(bars, padding=2)
    hist.set_xticks(range(6), ["0", "1", "2", "3", "4", "5+"])
    hist.set(xlabel="Absolute Step 2 anchor separation (samples)", ylabel="Adjacent event pairs",
             ylim=(0, max(totals)*1.2))
    hist.set_title(f"A   Step 2 anchors for {len(left)} zero ISIs\n"
                   f"{totals[0]} same anchor | {len(left)-totals[0]} different anchors", loc="left")
    most = contacts.most_common(4)
    labels = [f"CH{a} / CH{b}" for (a, b), n in most]
    values = [n for pair, n in most]
    if sum(values) < len(left):
        labels.append("Other pairs")
        values.append(len(left)-sum(values))
    count_bars(owners, labels, values, [GRAY]*len(values), "Adjacent event pairs")
    owners.set_title("B   Original owner contacts", loc="left")
    axes[1, 1].sharey(axes[1, 0])
    for ax, clip, title in zip(axes[1], clips, ("C   Same Step 2 anchor", "D   Different Step 2 anchors")):
        ax.set_title(title, loc="left")
        if clip is None:
            ax.text(.5, .5, "No pairs in this category", transform=ax.transAxes, ha="center")
            ax.axis("off")
            continue
        keys, samples = clip.event_ids, clip.anchors
        for j, (ch, trace) in enumerate(clip.traces.items()):
            ax.plot((clip.samples-clip.center)*1000/fs, trace, color=(BLUE, ORANGE)[j], lw=1.25, label=f"Raw CH{ch}")
        ax.axvline(0, color=".15", lw=1.25, alpha=.75)
        for sample in np.unique(samples):
            ax.axvline((sample-clip.center)*1000/fs, color="#805a9a", ls="--", lw=1.2)
        ax.set(xlabel="Time from common final spike time (ms)", ylabel="Baseline-centered voltage (µV)")
        ax.set_title(f"{title}\n{keys[0]} and {keys[1]} | {abs(samples[1]-samples[0])} sample gap", loc="left")
        ax.legend(frameon=False, loc="best")
    fig.supxlabel("Raw traces come from the two source events’ owner contacts. Dashed markers show Step 2 anchors. "
                  "The solid marker shows the common final timestamp.", fontsize=10)
    save(fig, out / "Fig5b_zero_lag_audit.png", f"{uid.split('_')[-1]} | Origin of zero intervals")


def slide_examples(run, units, out, min_epoch_events):
    fig, axes = plt.subplots(len(units), 2, squeeze=False, sharex="col", sharey="col",
                             figsize=(12.8, 7.2), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1.55]})
    for row, (wave, activity) in zip(units, axes):
        uid = row["unit_id"]
        status = row["curation_status"]
        color = GREEN if status == "putative_single_unit" else ORANGE
        with np.load(run / "units" / f"{uid}.npz", allow_pickle=False) as z:
            peak = int(np.flatnonzero(z["channels"] == int(row["peak_channel"]))[0])
            low, mid, high = z["waveform_quantiles_uV"][:, peak]
            wave.fill_between(z["offsets_ms"], low, high, color=color, alpha=.22)
            wave.plot(z["offsets_ms"], mid, color=color, lw=2)
            plot_epoch_amplitudes(activity, z, color, min_epoch_events, point_size=8)
            edges, counts = z["epoch_edges_s"], z["epoch_counts"]
            for edge in edges[1:-1]:
                activity.axvline(edge, color=".6", ls="--", lw=1)
            for left, right, n in zip(edges[:-1], edges[1:], counts):
                activity.text((left+right)/2, .96, f"n = {n:,}", transform=activity.get_xaxis_transform(),
                              ha="center", va="top", color=ORANGE if n < min_epoch_events else ".2",
                              fontsize=11, bbox=dict(facecolor="white", alpha=.88, edgecolor="none", pad=1))
            activity.set_xlim(edges[0], edges[-1])
        unit_name = uid.split("_")[-1]
        wave.set_title(f"{unit_name}  ·  CH{row['peak_channel']}  |  {status.replace('_', ' ')}",
                       loc="left", color=color)
        wave.set_ylabel("Voltage (µV)")
        evidence = "All unit and pair checks passed"
        if status != "putative_single_unit":
            flags = [REASONS.get(k, k) for k in row["review_reasons"].split("|") if k]
            evidence = flags[0] + (f" (+{len(flags)-1} more)" if len(flags) > 1 else "")
        activity.set_title(evidence, loc="left", color=color)
        activity.set_ylabel("Peak-to-peak (µV)")
    axes[-1, 0].set_xlabel("Time from alignment (ms)  ·  median and 10–90% band")
    axes[-1, 1].set_xlabel(f"Recording time (s)  ·  black lines show medians for ≥{min_epoch_events} spikes per third")
    save(fig, out / "Slide_unit_examples.png", "Waveforms and activity across recording thirds")


def pair_figure(pair, stage3, path, lag_ms, matches, n_a, n_b):
    a, b = (pair[k].split("_")[-1] for k in ("unit_a", "unit_b"))
    with np.load(stage3 / pair["stage3_common_fit_npz"]) as z:
        scores, first = z["common_scores"], z["from_first"].astype(bool)
        chan, times = z["channels"], z["offsets_samples"] * 1000 / float(z["fs"].item())
        templates = (z["template_a_uV"], z["template_b_uV"])
    fig, (pc, wave, timing) = plt.subplots(1, 3, figsize=(15, max(4.5, .52 * len(chan))),
                                   constrained_layout=True)
    # Interleave drawing order so one class does not systematically cover the other.
    perm = np.random.default_rng(7).permutation(len(scores))
    pc.scatter(scores[perm, 0], scores[perm, 1], s=9, alpha=.45,
               c=np.where(first[perm], BLUE, ORANGE), linewidths=0)
    pc.set(xlabel="Common PC 1", ylabel="Common PC 2",
           title=f"Shared PCA · overlap {float(pair['overlap_index']):.3f}")
    spacing = max(float(np.max(templates) - np.min(templates)) * 1.1, 1)
    baselines = -np.arange(len(chan)) * spacing
    for template, label, color, count in zip(templates, (a, b), (BLUE, ORANGE),
                                              (first.sum(), (~first).sum())):
        for i, base in enumerate(baselines):
            wave.plot(times, template[i] + base, color=color, lw=1.4,
                      label=f"{label} (PC n={count})" if i == 0 else None)
    pc.legend(*wave.get_legend_handles_labels(), loc="upper right", fontsize=8)
    wave.set_yticks(baselines, [f"CH{x}" for x in chan])
    wave.set(xlabel="Time from alignment (ms)", ylabel=f"Baselines spaced {spacing:.1f} µV",
             title=f"Templates on same contacts · RMS {float(pair['template_rms_uV']):.1f} µV")
    edges = (np.arange(-60, 62) - .5) * .05
    timing.axvspan(-.2, .2, color=ORANGE, alpha=.15)
    timing.hist(lag_ms, bins=edges, color=BLUE)
    timing.set(xlim=(-3, 3), xlabel=f"{b} minus {a} (ms)", ylabel="Spike pairs per 0.05 ms",
               title="Timing of final spike trains")
    timing.text(.02, .98, f"1:1 matches within ±0.2 ms\n"
                f"{a}: {matches}/{n_a} ({matches/n_a:.1%})\n"
                f"{b}: {matches}/{n_b} ({matches/n_b:.1%})",
                ha="left", va="top", transform=timing.transAxes, fontsize=9)
    decision = pair.get("stage4_basis", pair.get("curation_decision", pair["review_decision"]))
    save(fig, path, f"{a} and {b} | {decision.replace('_', ' ')}")


def waveform_figure(path, a, b, out):
    with np.load(path) as z:
        channels, time = z["channels"], z["offsets_ms"]
        fig, axes = plt.subplots(len(channels), 3, squeeze=False, sharex=True, sharey=True,
                                 figsize=(11, 1.85 * len(channels) + 1.6), constrained_layout=True)
        groups = (("matched", "Matched", GREEN), ("a_only", f"{a} only", BLUE),
                  ("b_only", f"{b} only", ORANGE))
        for col, (key, label, color) in enumerate(groups):
            n = int(z[key + "_count"])
            axes[0, col].set_title(f"{label} · n={n}")
            for i, ch in enumerate(channels):
                ax = axes[i, col]
                ax.axvline(0, color="0.75", lw=.7)
                if n:
                    low, mid, high = z[key][i]
                    if key == "matched":
                        ax.plot(time, z["examples"][i].T, color=color, alpha=.14, lw=.6)
                    ax.fill_between(time, low, high, color=color, alpha=.18)
                    ax.plot(time, mid, color=color, lw=1.4)
                else:
                    ax.text(.5, .5, "No events", ha="center", transform=ax.transAxes)
                if col == 0:
                    ax.set_ylabel(f"CH{ch} (µV)")
        for ax, anchor in zip(axes[-1], (b, a, b)):
            ax.set_xlabel(f"Time from {anchor} stamp (ms)")
    save(fig, out / f"{a}__{b}_waveforms.png", f"{a} and {b} | Continuous voltage by event group")


def pair_pc_example(ax, records, archives, stage3, title):
    ax.set_title(title, loc="left")
    if records:
        ranked = sorted(records, key=lambda p: (float(p["overlap_index"]), p["unit_a"], p["unit_b"]))
        pair = ranked[len(ranked)//2]
        archive = archives.get((pair["unit_a"], pair["unit_b"]), "")
        path = stage3 / archive
    if not records or not archive or not path.is_file():
        ax.set_axis_off()
        message = "No eligible example in this run" if not records else "Stage 3 shared-fit archive unavailable"
        ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes)
        return
    with np.load(path, allow_pickle=False) as z:
        scores, first = z["common_scores"], z["from_first"].astype(bool)
    # Shuffle all rows together so neither cluster is always drawn on top.
    order = np.random.default_rng(7).permutation(len(first))
    colors = np.where(first[order], BLUE, "#805a9a")
    ax.scatter(scores[order, 0], scores[order, 1], c=colors, alpha=.48, s=10, linewidths=0)
    for key, count, color in (("unit_a", first.sum(), BLUE), ("unit_b", (~first).sum(), "#805a9a")):
        ax.scatter([], [], color=color, s=20, label=f"{pair[key].split('_')[-1]}  (n={count:,})")
    ax.legend(loc="best", frameon=True, ncol=2, fontsize=9)
    ax.set(xlabel=f"Common PC 1  ·  overlap = {float(pair['overlap_index']):.3f}", ylabel="Common PC 2")


def borderline_pair_figure(run, stage3, unit, pair, archive, settings, out):
    a, b = pair["unit_a"], pair["unit_b"]
    ids = {}
    for uid in (a, b):
        with np.load(run / "units" / f"{uid}.npz", allow_pickle=False) as z:
            ids[uid] = set(z["representative_event_id"].astype(str))
            if uid == unit["unit_id"]:
                gaps = z["isi_ms"]
    with np.load(stage3 / archive, allow_pickle=False) as z:
        mask = z["from_first"].astype(bool)
        events = z["event_id"].astype(str)
        if set(events[mask]) != ids[a] or set(events[~mask]) != ids[b]:
            raise ValueError(f"Common-fit event membership disagrees with {a} and {b}.")
        chan = z["channels"]
        ms = z["offsets_samples"] * 1000 / float(z["fs"].item())
        waves = np.stack([z["template_a_uV"], z["template_b_uV"]])
    name = unit["unit_id"].split("_")[-1]
    ref = float(unit["refractory_ms"])
    fig, (isi, pc, wave) = plt.subplots(1, 3, figsize=(15.0, 5.4), constrained_layout=True)
    edges = np.linspace(0, 3*ref, 25)
    isi.axvspan(0, ref, color=ORANGE, alpha=.12)
    isi.hist(gaps, bins=edges, color=GRAY, edgecolor="white", linewidth=.4)
    isi.axvline(ref, color=ORANGE, ls="--", lw=1)
    isi.set(xlabel="Adjacent interspike interval (ms)", ylabel="Intervals per bin", xlim=(0, edges[-1]))
    isi.set_title(f"A   {name} short intervals\nMinimum {gaps.min():.3f} ms | cutoff {ref:g} ms", loc="left")
    isi.yaxis.set_major_locator(MaxNLocator(integer=True))
    pair_pc_example(pc, [pair], {(a, b): archive}, stage3, "B   Shared PCA")
    spacing = max(1., float(np.ptp(waves, axis=2).max())*1.2)
    for template, uid, color in zip(waves, (a, b), (BLUE, "#805a9a")):
        for k, trace in enumerate(template):
            wave.plot(ms, trace-k*spacing, lw=1.2, color=color, label=uid.split("_")[-1] if k == 0 else None)
    wave.set_yticks(-np.arange(len(chan))*spacing, [f"CH{ch}" for ch in chan])
    wave.set(xlabel="Time from alignment (ms)", ylabel=f"Contacts ({spacing:.0f} µV spacing)")
    wave.set_title(f"C   Templates on shared axes\nRMS difference = {float(pair['template_rms_uV']):.2f} µV", loc="left")
    wave.legend(frameon=False, loc="best")
    fig.supxlabel(f"{int(unit['refractory_count']):,} of {int(unit['isi_count']):,} adjacent intervals below {ref:g} ms.  "
                  f"For these overlapping footprints, separation requires template RMS > {settings['distinct_rms_uV']:g} µV "
                  f"or PC overlap < {settings['distinct_overlap']:g}.", fontsize=10)
    save(fig, out / "Fig3b_high_count_pair.png",
         f"{a.split('_')[-1]} and {b.split('_')[-1]} | Unresolved pair")


def pair_separation_figure(run, stage3, settings, out):
    pairs = read_csv(run / "pair_decisions.csv")
    basis = Counter(p["decision_basis"] for p in pairs)
    spatial = basis["spatial_footprints"]
    verified = [p for p in pairs if p["common_fit_matches_export"] == "True"
                and p["template_matches_export"] == "True"
                and np.isfinite([float(p["template_rms_uV"]), float(p["overlap_index"])]).all()]
    names = {"distinct_template_rms": "Distinct by template RMS",
             "distinct_common_pc": "Distinct by PC overlap",
             "review_reassignment": "Review reassignment",
             "review_ambiguous": "Ambiguous pair",
             "review_merge": "Review possible merge",
             "insufficient_pair_evidence": "Insufficient pair data",
             "check_common_fit_membership": "Check event membership",
             "check_common_fit_membership_or_alignment": "Check membership / alignment",
             "check_template_against_export": "Check template"}
    keys = [k for k in names if basis[k]]
    keys.extend(sorted(set(basis) - set(names) - {"spatial_footprints"}))
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), constrained_layout=True)
    bars, metrics = axes[0]
    count_bars(bars, [names.get(k, k.replace("_", " ")) for k in keys], [basis[k] for k in keys],
               [BLUE if k.startswith("distinct_") else ORANGE for k in keys], "Cluster pairs")
    bars.set_title(f"A   {len(pairs)-spatial:,} pairs after spatial screening\n"
                   f"{spatial:,} of {len(pairs):,} already distinct by footprint", loc="left")
    for decision, color, label in (("distinct", BLUE, "Distinct"), ("uncertain", ORANGE, "Uncertain")):
        points = [(float(p["template_rms_uV"]), float(p["overlap_index"]))
                  for p in verified if p["decision"] == decision]
        x, y = np.asarray(points, dtype=float).reshape(-1, 2).T
        metrics.scatter(x, y, s=13, alpha=.58, color=color, linewidths=0, label=f"{label}  ({len(x):,})")
    rms, overlap = settings["distinct_rms_uV"], settings["distinct_overlap"]
    metrics.axvline(rms, ls="--", lw=1, color=".35")
    metrics.axhline(overlap, ls="--", lw=1, color=".35")
    metrics.set(xlabel=f"Template RMS difference (µV)  ·  cutoff {rms:g}",
                ylabel=f"PC overlap index  ·  cutoff {overlap:g}")
    metrics.set_title(f"B   Template difference and PC overlap (n={len(verified):,})", loc="left")
    metrics.legend(loc="upper right", frameon=True)
    archives = {(p["unit_a"], p["unit_b"]): p["stage3_common_fit_npz"] for p in read_csv(run / "pair_quality.csv")}
    for ax, decision, preferred, title in (
            (axes[1, 0], "distinct", "distinct_common_pc", "C   Distinct pair"),
            (axes[1, 1], "uncertain", "review_ambiguous", "D   Unresolved pair")):
        pool = [p for p in verified if p["decision"] == decision]
        preferred_pairs = [p for p in pool if p["decision_basis"] == preferred]
        pair_pc_example(ax, preferred_pairs or pool, archives, stage3, title)
    save(fig, out / "Fig3_pair_separation.png", "How cluster pairs were distinguished")


def legacy_isolation_figure(curated, run, meta, out):
    counts = Counter(row["status"] for row in curated)
    settings = meta.get("pair_distinctness_settings")
    if settings:
        fig, (ax, pc) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
        pairs = read_csv(run / "pair_decisions.csv")
        for status, color, label in (("distinct", BLUE, "Distinct"), ("uncertain", ORANGE, "Review")):
            values = [(float(p["template_rms_uV"]), float(p["overlap_index"])) for p in pairs
                      if p["decision"] == status and p["common_fit_matches_export"] == "True"
                      and p["template_matches_export"] == "True"]
            points = np.asarray(values, dtype=float).reshape(-1, 2)
            points = points[np.isfinite(points).all(axis=1)]
            pc.scatter(points[:, 0], points[:, 1], s=13, alpha=.55, color=color,
                       label=f"{label} (n={len(points)})")
        for key in ("distinct_rms_uV", "merge_rms_uV"):
            pc.axvline(settings[key], ls="--", lw=.8, color=".5")
        for key in ("distinct_overlap", "reassignment_overlap", "merge_overlap"):
            pc.axhline(settings[key], ls=":", lw=.9, color=".5")
        pc.set(xlabel="Template RMS difference (µV)", ylabel="Common-PC overlap index",
               title="Pairs with verified shared-fit data")
        pc.legend(fontsize=9)
        labels, names, colors = ["putative_single_unit", "uncertain"], ["Putative single unit", "Uncertain"], [GREEN, ORANGE]
    else:
        fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
        labels = ["putative_single_unit", "uncertain", "redundant"]
        names, colors = ["Putative single unit", "Uncertain", "Redundant"], [GREEN, ORANGE, BLUE]
    bars = ax.bar(names, [counts[key] for key in labels], color=colors)
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Candidates", title="Unit isolation")
    ax.margins(y=.15)
    save(fig, out / "Fig3_curation.png", "Single-unit and pair evidence")


def high_count_figures(run, stage3, rows, meta, out):
    ranked = sorted(rows, key=lambda r: (-int(r["spikes"]), r["unit_id"]))
    top = ranked[:5]
    high_count_summary(top, meta, out)
    passed = next((r for r in ranked if r["curation_status"] == "putative_single_unit"), None)
    uncertain = next((r for r in ranked if r["curation_status"] == "uncertain"), None)
    if passed and uncertain:
        high_count_comparison(run, [uncertain, passed], meta, out)
    borderline = [r for r in top if int(r["unresolved_pairs"]) == 1
                  and int(r["isi_count"]) > 0 and int(r["refractory_count"]) > 0]
    if borderline:
        unit = min(borderline, key=lambda r: float(r["refractory_fraction"]))
        uid = unit["unit_id"]
        candidates = [p for p in read_csv(run / "pair_decisions.csv")
                      if uid in (p["unit_a"], p["unit_b"]) and p["decision"] == "uncertain"]
        if len(candidates) != 1:
            raise ValueError(f"{uid}: unresolved neighbor count disagrees with pair_decisions.csv.")
        pair = candidates[0]
        archives = {(p["unit_a"], p["unit_b"]): p["stage3_common_fit_npz"]
                    for p in read_csv(run / "pair_quality.csv")}
        archive = archives.get((pair["unit_a"], pair["unit_b"]))
        if (archive and (stage3 / archive).is_file() and pair["common_fit_matches_export"] == "True"
                and pair["template_matches_export"] == "True" and np.isfinite(float(pair["overlap_index"]))):
            borderline_pair_figure(run, stage3, unit, pair, archive, meta["pair_distinctness_settings"], out)
        else:
            print(f"Skipped the pair figure for {uid}: verified common-fit data unavailable.")
    most_zero = max(top, key=lambda r: int(r["zero_isi_count"]))
    if int(most_zero["zero_isi_count"]):
        try:
            zero_lag_figure(run, most_zero, meta, out)
        except FileNotFoundError as exc:
            print(f"Skipped the raw-trace audit: source file unavailable ({exc.filename}).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed Stage 4 result folder (default: latest)")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--event-counts-out", type=Path, metavar="FOLDER",
                        help="Write only the cluster event-count figure to this folder")
    subset.add_argument("--high-count-out", type=Path, metavar="FOLDER",
                        help="Write only the high-count cluster QC and review figures to this folder")
    parser.add_argument("--units", nargs=2,
                        help="Two full unit IDs to use in the representative-unit figures")
    parser.add_argument("--review-figures", action="store_true",
                        help="Generate the optional detailed review figures and legacy manual sheets")
    args = parser.parse_args()
    run = args.run
    if run is None:
        runs = sorted(p.parent for p in (STAGE / "Result").glob("*_Set7_QC/run_summary.json"))
        if not runs:
            parser.error("No completed Stage 4 QC result found.")
        run = runs[-1]
    meta = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    stage3 = Path(meta["stage3_run"])
    if not stage3.is_dir():
        stage3 = STAGE.parent / "Set7_Stage3" / "Result" / stage3.name
    rows = read_csv(run / "unit_quality.csv")
    by_id = {r["unit_id"]: r for r in rows}
    if not rows or len(by_id) != len(rows):
        parser.error("unit_quality.csv must contain at least one candidate and unique unit IDs.")
    curation_path = run / "curation.csv"
    curated = read_csv(curation_path) if curation_path.is_file() else []
    modern = "pair_distinctness_settings" in meta and "unit_review_reasons" in rows[0]
    if modern and (len(curated) != len(rows) or {r["unit_id"] for r in curated} != set(by_id)):
        parser.error("curation.csv and unit_quality.csv must list the same candidates for this run.")
    for item in curated:
        by_id[item["unit_id"]]["curation_status"] = item["status"]
    if args.high_count_out is not None:
        if not modern:
            parser.error("High-count QC figures require Stage 4 unit and pairwise QC.")
        args.high_count_out.mkdir(parents=True, exist_ok=True)
        high_count_figures(run, stage3, rows, meta, args.high_count_out)
        return
    if args.event_counts_out is not None:
        if not modern:
            parser.error("The event-count figure requires the Stage 4 pair and unit QC results.")
        args.event_counts_out.mkdir(parents=True, exist_ok=True)
        cluster_event_figure(rows, args.event_counts_out)
        return
    if args.units is None:
        ranked = sorted(rows, key=lambda r: (-int(r["spikes"]), r["unit_id"]))
        passing = [r for r in ranked if r.get("curation_status", r["screening_status"])
                   in {"putative_single_unit", "passes_screen"}]
        first = (passing or ranked)[0]
        others = [r for r in ranked if r["unit_id"] != first["unit_id"]]
        uncertain = [r for r in others if r.get("curation_status", r["screening_status"])
                     in {"uncertain", "review_needed"}]
        epoch_only = [r for r in uncertain if r["review_reasons"] == "insufficient_epoch_evidence"]
        group = epoch_only or uncertain or others
        args.units = [first["unit_id"]]
        if group:
            args.units.append(group[0]["unit_id"])
    if len(set(args.units)) != len(args.units) or any(uid not in by_id for uid in args.units):
        parser.error("--units requires two different unit IDs from this run's unit_quality.csv.")
    out = run / "Report_Figures"
    out.mkdir(parents=True, exist_ok=True)
    units = [by_id[uid] for uid in args.units]
    duration = meta["scope"]["recording_duration_s"]
    min_epoch_events = meta.get("screening_settings", {}).get("min_epoch_events", 10)
    if modern:
        workflow_figure(out, meta, curated)
        outcomes_figure(rows, out)
        cluster_event_figure(rows, out)
        pair_separation_figure(run, stage3, meta["pair_distinctness_settings"], out)
        unit_comparison(run, units, duration, out, "Fig4_unit_examples.png", min_epoch_events=min_epoch_events)
        autocorrelogram_figure(run, units, out)
        slide_examples(run, units, out, min_epoch_events)
        high_count_figures(run, stage3, rows, meta, out)
    else:
        legacy_summary(rows, out)
        unit_comparison(run, units, duration, out, min_epoch_events=min_epoch_events)
        if curated:
            legacy_isolation_figure(curated, run, meta, out)
    print(f"Saved report figures in {out}; example units: {', '.join(args.units)}")
    if curated and not args.review_figures:
        return
    pair_dir = out / "Pair_Review"
    pair_dir.mkdir(exist_ok=True)
    unit_dir = out / "Unit_Review"
    unit_dir.mkdir(exist_ok=True)
    for row in rows:
        if row.get("manual_review_reasons", row["review_reasons"]):
            unit_comparison(run, [row], duration, unit_dir, row["unit_id"] + ".png",
                            min_epoch_events=min_epoch_events)
    # pair_quality.csv already contains exactly one row per unordered final pair.
    fs = meta["scope"]["sampling_rate_Hz"]
    trains = {}
    audit = run / "duplicate_review"
    patterns_file = audit / "shared_event_patterns.csv"
    if patterns_file.is_file():
        patterns = read_csv(patterns_file)
        anchors = sorted({p["anchor"] for p in patterns})
        if anchors:
            fig, ax = plt.subplots(figsize=(10, max(3.8, .65 * len(anchors))), constrained_layout=True)
            base = np.zeros(len(anchors))
            for group, color, label in [(0, "#c2cbd0", "No match"), (1, BLUE, "One neighbor"),
                                        (2, ORANGE, "Two or more neighbors")]:
                counts = np.array([sum(int(p["events"]) for p in patterns if p["anchor"] == u
                                       and min(int(p["neighbor_count"]), 2) == group) for u in anchors])
                totals = np.array([int(next(p["anchor_spikes"] for p in patterns if p["anchor"] == u))
                                   for u in anchors])
                width = 100 * counts / totals
                ax.barh(anchors, width, left=base, label=label, color=color)
                base += width
            ax.set(xlim=(0, 100), xlabel="Fraction of anchor events (%)",
                   title="Each event counted once across high-coverage pairs")
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3)
            save(fig, out / "Fig3_shared_events.png", "Shared events across multiple neighbors")
    saved = {(r["unit_a"], r["unit_b"]): r for r in read_csv(audit / "pair_timing_review.csv")} if audit.is_dir() else {}
    for uid in ([] if audit.is_dir() else by_id):
        with np.load(run / "units" / f"{uid}.npz") as z:
            trains[uid] = np.rint(z["time_s"] * fs * 10).astype(np.int64)
    n = 0
    timing_rows = []
    decisions_path = run / "pair_decisions.csv"
    decisions = {tuple(sorted((r["unit_a"], r["unit_b"]))): r["decision"]
                 for r in read_csv(decisions_path)} if decisions_path.is_file() else {}
    for p in read_csv(run / "pair_quality.csv"):
        if p.get("requires_pair_review", p["unresolved"]).lower() != "true":
            continue
        a, b = p["unit_a"], p["unit_b"]
        if tuple(sorted((a, b))) in decisions:
            p["curation_decision"] = decisions[tuple(sorted((a, b)))]
        detail = None
        if audit.is_dir():
            detail = saved[a, b]
            matches, na, nb = (int(detail[key]) for key in ("matches_within_0p2ms", "spikes_a", "spikes_b"))
            with np.load(audit / f"{a}__{b}_timing.npz") as z:
                lags = z["lag_ms"]
            if detail["waveform_file"]:
                waveform_figure(audit / detail["waveform_file"], a, b, pair_dir)
        else:
            ia, _, lags = timing(trains[a], trains[b], fs)
            matches = len(ia)
            na, nb = len(trains[a]), len(trains[b])
        timing_rows.append((a, b, na, nb, matches, matches/na, matches/nb,
                            matches/min(na, nb), p["overlap_index"]))
        pair_figure(p, stage3, pair_dir / f"{a}__{b}.png", lags, matches, na, nb)
        n += 1
    with (out / "pair_timing_review.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("unit_a", "unit_b", "spikes_a", "spikes_b", "matches_within_0p2ms",
                         "fraction_a", "fraction_b", "fraction_smaller_train", "overlap_index"))
        writer.writerows(sorted(timing_rows, key=lambda row: -row[7]))
    from manual_review import prepare, summarize
    prepare(run)
    summarize(run)
    print(f"Saved unit reviews and {n} pair figures under {out}")


if __name__ == "__main__":
    main()
