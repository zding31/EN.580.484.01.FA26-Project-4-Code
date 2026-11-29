"""Make report and slide figures from one completed Set 7 Stage 6 export."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, MaxNLocator


STAGE = Path(__file__).resolve().parents[1]
if STAGE.name == "Submission":
    STAGE = STAGE.parent
FILES = ("run_summary.json", "trials.csv", "unit_trials.csv", "raster_spikes.csv", "psth.csv")
BLUE, ORANGE, GRAY = "#216da1", "#b64a23", "#7695ab"
INK, MUTED, GRID = "#21394a", "#455c6b", "#d8e1e6"
TIME_LABEL = "Time from TTL onset (ms)"
# Match the Stage 1–4 hierarchy; keep this script usable on its own in Submission.
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.weight": "normal", "text.color": "black",
    "figure.titlesize": 18, "figure.titleweight": "bold", "figure.labelsize": 12,
    "axes.titlesize": 14, "axes.titleweight": "normal", "axes.labelsize": 12,
    "axes.titlecolor": "black", "axes.labelcolor": "black", "axes.labelweight": "normal",
    "xtick.labelcolor": "black", "ytick.labelcolor": "black",
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def find_run(requested):
    if requested:
        run = requested.expanduser().resolve()
        missing = [name for name in FILES if not (run / name).is_file()]
        if missing:
            raise ValueError(f"{run} is missing {', '.join(missing)}")
        return run
    for run in sorted((STAGE / "Result").glob("*_Set7_stimulus"), reverse=True):
        if all((run / name).is_file() for name in FILES):
            return run
    raise ValueError("No completed Stage 6 export found. Supply its directory with --run.")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


@dataclass(frozen=True)
class Trial:
    trial_id: int
    stimulus: int
    repetition: int
    frequency: float
    attenuation: float
    duration: float
    measured_ms: float
    start: float
    stop: float


def read_trials(run, meta):
    trials = {}
    by_stimulus = defaultdict(list)
    for row in rows(run / "trials.csv"):
        if int(row["included"]) == 0:
            continue
        t = Trial(int(row["trial_id"]), int(row["stimulus_id"]), int(row["repetition"]),
                  float(row["frequency_hz"]), float(row["attenuation_db"]),
                  float(row["nominal_duration_ms"]), float(row["ttl_width_ms"]),
                  float(row["window_start_ms"]), float(row["window_stop_ms"]))
        if t.trial_id in trials:
            raise ValueError(f"Duplicate trial {t.trial_id}")
        trials[t.trial_id] = t
        by_stimulus[t.stimulus].append(t)
    if len(trials) != meta["n_included_trials"] or not trials:
        raise ValueError("The included trial count must be positive and match run_summary.json.")
    for block in by_stimulus.values():
        block.sort(key=lambda t: (t.repetition, t.trial_id))
    return trials, by_stimulus


def epoch_rates(run, trials, units):
    # Counts use the measured TTL falling edge in stage6.py. Match the exposure to it.
    counts = {}
    for row in rows(run / "unit_trials.csv"):
        key = row["unit_id"], int(row["trial_id"])
        if key in counts or key[1] not in trials:
            raise ValueError(f"Unexpected unit/trial row {key}")
        counts[key] = int(row["pre_spikes"]), int(row["tone_spikes"])
    if len(counts) != len(units) * len(trials):
        raise ValueError("Incomplete unit_trials.csv, including silent trials.")
    def rate(unit, block):
        pre, tone = np.sum([counts[unit, t.trial_id] for t in block], axis=0)
        pre_seconds = sum(-t.start for t in block) / 1000
        tone_seconds = sum(t.measured_ms for t in block) / 1000
        if min(pre_seconds, tone_seconds) <= 0:
            raise ValueError("Both baseline and tone exposure must be positive.")
        return pre / pre_seconds, tone / tone_seconds
    return rate


def display_bins(edges, native_ms, boundaries):
    """Index saved bin edges on a 20 ms grid anchored to TTL onset."""
    # Do not split source bins or combine across a window endpoint or tone offset.
    original = np.arange(len(edges))
    if native_ms >= 20 or not np.isclose(20 / native_ms, round(20 / native_ms)):
        return original, native_ms
    interior = np.arange(np.ceil(edges[0] / 20), np.floor(edges[-1] / 20) + 1) * 20
    targets = np.unique(np.r_[edges[0], interior, boundaries, edges[-1]])
    targets = targets[(targets >= edges[0]) & (targets <= edges[-1])]
    # Sub-sample rounding in an older export can move a bin edge slightly.
    idx = np.abs(edges[:, None] - targets).argmin(axis=0)
    if not np.allclose(edges[idx], targets, atol=1e-7, rtol=0):
        return original, native_ms
    return np.unique(idx), 20


def read_psth(run, units, stimuli, native_ms, boundaries):
    records = {(uid, sid): [] for uid in units for sid in (None, *stimuli)}
    for row in rows(run / "psth.csv"):
        uid = row["unit_id"]
        if row["group"] == "all_trials":
            key = uid, None
        elif row["group"] == "stimulus":
            key = uid, int(row["stimulus_id"])
        else:
            continue
        if key in records:
            records[key].append((float(row["bin_start_ms"]), float(row["bin_end_ms"]),
                                 int(row["spike_count"]), float(row["exposure_s"])))
    edges = None
    rates = {}
    for key, bins_for_unit in records.items():
        if not bins_for_unit:
            raise ValueError(f"Missing saved PSTH for {key}")
        left, right, count, exposure = np.array(sorted(bins_for_unit), dtype=float).T
        bins = np.r_[left[0], right]
        if not np.array_equal(left, bins[:-1]) or np.any(right <= left):
            raise ValueError(f"Invalid PSTH edges for {key}")
        if edges is None:
            edges = bins
            keep, width = display_bins(edges, native_ms, boundaries)
        elif not np.array_equal(bins, edges):
            raise ValueError(f"PSTH bin edges differ for {key}")
        counts = np.add.reduceat(count, keep[:-1])
        seconds = np.add.reduceat(exposure, keep[:-1])
        rates[key] = np.divide(counts, seconds, out=np.full(counts.shape, np.nan), where=seconds > 0)
    return edges[keep], rates, width


def read_spikes(run, expected_counts, trials):
    by_unit = {uid: defaultdict(list) for uid in expected_counts}
    for row in rows(run / "raster_spikes.csv"):
        uid, trial_id = row["unit_id"], int(row["trial_id"])
        if uid not in by_unit or trial_id not in trials:
            raise ValueError(f"Unexpected raster row for {uid}, trial {trial_id}.")
        by_unit[uid][trial_id].append(float(row["relative_ms"]))
    for uid, by_trial in by_unit.items():
        if sum(map(len, by_trial.values())) != expected_counts[uid]:
            raise ValueError(f"Raster count for {uid} differs from run_summary.json.")
    return by_unit


def save(fig, out, name, title, *, tight=False):
    fig.suptitle(f"Set 7 | Stage 6 | {title}", ha="center")
    path = out / name
    try:
        with NamedTemporaryFile(dir=out, suffix=".png", delete=False) as stream:
            temp = Path(stream.name)
        try:
            fig.savefig(temp, dpi=220, bbox_inches="tight" if tight else None)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    finally:
        plt.close(fig)
    print(path)


def workflow(out, meta):
    steps = (
        ("Select putative single units", f"{meta['n_units']} units from Stage 4 quality control"),
        ("Recover tone presentation order", f"{meta['n_conditions']} conditions in the stimulus log"),
        ("Match tones to TTL pulses", "Pair by presentation order and check pulse timing"),
        ("Select complete trial windows", f"{meta['n_included_trials']} of {meta['n_trials']} trials retained"),
        ("Align spike times to onset", "Set the electrical TTL rising edge to 0 ms"),
        ("Build rasters and PSTHs", f"Count spikes in {meta['bin_ms']:g} ms bins and divide by exposure"),
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.9), constrained_layout=True)
    renderer = fig.canvas.get_renderer()
    name_font, detail_font = FontProperties(size=14, weight="bold"), FontProperties(size=11)
    widest = max(renderer.get_text_width_height_descent(line, font, False)[0]
                 for name, detail in steps for line, font in ((name, name_font), (detail, detail_font)))
    width = widest * 72 / fig.dpi + 20
    height, gap = 42, 15
    pitch = height + gap
    ax.set(xlim=(-10, width + 10), ylim=(-height/2-5, (len(steps)-1)*pitch+height/2+5), aspect="equal")
    ax.axis("off")
    for i, (name, detail) in enumerate(steps):
        y = (len(steps)-1-i) * pitch
        ax.add_patch(FancyBboxPatch((0, y-height/2), width, height,
                     boxstyle="round,pad=0,rounding_size=7", facecolor="white", edgecolor="black", linewidth=1.2))
        ax.text(width/2, y+8, name, ha="center", va="center", fontproperties=name_font)
        ax.text(width/2, y-9, detail, ha="center", va="center", fontproperties=detail_font)
        if i < len(steps)-1:
            ax.annotate("", xy=(width/2, y-height/2-gap), xytext=(width/2, y-height/2),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2))
    save(fig, out, "Fig1_workflow.png", "Processing workflow", tight=True)


def panel_title(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", pad=9)


def style_axes(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#96a8b2")
    ax.tick_params(length=3, color="#96a8b2")


def mark_tone(ax, trials, shade=False):
    durations = {t.duration for t in trials}
    ax.axvline(0, color=MUTED, lw=.8, ls="--", alpha=.75)
    if len(durations) == 1:
        offset = durations.pop()
        ax.axvline(offset, color=MUTED, lw=.8, ls=":", alpha=.75)
        if shade:
            ax.axvspan(0, offset, color=ORANGE, alpha=.065, zorder=0)
        # A short bar labels the stimulus interval without covering any data.
        trans = ax.get_xaxis_transform()
        ax.plot([0, offset], [1.009, 1.009], transform=trans, lw=2.4, color=ORANGE,
                clip_on=False, solid_capstyle="butt")


def bin_label(edges, width):
    if np.allclose(np.diff(edges), width, atol=1e-7, rtol=0):
        return f"{width:g} ms bins"
    return f"bins up to {width:g} ms"


def population(out, units, pooled, edges, rates, trials, width, example):
    matrix = np.array([rates[u, None] - pooled[u][0] for u in units])
    bound = max(1.0, float(np.nanmax(abs(matrix))))
    # A single shared continuous scale keeps large and small changes legible.
    norm = AsinhNorm(linear_width=1, vmin=-bound, vmax=bound)
    pos = [k*10.**p for p in range(int(np.floor(np.log10(bound)))+1)
           for k in (1, 3) if k*10.**p <= bound]
    scale_ticks = [-v for v in reversed(pos)] + [0] + pos
    y = np.arange(len(units))
    fig = plt.figure(figsize=(11.4, max(5.9, .235*len(units)+2.05)))
    grid = fig.add_gridspec(1, 2, left=.105, right=.975, top=.84, bottom=.255,
                            width_ratios=(1.85, 1), wspace=.085)
    heat = fig.add_subplot(grid[0, 0])
    dots = fig.add_subplot(grid[0, 1], sharey=heat)
    mesh = heat.pcolormesh(edges, np.arange(len(units)+1)-.5, matrix, norm=norm,
                           cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#cccccc"))
    heat.hlines(np.arange(len(units)-1)+.5, edges[0], edges[-1], colors="white", linewidth=.45)
    heat.set_yticks(y, [u.removeprefix("Set7_") for u in units])
    heat.set(xlabel=TIME_LABEL, ylabel="Unit (ranked by rate change)",
             ylim=(len(units)-.5, -.5), xlim=(edges[0], edges[-1]))
    panel_title(heat, "A", f"Change from baseline | {len(trials):,} trials, {bin_label(edges, width)}")
    mark_tone(heat, trials)
    base, during = np.array([pooled[u] for u in units]).T
    peak = max(1., np.max(base), np.max(during))
    dots.set_axisbelow(True)
    dots.grid(axis="y", color=GRID, lw=.55, alpha=.75)
    dots.hlines(y, np.minimum(base, during), np.maximum(base, during), color=GRAY, lw=1.5)
    dots.scatter(base, y, s=31, facecolor="white", edgecolor=BLUE, lw=1.3, label="Pre-tone", zorder=3)
    dots.scatter(during, y, s=24, marker="D", color=ORANGE, edgecolor="white", lw=.35,
                 label="During tone", zorder=4)
    dots.tick_params(axis="y", left=False, labelleft=False)
    dots.set(xlabel="Mean firing rate (spikes/s)", xlim=(-.035*peak, peak*1.06))
    dots.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    panel_title(dots, "B", "Pre-tone and tone firing rates")
    for ax in (heat, dots):
        style_axes(ax)
    dots.spines["left"].set_visible(False)
    for label, uid in zip(heat.get_yticklabels(), units):
        if uid == example:
            label.set_weight("bold")
    # Put both keys on a single footer row with margins independent of tick labels.
    rect = heat.get_position()
    cax = fig.add_axes([rect.x0, .126, rect.width*.77, .015])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=scale_ticks,
                       format=FuncFormatter(lambda x, _: f"{x:g}"))
    bar.ax.minorticks_off()
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, pad=2)
    bar.set_label("Change in firing rate (spikes/s, asinh scale)")
    rect = dots.get_position()
    fig.legend(*dots.get_legend_handles_labels(), loc="center left",
               bbox_to_anchor=(rect.x0, .105), frameon=False, ncol=2,
               handletextpad=.35, columnspacing=1.15, borderaxespad=0)
    save(fig, out, "Fig2_population_response.png", f"Tone responses across {len(units)} units")


def condition_labels(stimuli, blocks):
    labels = [f"{blocks[s][0].frequency/1000:.2f}".rstrip("0").rstrip(".") for s in stimuli]
    if len(set(labels)) == len(labels):
        return labels, "Tone frequency (kHz)"
    return [f"{label} / {s}" for label, s in zip(labels, stimuli)], "Frequency (kHz) / stimulus ID"


def across_tones(out, unit, stimuli, blocks, spikes, edges, rates, width, *,
                 filename, focus=None, vmax=None):
    labels, ylabel = condition_labels(stimuli, blocks)
    fig = plt.figure(figsize=(11.6, 5.95))
    grid = fig.add_gridspec(1, 3, left=.090, right=.935, top=.84, bottom=.19,
                            width_ratios=(1, 1, .031), wspace=.095)
    raw = fig.add_subplot(grid[0, 0])
    heat = fig.add_subplot(grid[0, 1], sharey=raw, sharex=raw)
    cax = fig.add_subplot(grid[0, 2])
    all_trials = [t for s in stimuli for t in blocks[s]]
    short = unit.removeprefix("Set7_")
    selected = stimuli.index(focus) if focus is not None else None
    if selected is not None:
        raw.axhspan(selected-.5, selected+.5, color=ORANGE, alpha=.09, zorder=0)
    # Give each condition the same band on both panels. Even silent repetitions occupy a row.
    for index, sid in enumerate(stimuli):
        block = blocks[sid]
        x, y = [], []
        for j, trial in enumerate(block):
            times = spikes.get(trial.trial_id, ())
            row = index-.5+(j+.5)/len(block)
            x.extend(times)
            y.extend([row]*len(times))
        raw.scatter(x, y, s=3.1, color=ORANGE if sid == focus else INK,
                    edgecolors="none", alpha=.86, zorder=2)
    mat = np.array([rates[unit, s] for s in stimuli])
    if vmax is None:
        vmax = np.nanmax(mat, initial=1.0)
    mesh = heat.pcolormesh(edges, np.arange(len(stimuli)+1)-.5, mat,
                           cmap=plt.get_cmap("Blues").with_extremes(bad="#cccccc"),
                           vmin=0, vmax=vmax)
    ticks = np.linspace(0, len(stimuli)-1, min(5, len(stimuli))).round().astype(int)
    if selected is not None:
        heat.plot([-.012], [selected], marker=">", ms=5, color=ORANGE, clip_on=False,
                  transform=heat.get_yaxis_transform(), zorder=4)
        spacing = max(1, int(np.ceil(len(stimuli)/14)))
        ticks = sorted({selected, *(int(i) for i in ticks if abs(i-selected) >= spacing)})
    raw.set_yticks(ticks, [labels[i] for i in ticks])
    raw.set(xlim=(edges[0], edges[-1]), ylim=(-.5, len(stimuli)-.5), ylabel=ylabel)
    panel_title(raw, "A", f"Spike raster ({len(all_trials):,} trials)")
    panel_title(heat, "B", f"Firing rate by tone ({bin_label(edges, width)})")
    for ax in (raw, heat):
        ax.set_xlabel(TIME_LABEL)
        style_axes(ax)
        mark_tone(ax, all_trials)
    heat.tick_params(axis="y", left=False, labelleft=False)
    bar = fig.colorbar(mesh, cax=cax)
    bar.set_label("Firing rate (spikes/s)")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2)
    timing_note = ("The bar above each panel marks the tone interval."
                   if len({t.duration for t in all_trials}) == 1 else "Dashed lines mark TTL onset.")
    detail = ("Rasters include silent trials. The PSTH color scale is shared across units."
              if focus is None else f"Orange points mark the {blocks[focus][0].frequency/1000:.2f} kHz trials.")
    fig.supxlabel(f"{detail}  {timing_note}",
                  fontsize=plt.rcParams["legend.fontsize"], y=.035)
    save(fig, out, filename, f"{short} responses across {len(stimuli)} tone conditions")


def single_tone_slide(out, unit, block, spikes, edges, rates, mean_rates, width):
    t = block[0]
    fig = plt.figure(figsize=(12.8, 7.2))
    grid = fig.add_gridspec(2, 1, left=.112, right=.953, top=.855, bottom=.155,
                            height_ratios=(1, 1), hspace=.34)
    raw = fig.add_subplot(grid[0])
    hist = fig.add_subplot(grid[1], sharex=raw)
    pre, during = mean_rates
    short = unit.removeprefix("Set7_")
    for i, trial in enumerate(block, start=1):
        times = spikes.get(trial.trial_id, ())
        raw.vlines(times, i-.31, i+.31, color=INK, lw=1.25)
    raw.set_ylim(.45, len(block)+.55)
    ticks = np.arange(len(block)) if len(block) <= 12 else np.unique(
        np.linspace(0, len(block)-1, 8).round().astype(int))
    raw.set_yticks(ticks+1, [str(block[i].repetition) for i in ticks])
    raw.set_ylabel("Repetition")
    raw.tick_params(axis="x", bottom=False, labelbottom=False)
    raw.grid(axis="y", color=GRID, lw=.45, alpha=.65)
    raw.set_axisbelow(True)
    panel_title(raw, "A", f"Spike raster | {len(block)} trials at {t.attenuation:g} dB attenuation")
    hist.bar(edges[:-1], rates, width=np.diff(edges), align="edge", color=BLUE,
             edgecolor="white", linewidth=.55)
    hist.set(xlabel=TIME_LABEL, ylabel="Firing rate (spikes/s)", xlim=(t.start, t.stop),
             ylim=(0, max(1., np.nanmax(rates), pre)*1.10))
    hist.yaxis.set_major_locator(MaxNLocator(nbins=4))
    panel_title(hist, "B", f"Trial-averaged firing rate ({bin_label(edges, width)})")
    for ax in (raw, hist):
        mark_tone(ax, block, shade=True)
        style_axes(ax)
        ax.spines["left"].set_visible(False)
    raw.spines["bottom"].set_visible(False)
    fig.supxlabel(f"Shading marks the {t.duration:g} ms tone.  Mean firing rate was {pre:.1f} spikes/s "
                  f"before the tone and {during:.1f} spikes/s during the tone.",
                  fontsize=plt.rcParams["legend.fontsize"], y=.025)
    save(fig, out, "Slide_single_tone.png", f"{short} response to a {t.frequency/1000:.2f} kHz tone")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed Stage 6 result directory (default: latest)")
    parser.add_argument("--unit", help="Putative single unit for the example figures")
    parser.add_argument("--stimulus-id", type=int, help="Included stimulus ID to highlight for that unit")
    parser.add_argument("--appendix-only", action="store_true",
                        help="Write only the per-unit raster and PSTH figures for all accepted units")
    args = parser.parse_args()
    run = find_run(args.run)
    meta = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    trials, blocks = read_trials(run, meta)
    units = sorted(meta["raster_spike_counts_by_unit"])
    if not units or len(units) != meta["n_units"]:
        raise ValueError("The run must contain valid Stage 4 units.")
    rate = epoch_rates(run, trials, units)
    pooled = {u: rate(u, trials.values()) for u in units}
    units.sort(key=lambda u: (pooled[u][0]-pooled[u][1], u))
    unit = args.unit or units[0]
    if unit not in pooled:
        parser.error(f"Unknown unit {unit}. Available: {', '.join(units)}")
    stimuli = sorted(blocks, key=lambda s: (blocks[s][0].frequency, blocks[s][0].attenuation, s))
    condition = {s: rate(unit, blocks[s]) for s in stimuli}
    # Select among the best-replicated conditions, breaking equal contrasts by ID.
    most_trials = max(map(len, blocks.values()))
    eligible = sorted(s for s in stimuli if len(blocks[s]) == most_trials)
    focus = args.stimulus_id
    if focus is None:
        focus = max(eligible, key=lambda s: condition[s][1]-condition[s][0])
    if focus not in blocks:
        parser.error(f"Stimulus ID {focus} has no included trials. Available: {sorted(stimuli)}")
    boundaries = sorted({x for t in trials.values() for x in (t.start, t.duration, t.stop)})
    edges, rates, width = read_psth(run, units, stimuli, meta["bin_ms"], boundaries)
    spikes = read_spikes(run, meta["raster_spike_counts_by_unit"], trials)
    out = run / "Report_Figures"
    appendix = out / "Accepted_Units"
    appendix.mkdir(parents=True, exist_ok=True)
    if not args.appendix_only:
        print(f"Run: {run}\nExample: {unit}, stimulus {focus}, {blocks[focus][0].frequency:g} Hz")
        workflow(out, meta)
        population(out, units, pooled, edges, rates, trials.values(), width, unit)
        across_tones(out, unit, stimuli, blocks, spikes[unit], edges, rates, width,
                     filename="Fig3_unit_by_tone.png", focus=focus)
        single_tone_slide(out, unit, blocks[focus], spikes[unit], edges, rates[unit, focus], condition[focus], width)

    vmax = max(np.nanmax(rates[uid, sid], initial=1.0) for uid in units for sid in stimuli)
    for uid in sorted(units):
        across_tones(appendix, uid, stimuli, blocks, spikes[uid], edges, rates, width,
                     filename=f"{uid}_raster_psth.png", vmax=vmax)


if __name__ == "__main__":
    main()
