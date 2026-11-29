"""Generate Set 7 frequency-response figures from a completed Stage 6 export."""

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator


STAGE = Path(__file__).resolve().parents[1]
if STAGE.name == "Submission":
    STAGE = STAGE.parent
INPUTS = ("run_summary.json", "trials.csv", "unit_trials.csv", "raster_spikes.csv")
BLUE, ORANGE, GRAY = "#216da1", "#b64a23", "#7695ab"
MIN_DISPLAY_SPIKES = 10  # A display threshold for vector strength, not a significance test.
# Set 7 stimuli.m, x.ampl_dBSPL_at_1000Hz_0dB_att. Applies only at 1 kHz.
ZERO_ATTENUATION_DB_SPL_AT_1_KHZ = 90.0
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.weight": "normal", "text.color": "black",
    "figure.titlesize": 18, "figure.titleweight": "bold", "figure.labelsize": 12,
    "axes.titlesize": 14, "axes.titleweight": "normal", "axes.labelsize": 12,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def find_run(path):
    if path is None:
        root = STAGE.parent / "Set7_Stage6" / "Result"
        candidates = sorted(root.glob("*_Set7_stimulus"), reverse=True)
    else:
        candidates = [path.expanduser().resolve()]
    for run in candidates:
        if all((run / name).is_file() for name in INPUTS):
            return run
    raise ValueError("No completed Stage 6 export found. Specify its directory with --run.")


@dataclass
class Responses:
    units: list
    freq: np.ndarray
    attenuation: float
    repetitions: np.ndarray
    baseline: np.ndarray
    tone: np.ndarray
    change: np.ndarray
    sem: np.ndarray
    pooled_change: np.ndarray
    n_spikes: np.ndarray
    strength: np.ndarray
    trials_with_tone_spikes: np.ndarray


def read_responses(run):
    meta = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    units = sorted(meta["raster_spike_counts_by_unit"])
    if (meta["dataset"] != "Set7" or meta["unit_selection"] != "Step 4 putative_single_unit"
            or not units or len(units) != meta["n_units"]):
        raise ValueError("A Set 7 Stage 6 export of accepted units is required.")
    unit_index = {uid: i for i, uid in enumerate(units)}
    trials = [t for t in csv_rows(run / "trials.csv") if int(t["included"])]
    trial_index = {int(t["trial_id"]): i for i, t in enumerate(trials)}
    if not trials or len(trials) != meta["n_included_trials"] or len(trial_index) != len(trials):
        raise ValueError("Missing or duplicate included trials.")
    fs = float(meta["sample_rate_hz"])
    subdivision = int(meta["ticks_per_sample"])
    pre_seconds = np.array([-float(t["window_start_ms"])/1000 for t in trials])
    onset_samples = np.array([int(t["ttl_onset_acq_sample"]) for t in trials])
    tone_ticks = subdivision * (np.array([int(t["ttl_offset_acq_sample"]) for t in trials]) - onset_samples)
    tick_rate = fs * subdivision
    tones = np.array([float(t["frequency_hz"]) for t in trials])
    levels = {float(t["attenuation_db"]) for t in trials}
    if len(levels) != 1:
        raise ValueError("This fixed-level analysis requires one attenuation setting per input run.")
    if (fs <= 0 or subdivision <= 0 or not np.isfinite(tones).all() or np.any(tones <= 0)
            or not np.isfinite(pre_seconds).all() or np.any(pre_seconds <= 0) or np.any(tone_ticks <= 0)):
        raise ValueError("Invalid frequency, exposure or sampling clock in the trial table.")
    freq, col, repetitions = np.unique(tones, return_inverse=True, return_counts=True)
    if len(freq) < 2:
        raise ValueError("A frequency-response curve requires at least two tested frequencies.")

    shape = len(units), len(trials)
    pre_count = np.full(shape, -1, dtype=int)
    tone_count = np.full(shape, -1, dtype=int)
    for row in csv_rows(run / "unit_trials.csv"):
        i, j = unit_index[row["unit_id"]], trial_index[int(row["trial_id"])]
        if pre_count[i, j] != -1 or row["stimulus_id"] != trials[j]["stimulus_id"]:
            raise ValueError("Duplicate or mismatched unit/trial entry.")
        pre_count[i, j], tone_count[i, j] = int(row["pre_spikes"]), int(row["tone_spikes"])
    if min(pre_count.min(), tone_count.min()) < 0:
        raise ValueError("Incomplete unit/trial counts. Silent trials must have explicit zeros.")
    pre_rate = pre_count / pre_seconds
    tone_rate = tone_count / (tone_ticks / tick_rate)
    delta = tone_rate - pre_rate

    # Use individual spike ticks; the Stage 6 PSTH bins cannot resolve carrier cycles.
    vectors = np.zeros((len(units), len(freq)), dtype=complex)
    raster_tone_counts = np.zeros(shape, dtype=int)
    raster_total = np.zeros(len(units), dtype=int)
    for row in csv_rows(run / "raster_spikes.csv"):
        i, j = unit_index[row["unit_id"]], trial_index[int(row["trial_id"])]
        tick = int(row["relative_tick"])
        raster_total[i] += 1
        if (row["stimulus_id"] != trials[j]["stimulus_id"] or tick != int(row["recording_tick"])
                - subdivision * (onset_samples[j] - int(meta["first_acquisition_sample"]))):
            raise ValueError("The spike and trial clocks or stimulus identifiers disagree.")
        if 0 <= tick < tone_ticks[j]:
            phase_cycles = (tones[j] * tick / tick_rate) % 1.0
            vectors[i, col[j]] += np.exp(2j * np.pi * phase_cycles)
            raster_tone_counts[i, j] += 1
    if (not np.array_equal(raster_tone_counts, tone_count) or
            raster_total.tolist() != [meta["raster_spike_counts_by_unit"][u] for u in units]):
        raise ValueError("Raster spike counts disagree with the Stage 6 export.")

    baseline, tone, sem = (np.zeros(vectors.shape) for _ in range(3))
    n_spikes = np.zeros(vectors.shape, dtype=int)
    trials_with_tone_spikes = np.zeros_like(n_spikes)
    for k, n in enumerate(repetitions):
        select = col == k
        baseline[:, k] = pre_rate[:, select].mean(axis=1)
        tone[:, k] = tone_rate[:, select].mean(axis=1)
        sem[:, k] = delta[:, select].std(axis=1, ddof=1)/np.sqrt(n) if n > 1 else np.nan
        n_spikes[:, k] = tone_count[:, select].sum(axis=1)
        trials_with_tone_spikes[:, k] = np.count_nonzero(tone_count[:, select], axis=1)
    strength = np.divide(np.abs(vectors), n_spikes, out=np.full(vectors.shape, np.nan), where=n_spikes > 0)
    return Responses(units, freq, levels.pop(), repetitions, baseline, tone, tone-baseline,
                     sem, delta.mean(axis=1), n_spikes, np.clip(strength, 0, 1), trials_with_tone_spikes)


def extrema(change):
    """All tied positive maxima and negative minima of a non-flat tuning curve."""
    tol = 1e-9  # spikes/s; suppress floating-point differences only.
    empty = np.array([], dtype=int)
    if np.ptp(change) <= tol:
        return empty, empty
    high, low = change.max(), change.min()
    best = np.flatnonzero(np.abs(change-high) <= tol) if high > tol else empty
    trough = np.flatnonzero(np.abs(change-low) <= tol) if low < -tol else empty
    return best, trough


def write_tables(out, data):
    with (out / "frequency_responses.csv").open("w", encoding="utf-8", newline="") as detail, (
            out / "unit_properties.csv").open("w", encoding="utf-8", newline="") as summary:
        rows, units = csv.writer(detail), csv.writer(summary)
        rows.writerow(("unit_id", "frequency_hz", "attenuation_db", "n_trials", "pre_rate_hz", "tone_rate_hz",
                       "delta_rate_hz", "paired_sem_hz", "tone_spikes", "nominal_carrier_vector_strength",
                       "trials_with_tone_spikes"))
        units.writerow(("unit_id", "attenuation_db", "mean_trial_delta_hz", "max_delta_hz", "min_delta_hz",
                        "best_frequencies_hz", "most_suppressed_frequencies_hz", "level_threshold_status"))
        for i, uid in enumerate(data.units):
            d = data.change[i]
            best, trough = extrema(d)
            def frequencies(indices):
                return "|".join(str(data.freq[k]) for k in indices)
            units.writerow((uid, data.attenuation, data.pooled_change[i], d.max(), d.min(),
                            frequencies(best), frequencies(trough), "not_estimable_single_level"))
            for k, f in enumerate(data.freq):
                vs, sem = data.strength[i, k], data.sem[i, k]
                rows.writerow((uid, f, data.attenuation, data.repetitions[k], data.baseline[i, k],
                               data.tone[i, k], d[k], sem if np.isfinite(sem) else "",
                               data.n_spikes[i, k], vs if np.isfinite(vs) else "",
                               data.trials_with_tone_spikes[i, k]))


def save(fig, out, filename, title):
    fig.suptitle(f"Set 7 | Stage 7 | {title}")
    try:
        fig.savefig(out / filename, dpi=220, facecolor="white")
    finally:
        plt.close(fig)


def workflow(out, data):
    steps = (
        ("Select accepted units", f"{len(data.units)} putative single units from Stage 6"),
        ("Group trials by tone frequency", f"{len(data.freq)} frequencies at {data.attenuation:g} dB attenuation"),
        ("Measure the rate change", "Subtract each trial's pre-tone rate from its tone rate"),
        ("Construct frequency-response curves", "Average signed rate changes over repetitions"),
        ("Locate peaks and troughs", "Identify best frequency and strongest suppression"),
        ("Measure synchronization", "Relate in-tone spikes to nominal carrier phase"),
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.9), layout="constrained")
    renderer = fig.canvas.get_renderer()
    fonts = FontProperties(size=14, weight="bold"), FontProperties(size=11)
    width = 20 + 72/fig.dpi * max(renderer.get_text_width_height_descent(text, font, False)[0]
                                  for pair in steps for text, font in zip(pair, fonts))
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


def frequency_axis(ax, freq):
    khz = freq / 1000
    anchors = np.array([4, 6, 8, 12, 16])
    ticks = anchors[(anchors >= khz[0]) & (anchors <= khz[-1])]
    if len(ticks) < 2:
        ticks = khz[np.linspace(0, len(khz)-1, min(5, len(khz))).round().astype(int)]
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.4g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Tone frequency (kHz)")


def heatmap(ax, data, values, *, unit_order=None, **kwargs):
    # Geometric midpoints give the displayed columns their correct widths in octaves.
    x = np.log2(data.freq/1000)
    middle = (x[1:]+x[:-1])/2
    edges = 2**np.r_[2*x[0]-middle[0], middle, 2*x[-1]-middle[-1]]
    order = np.arange(len(data.units)) if unit_order is None else unit_order
    y = np.arange(len(order))
    mesh = ax.pcolormesh(edges, np.arange(len(y)+1)-.5, values[order], shading="flat", **kwargs)
    ax.set(ylim=(len(y)-.5, -.5), xlim=(edges[0], edges[-1]))
    ax.set_yticks(y, [data.units[i].removeprefix("Set7_") for i in order])
    frequency_axis(ax, data.freq)
    return mesh


def population(out, data):
    order = np.argsort(-data.pooled_change, kind="stable")
    means = data.pooled_change[order]
    fig = plt.figure(figsize=(12.8, max(6.6, .28*len(order)+2.15)))
    grid = fig.add_gridspec(1, 2, left=.095, right=.965, top=.855, bottom=.235,
                            width_ratios=(1.95, 1), wspace=.105)
    ax = fig.add_subplot(grid[0, 0])
    mag = fig.add_subplot(grid[0, 1], sharey=ax)
    bound = max(1., float(np.max(np.abs(data.change))))
    mesh = heatmap(ax, data, data.change, unit_order=order, cmap="RdBu_r",
                   norm=AsinhNorm(linear_width=1, vmin=-bound, vmax=bound))
    ax.set_title(f"A   Response by frequency at {data.attenuation:g} dB attenuation", loc="left", pad=10)
    ax.set_ylabel("Putative single unit")
    ax.hlines(np.arange(len(order)-1)+.5, *ax.get_xlim(), colors="white", lw=.5, alpha=.75)
    ax.tick_params(axis="y", length=0)
    # Label the nonlinear color scale in actual spikes/s, with an explicit central zero.
    positive = [n*10.**p for p in range(int(np.floor(np.log10(bound)))+1)
                for n in (1, 3) if n*10.**p <= bound]
    ticks = [-v for v in reversed(positive)] + [0] + positive
    rect = ax.get_position()
    cax = fig.add_axes([rect.x0+.08*rect.width, .105, .84*rect.width, .023])
    colorbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=ticks,
                            format=FuncFormatter(lambda value, _: f"{value:g}"))
    colorbar.ax.minorticks_off()
    colorbar.outline.set_visible(False)
    colorbar.set_label("Tone minus pre-tone rate (spikes/s, asinh scale)")

    bars = mag.barh(np.arange(len(order)), means, height=.56,
                    color=np.where(means < 0, BLUE, ORANGE))
    mag.axvline(0, color=".35", lw=1)
    lo, hi = min(0., means.min()), max(0., means.max())
    pad = .17*max(1., hi-lo)
    mag.set_xlim(lo-pad, hi+pad)
    mag.bar_label(bars, labels=[f"{v:+.2f}" if v != 0 else "0" for v in means],
                  padding=3, fontsize=9)
    mag.tick_params(axis="y", left=False, labelleft=False)
    mag.set_xlabel("Mean change (spikes/s)")
    mag.set_title("B   Mean across trials", loc="left", pad=10)
    mag.spines[["top", "right", "left"]].set_visible(False)
    higher = np.count_nonzero(means > 0)
    lower = np.count_nonzero(means < 0)
    equal = len(means) - higher - lower
    directions = f"{higher} above baseline, {lower} below" + (f", {equal} equal" if equal else "")
    pos = mag.get_position()
    fig.text(pos.x0 + pos.width/2, .088, f"{directions}\nDirection of the observed mean change",
             ha="center", va="center", fontsize=10)
    save(fig, out, "Fig2_population_tuning.png", f"Frequency responses across {len(data.units)} units")


def curve(ax, data, i, *, color=BLUE, show_sem=True, mark_extrema=True):
    x = data.freq/1000
    d, error = data.change[i], data.sem[i]
    if show_sem:
        ax.fill_between(x, d-error, d+error, color=color, alpha=.13, linewidth=0)
    line, = ax.plot(x, d, color=color, lw=1.6, marker=".", ms=3.3)
    if mark_extrema:
        for indices, marker, ink in zip(extrema(d), ("^", "v"), (ORANGE, BLUE)):
            ax.scatter(x[indices], d[indices], marker=marker, s=46, facecolors=ink,
                       edgecolors="white", linewidths=.7, zorder=4)
    return line


def curve_axes(ax, freq):
    x = freq/1000
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#e7ecf0", lw=.65)
    ax.axhline(0, color=".45", ls="--", lw=.9, zorder=1)
    frequency_axis(ax, freq)
    ax.set_xlim(x[0]*.975, x[-1]*1.025)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#95a5af")
    ax.tick_params(length=3, color="#95a5af")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def curve_pages(out, data):
    key = [Patch(facecolor=BLUE, alpha=.16, label="±1 paired-trial SEM")]
    for marker, ink, label in (("^", ORANGE, "Largest observed increase"), ("v", BLUE, "Largest observed decrease")):
        key.append(Line2D([], [], ls="", marker=marker, color=ink, label=label, markersize=7))
    for page, start in enumerate(range(0, len(data.units), 6), 1):
        n_units = min(6, len(data.units)-start)
        nrows = (n_units+1)//2
        fig = plt.figure(figsize=(11.6, 2.35*nrows+1.6))
        grid = fig.add_gridspec(nrows, 2, left=.09, right=.977, top=.865, bottom=.112,
                                hspace=.44, wspace=.20)
        fig.legend(handles=key, loc="upper center", bbox_to_anchor=(.5,.936),
                   ncol=3, frameon=False, handlelength=1.15, columnspacing=2.3)
        for n in range(n_units):
            i = start+n
            row, col = divmod(n, 2)
            # A single unit in the final row uses the full page width.
            slot = grid[row, :] if col == 0 and n == n_units-1 else grid[row, col]
            ax = fig.add_subplot(slot)
            curve_axes(ax, data.freq)
            curve(ax, data, i)
            ax.set_title(data.units[i].removeprefix("Set7_"), loc="left", pad=5)
            ax.tick_params(axis="x", bottom=True, labelbottom=True, pad=3)
            ax.set_xlabel("")
        fig.supylabel("Tone minus pre-tone firing rate (spikes/s)", x=.018)
        fig.supxlabel("Tone frequency (kHz)", y=.043)
        fig.text(.5, .013, "Triangles mark extrema of the mean change across tested frequencies. "
                 "Each unit has its own rate scale.", ha="center", fontsize=10)
        save(fig, out, f"Fig3_frequency_curves_{page:02d}.png", f"Frequency-response curves | page {page}")


def synchronization(out, data):
    supported = data.n_spikes >= MIN_DISPLAY_SPIKES
    coverage = supported.sum(axis=1)
    order = np.argsort(-coverage, kind="stable")
    shown = order[coverage[order] > 0]
    heights = [max(4, len(order))]
    if shown.size:
        heights.append(max(4, len(shown)))
    fig = plt.figure(figsize=(10.8, max(5.1, .245*sum(heights)+2.6)), layout="constrained")
    grid = fig.add_gridspec(len(heights), 2, height_ratios=heights, width_ratios=(1,.027))
    counts_ax = fig.add_subplot(grid[0, 0])
    counts = heatmap(counts_ax, data, data.n_spikes, unit_order=order, cmap="Blues",
                     vmin=0, vmax=max(1, data.n_spikes.max()))
    counts_ax.set_title(f"A   In-tone spike counts across all {len(order)} units", loc="left", pad=7)
    counts_ax.set_ylabel("Unit")
    counts_ax.tick_params(axis="y", length=0)
    counts_ax.hlines(np.arange(len(order)-1)+.5, *counts_ax.get_xlim(), lw=.45, color="white")
    bar = fig.colorbar(counts, cax=fig.add_subplot(grid[0, 1]), label="Spikes across repetitions")
    bar.locator = MaxNLocator(nbins=5, integer=True)
    bar.update_ticks()
    bar.outline.set_visible(False)
    if shown.size:
        counts_ax.set_xlabel("")
        section = fig.add_subplot(grid[1, 0], sharex=counts_ax)
        masked = np.ma.masked_where(~supported, data.strength)
        mesh = heatmap(section, data, masked, unit_order=shown, vmin=0, vmax=1,
                       cmap=plt.get_cmap("viridis").with_extremes(bad="#e6e7e8"))
        section.set_title(f"B   Vector strength for conditions with ≥{MIN_DISPLAY_SPIKES} spikes",
                          loc="left", pad=7)
        section.set_ylabel("Unit")
        section.tick_params(axis="y", length=0)
        section.hlines(np.arange(len(shown)-1)+.5, *section.get_xlim(), lw=.6, color="white")
        fig.colorbar(mesh, cax=fig.add_subplot(grid[1, 1]), label="Vector strength",
                     ticks=[0,.5,1]).outline.set_visible(False)
        note = (f"Shown: {supported.sum()}/{supported.size} unit–frequency pairs across "
                f"{len(shown)}/{len(data.units)} units. Gray cells fall below the display cutoff.")
    else:
        note = f"No unit–frequency pair reached {MIN_DISPLAY_SPIKES} spikes for display."
    fig.supxlabel(f"{note}\nNominal carrier phase is calculated from electrical TTL onset. "
                  "Vector strength is descriptive.", fontsize=10)
    save(fig, out, "Fig4_synchronization.png", "Spike counts and vector strength")


def example_slide(out, data):
    order = np.argsort(-data.pooled_change, kind="stable")
    paired = len(order) > 1
    ids = order[[0, -1]] if paired else order
    colors = (ORANGE, BLUE)[:len(ids)]
    names = [data.units[i].removeprefix("Set7_") for i in ids]
    fig = plt.figure(figsize=(12.8, 7.2))
    grid = fig.add_gridspec(2, len(ids), left=.080, right=.978, top=.862, bottom=.115,
                            width_ratios=(1.5, 1) if paired else (1,),
                            height_ratios=(.65, 1.35), wspace=.19, hspace=.30)
    compare = fig.add_subplot(grid[:, 0])
    curve_axes(compare, data.freq)
    compare.set_title("A   Frequency-response curves", loc="left", pad=9)
    compare.set_ylabel("Tone minus pre-tone rate (spikes/s)")
    lines = [curve(compare, data, i, color=c, show_sem=False, mark_extrema=False)
             for i, c in zip(ids, colors)]
    compare.legend(lines, names, loc="best", ncol=len(ids), frameon=False, handlelength=2)
    if paired:
        # The summary bars use the same signed, trial-averaged values as Fig2.
        mean_ax = fig.add_subplot(grid[0, 1])
        means = data.pooled_change[ids]
        bars = mean_ax.barh(names, means, height=.48, color=colors)
        mean_ax.invert_yaxis()
        mean_ax.axvline(0, color=".5", lw=.9)
        low, high = min(0., means.min()), max(0., means.max())
        pad = .21 * max(1., high-low)
        mean_ax.set_xlim(low-pad, high+pad)
        mean_ax.bar_label(bars, labels=[f"{v:+.2f}" for v in means], padding=4)
        mean_ax.set_title("B   Mean change across trials (spikes/s)", loc="left", pad=7)
        mean_ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        mean_ax.tick_params(axis="y", length=0)
        mean_ax.spines[["top", "right", "left"]].set_visible(False)

        zoom_index = min(range(len(ids)), key=lambda j: np.max(np.abs(data.change[ids[j]])))
        i = ids[zoom_index]
        detail = fig.add_subplot(grid[1, 1], sharex=compare)
        curve_axes(detail, data.freq)
        curve(detail, data, i, color=colors[zoom_index], mark_extrema=False)
        detail.set_title(f"C   {names[zoom_index]} on an expanded scale", loc="left", pad=7)
        detail.set_ylabel("Rate change (spikes/s)")
        sem_key = Patch(facecolor=colors[zoom_index], alpha=.18, label="±1 paired-trial SEM")
        detail.legend(handles=[sem_key], loc="best", frameon=False, handlelength=1.3)
    save(fig, out, "Slide_frequency_tuning.png", f"Tone responses at {data.attenuation:g} dB attenuation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed Set 7 Stage 6 result (default: latest)")
    args = parser.parse_args()
    run = find_run(args.run)
    data = read_responses(run)
    result = STAGE / "Result"
    result.mkdir(exist_ok=True)
    dest = result / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_Set7_frequency")
    with TemporaryDirectory(dir=result) as tmp:
        out = Path(tmp) / "completed"
        figures = out / "Report_Figures"
        figures.mkdir(parents=True)
        write_tables(out, data)
        workflow(figures, data)
        population(figures, data)
        curve_pages(figures, data)
        synchronization(figures, data)
        example_slide(figures, data)
        summary = dict(stage6_run=str(run.resolve()), dataset="Set7", units=data.units,
                       n_frequencies=len(data.freq), n_included_trials=int(data.repetitions.sum()),
                       attenuation_db=data.attenuation, level_threshold_status="not_estimable_single_level",
                       zero_attenuation_db_spl_at_1khz=ZERO_ATTENUATION_DB_SPL_AT_1_KHZ,
                       nominal_db_spl_at_1khz=ZERO_ATTENUATION_DB_SPL_AT_1_KHZ - data.attenuation,
                       test_frequency_spl_calibration="Frequency-specific SPL values unavailable for the tested tones",
                       synchronization_reference="Nominal carrier phase relative to electrical TTL onset",
                       min_spikes_displayed_for_synchronization=MIN_DISPLAY_SPIKES)
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        out.rename(dest)
    print(f"Stage 7 figures and tables: {dest}")


if __name__ == "__main__":
    main()
