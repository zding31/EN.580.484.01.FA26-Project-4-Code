"""Plot two single-unit summary figures from matched Set 7 Stage 4, 6 and 7 exports.

Run from any working directory in the existing Group Project tree.
Default: python plot_set7_summary.py (two figures per accepted unit, grouped by unit)
Single unit: python plot_set7_summary.py --unit U0014
Optional: --stage7-run PATH
The report selections are copied into Report_Figures in the same output directory.

Figure 1 shows the response direction across the tested tones and the observed
peak and trough. Net enhancement selects the largest increase and net suppression
selects the largest decrease. With unclear direction we illustrate the largest
absolute change without assigning a preferred frequency. All ties are marked
on the curve and the lowest tied frequency is used for the phase display.
Figure 2 folds the same in-tone spikes into ten cycles for the raster and one
cycle for the period histogram, both referenced to electrical TTL onset.
"""

import argparse
import json
from shutil import copy2
import sys
from datetime import datetime
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


SUMMARY = Path(__file__).resolve().parents[1]
PROJECT = SUMMARY.parent
for stage in (4, 6, 7):
    sys.path.insert(0, str(PROJECT / f"Set7_Stage{stage}" / "code"))

from plot_stage4 import autocorrelogram_counts
from plot_stage6 import BLUE, ORANGE, GRAY, INK, rows, read_psth, read_trials, style_axes
from plot_stage7 import MIN_DISPLAY_SPIKES, extrema, frequency_axis


# Figure names are shared by the unit folders and the report copies.
REPORT_PANELS = {
    "Fig1_auditory_tuning_Set7_U0014.png": "",
    "Fig1_auditory_tuning_Set7_U0042.png": "",
    "Fig2_spike_phase_Set7_U0014.png": "",
    "Fig1_auditory_tuning_Set7_U0117.png": "Supplement",
}


def metadata(run):
    return json.loads((run / "run_summary.json").read_text(encoding="utf-8"))


def recorded_run(recorded, stage):
    # Preserve the upstream run identity if the project folder has moved.
    local = PROJECT / f"Set7_Stage{stage}" / "Result" / PureWindowsPath(recorded).name
    for path in (local, Path(recorded)):
        if (path / "run_summary.json").is_file():
            return path
    raise FileNotFoundError(f"Missing linked Stage {stage} run: {recorded}")


def load_examples(run7, unit=None):
    """Read the linked exports once and prepare the requested unit or the QC cohort."""
    m7 = metadata(run7)
    run6 = recorded_run(m7["stage6_run"], 6)
    m6 = metadata(run6)
    run4 = recorded_run(m6["stage4_run"], 4)
    if m7["dataset"] != "Set7" or m6["dataset"] != "Set7":
        raise ValueError("Expected linked Set 7 exports.")
    accepted = {r["unit_id"]: r for r in rows(run4 / "accepted_units.csv")
                if r["status"] == "putative_single_unit"}
    available = m7["units"]
    if not available or len(available) != len(set(available)):
        raise ValueError("The Stage 7 unit list is empty or contains duplicate identifiers.")
    if unit is None and set(available) != set(accepted):
        raise ValueError("The Stage 7 unit list differs from the linked Stage 4 QC cohort.")
    units = available if unit is None else [unit]
    for uid in units:
        if uid not in accepted or uid not in available or uid not in m6["raster_spike_counts_by_unit"]:
            raise ValueError(f"{uid} is missing from the linked Set 7 QC, raster or frequency results.")

    trials, blocks = read_trials(run6, m6)
    if len(trials) != m7["n_included_trials"]:
        raise ValueError("The Stage 6 and Stage 7 trial counts differ.")
    stimuli = sorted(blocks, key=lambda s: blocks[s][0].frequency)
    freq = np.array([blocks[s][0].frequency for s in stimuli])
    if (len(np.unique(freq)) != len(freq) or len(freq) != m7["n_frequencies"]
            or any(t.attenuation != m7["attenuation_db"] for t in trials.values())):
        raise ValueError("Expected one tone condition per frequency at a single attenuation.")
    saved = {uid: {} for uid in units}
    for row in rows(run7 / "frequency_responses.csv"):
        uid = row["unit_id"]
        if uid in saved:
            hz = float(row["frequency_hz"])
            if hz in saved[uid]:
                raise ValueError(f"Duplicate Stage 7 response for {uid} at {hz:g} Hz.")
            saved[uid][hz] = row

    subdivision = int(m6["ticks_per_sample"])
    tick_rate = float(m6["sample_rate_hz"]) * subdivision
    limits = {}
    for row in rows(run6 / "trials.csv"):
        if int(row["included"]):
            start = int(row["ttl_onset_acq_sample"])
            end = int(row["ttl_offset_acq_sample"])
            tid = int(row["trial_id"])
            if end <= start:
                raise ValueError(f"Invalid tone duration on trial {tid}.")
            limits[tid] = ((start - m6["first_acquisition_sample"]) * subdivision,
                           (end - start) * subdivision)
    by_unit = {uid: {tid: [] for tid in trials} for uid in units}
    for row in rows(run6 / "raster_spikes.csv"):
        uid = row["unit_id"]
        if uid in by_unit:
            tid, tick = int(row["trial_id"]), int(row["relative_tick"])
            if (tid not in trials or int(row["stimulus_id"]) != trials[tid].stimulus
                    or int(row["recording_tick"])-limits[tid][0] != tick):
                raise ValueError(f"Raster timestamp or stimulus mismatch for {uid}, trial {tid}.")
            by_unit[uid][tid].append(tick)

    summaries = {}
    for uid in units:
        if set(saved[uid]) != set(freq):
            raise ValueError(f"Stage 7 tuning frequencies and Stage 6 trials disagree for {uid}.")
        times = by_unit.pop(uid)
        if sum(map(len, times.values())) != m6["raster_spike_counts_by_unit"][uid]:
            raise ValueError(f"Incomplete single-unit raster for {uid}.")
        ticks = {tid: np.asarray(ts, dtype=np.int64) for tid, ts in times.items()}
        records = [saved[uid][hz] for hz in freq]
        summary = summarize_unit(uid, freq, records, stimuli, blocks, ticks, limits, tick_rate)
        with np.load(run4 / accepted[uid]["spike_train"], allow_pickle=False) as archive:
            times_s = archive["time_s"]
            if times_s.ndim != 1 or not np.isfinite(times_s).all() or np.any(np.diff(times_s) < 0):
                raise ValueError(f"Invalid Stage 4 spike times for {uid}.")
            summary["acg"] = autocorrelogram_counts(times_s)
        summaries[uid] = summary

    # Each unit selects its own examples. Scan the shared PSTH export just once.
    selected = sorted({stimuli[k] for d in summaries.values() for k in d["examples"]})
    bounds = sorted({x for t in trials.values() for x in (t.start, t.duration, t.stop)})
    edges, psth, bin_ms = read_psth(run6, units, selected, m6["bin_ms"], bounds)
    for d in summaries.values():
        d.update(edges=edges, psth=psth, bin_ms=bin_ms, level=m7["attenuation_db"], run6=run6, run4=run4,
                 min_phase_spikes=int(m7.get("min_spikes_displayed_for_synchronization", MIN_DISPLAY_SPIKES)))
    return summaries


def psth_examples(freq, best, trough, focus):
    """Show an anchor for each observed extremum, then alternate its nearest tones."""
    anchors = [int(indices[0]) for indices in (best, trough) if indices.size]
    if not anchors:
        anchors = [focus]
    selected = list(anchors)
    neighbors = [iter(sorted(range(len(freq)), key=lambda i: abs(np.log2(freq[i]/freq[a]))))
                 for a in anchors]
    limit = min(6, len(freq))
    while len(selected) < limit:
        for candidates in neighbors:
            selected.append(next(i for i in candidates if i not in selected))
            if len(selected) == limit:
                break
    return sorted(selected)


DISPLAY_CYCLES = 10
# Two-sided 95% t critical values for df 1 through 9 (Set 7 has ten sweeps).
T95 = (12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836,
       2.446911851, 2.364624252, 2.306004135, 2.262157163)


def response_direction(change, sweeps, best, trough):
    """Compute a 95% t interval using one mean response per complete sweep."""
    lower = upper = np.nan
    if len(sweeps) >= 2:
        means = sweeps.mean(axis=1)
        df = len(means)-1
        if df <= len(T95):
            critical = T95[df-1]
        else:
            from scipy.stats import t as student_t
            critical = student_t.ppf(.975, df=df)
        margin = critical * np.std(means, ddof=1) / np.sqrt(len(means))
        lower, upper = means.mean()-margin, means.mean()+margin
    tol = 1e-9  # Same rate tolerance as Stage 7 extrema.
    if lower > tol:
        direction, preferred = "Net enhancement", best
    elif upper < -tol:
        direction, preferred = "Net suppression", trough
    else:
        direction, preferred = "No clear net direction", np.array([], dtype=int)
    # An illustrative tone is still useful when there is no directional BF
    # or when a flat response offers no distinct frequency extremum.
    magnitude = np.abs(change)
    illustrative = np.flatnonzero(magnitude.max() - magnitude <= tol)
    focus = int(preferred[0]) if preferred.size else int(illustrative[0])
    return direction, preferred, focus, (lower, upper)


def tone_stability(sweeps, focus, direction, has_preferred):
    """Hold the full-data selection rule fixed and allow ties in each refit."""
    unique = tied = 0
    if len(sweeps) < 2:
        return 0, 0, 0
    total = sweeps.sum(axis=0)
    for sweep in sweeps:
        change = (total-sweep)/(len(sweeps)-1)
        if has_preferred:
            high, low = extrema(change)
            selected = high if direction == "Net enhancement" else low
        else:
            magnitude = np.abs(change)
            selected = np.flatnonzero(magnitude.max()-magnitude <= 1e-9)
        if focus in selected:
            if len(selected) == 1:
                unique += 1
            else:
                tied += 1
    return unique, tied, len(sweeps)


def selection_label(d):
    khz = d["freq"][d["focus"]]/1000
    n = len(d["preferred"])
    if not n:
        return f"{d['direction']}  |  No directional BF assigned  |  Example tone {khz:.2f} kHz"
    label = "Peak-increase frequency" if d["direction"] == "Net enhancement" else "Peak-suppression frequency"
    ties = f" ({n} tied, lowest shown)" if n > 1 else ""
    return f"{d['direction']}  |  {label} {khz:.2f} kHz{ties}"


def summarize_unit(uid, freq, records, stimuli, blocks, ticks, limits, tick_rate):
    tone = np.array([float(r["tone_rate_hz"]) for r in records])
    pre = np.array([float(r["pre_rate_hz"]) for r in records])
    change = tone - pre
    delta_sem = np.array([float(r["paired_sem_hz"]) if r["paired_sem_hz"] else np.nan
                          for r in records])
    best, trough = extrema(change)
    reps = sorted({trial.repetition for sid in stimuli for trial in blocks[sid]})
    rep_index = {rep: i for i, rep in enumerate(reps)}
    paired_rates = np.full((len(reps), len(stimuli)), np.nan)
    sem = []
    for k, sid in enumerate(stimuli):
        rates, count = [], 0
        for trial in blocks[sid]:
            tid = trial.trial_id
            duration = limits[tid][1]
            ts = ticks[tid]
            in_tone = np.count_nonzero((ts >= 0) & (ts < duration))
            count += in_tone
            rate = in_tone*tick_rate/duration
            rates.append(rate)
            i = rep_index[trial.repetition]
            if np.isfinite(paired_rates[i, k]) or trial.start >= 0:
                raise ValueError(f"Repeated frequency in one sweep or invalid baseline on trial {tid}.")
            baseline = np.count_nonzero(ts < 0) * 1000 / (-trial.start)
            paired_rates[i, k] = rate-baseline
        n = len(rates)
        if (count != int(records[k]["tone_spikes"]) or n != int(records[k]["n_trials"])
                or not np.isclose(np.mean(rates), tone[k])
                or not np.isclose(np.nanmean(paired_rates[:, k]), change[k])):
            raise ValueError(f"Trial counts or paired rates disagree for {uid} at {freq[k]:g} Hz.")
        sem.append(np.std(rates, ddof=1)/np.sqrt(n) if n > 1 else np.nan)

    sweeps = paired_rates[np.isfinite(paired_rates).all(axis=1)]
    direction, preferred, focus, interval = response_direction(change, sweeps, best, trough)
    stability = tone_stability(sweeps, focus, direction, preferred.size > 0)
    trial_cycles = []
    for trial in blocks[stimuli[focus]]:
        ts = ticks[trial.trial_id]
        in_tone = ts[(ts >= 0) & (ts < limits[trial.trial_id][1])]
        trial_cycles.append(freq[focus]*in_tone/tick_rate)

    trial_phases = [cycles % 1.0 for cycles in trial_cycles]
    phase = np.concatenate(trial_phases)
    strength = abs(np.exp(2j*np.pi*phase).mean()) if phase.size else np.nan
    saved_r = records[focus]["nominal_carrier_vector_strength"]
    if not np.isclose(strength, float(saved_r) if saved_r else np.nan, equal_nan=True):
        raise ValueError(f"Phase histogram and Stage 7 vector strength disagree for {uid}.")
    examples = psth_examples(freq, best, trough, focus)
    return dict(uid=uid, freq=freq, tone=tone, pre=pre, sem=np.array(sem), change=change,
                delta_sem=delta_sem, best=best, trough=trough, focus=focus,
                stimuli=stimuli, blocks=blocks, ticks=ticks, tick_rate=tick_rate,
                direction=direction, preferred=preferred, direction_ci=interval, stability=stability,
                trial_cycles=trial_cycles, trial_phases=trial_phases, strength=strength, examples=examples)


def load_example(run7, uid):
    """Load one unit using the same path as a full-cohort plot."""
    return load_examples(run7, uid)[uid]


def mark_tone(ax, block):
    offset = np.median([t.measured_ms for t in block])
    ax.axvline(0, color=BLUE, lw=1, ls="--", alpha=.85, zorder=1)
    ax.axvline(offset, color=ORANGE, lw=1, ls="--", alpha=.85, zorder=1)


def trial_raster(ax, positions, block):
    """Keep a row for every repetition, including silent trials."""
    for j, x in enumerate(positions, 1):
        ax.vlines(x, j-.30, j+.30, color=BLUE, lw=1.25)
    count = len(block)
    marks = sorted({0, (count-1)//2, count-1})
    ax.set_yticks([i+1 for i in marks], [str(block[i].repetition) for i in marks])
    ax.set_ylim(.5, count+.5)
    style_axes(ax)


def frequency_raster(ax, d):
    freq, blocks = d["freq"], d["blocks"]
    mark_tone(ax, [trial for block in blocks.values() for trial in block])
    start, centers = 0, []
    for sid in d["stimuli"]:
        block = blocks[sid]
        centers.append(start+(len(block)-1)/2)
        ticks = [d["ticks"][t.trial_id] for t in block]
        x = np.concatenate(ticks) * 1000 / d["tick_rate"]
        y = np.repeat(start+np.arange(len(block)), [len(ts) for ts in ticks])
        ax.scatter(x, y, s=3.4, color=INK, linewidths=0)
        start += len(block)
    marks = np.unique(np.linspace(0, len(freq)-1, min(9, len(freq))).round().astype(int))
    ax.set_yticks([centers[k] for k in marks], [f"{freq[k]/1000:.2f}" for k in marks])
    ax.set(xlim=(d["edges"][0], d["edges"][-1]), ylim=(-.5, start-.5),
           xlabel="Time from TTL onset (ms)", ylabel="Tone frequency (kHz)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.set_title(f"B   Frequency-grouped raster · {start} trials", loc="left")
    style_axes(ax)


def psth_grid(fig, slot, d):
    examples, edges = d["examples"], d["edges"]
    frame = fig.add_subplot(slot)
    frame.set_axis_off()
    frame.set_title(f"D   PSTHs at selected frequencies · {d['bin_ms']:g} ms bins", loc="left")
    frame.text(.5, -.15, "Time from TTL onset (ms)", ha="center", va="top",
               transform=frame.transAxes, fontsize=plt.rcParams["axes.labelsize"])
    frame.text(-.088, .47, "Firing rate (spikes/s)", rotation=90, ha="center", va="center",
               transform=frame.transAxes, fontsize=plt.rcParams["axes.labelsize"])
    # Leave a separate line for the group title above the individual tone labels.
    body = slot.subgridspec(2, 1, height_ratios=(.15, 1), hspace=.04)
    ncols = min(3, len(examples))
    nrows = (len(examples)+ncols-1)//ncols
    grid = body[1, 0].subgridspec(nrows, ncols, wspace=.20, hspace=.60)
    curves = [d["psth"][d["uid"], d["stimuli"][k]] for k in examples]
    top = max(1, max(d["pre"][examples]),
              *(np.max(rate[np.isfinite(rate)], initial=0) for rate in curves))
    for i, (k, rate) in enumerate(zip(examples, curves)):
        row, col = divmod(i, ncols)
        ax = fig.add_subplot(grid[row, col])
        mark_tone(ax, d["blocks"][d["stimuli"][k]])
        ax.axhline(d["pre"][k], color="#59676f", ls=":", lw=1.2)
        ax.stairs(rate, edges, baseline=None, color=INK, lw=1.28)
        ax.set(xlim=(edges[0], edges[-1]), ylim=(0, top*1.1))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        title = f"{d['freq'][k]/1000:.2f} kHz"
        color = INK
        if k in d["best"]:
            title, color = ("▲ " if k in d["preferred"] else "△ ") + title, ORANGE
        elif k in d["trough"]:
            title, color = ("▼ " if k in d["preferred"] else "▽ ") + title, BLUE
        ax.set_title(title, fontsize=11, color=color, pad=4)
        style_axes(ax)
        ax.tick_params(axis="x", labelbottom=i+ncols >= len(examples), labelsize=9)
        ax.tick_params(axis="y", labelleft=col == 0, labelsize=9)


def tuning_figure(d):
    freq, change = d["freq"], d["change"]
    fig = plt.figure(figsize=(14, 8.8))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .96), width_ratios=(1, 1.27),
                            left=.073, right=.977, bottom=.15, top=.855, hspace=.46, wspace=.27)

    ax = fig.add_subplot(grid[0, 0])
    frequency_axis(ax, freq)
    ax.axhline(0, color="#59676f", ls=":", lw=1.1)
    ax.errorbar(freq/1000, change, yerr=d["delta_sem"], fmt="o-", ms=3.7, lw=1.25,
                capsize=2, color=INK, ecolor=GRAY, elinewidth=.85)
    keys = []
    for indices, color, marker, label in [(d["best"], ORANGE, "^", "Peak increase"),
                                           (d["trough"], BLUE, "v", "Peak suppression")]:
        if indices.size:
            primary = int(indices[0]) in d["preferred"]
            face = color if primary else "white"
            ax.scatter(freq[indices]/1000, change[indices], marker=marker, facecolor=face,
                       edgecolor=color, linewidths=1.15, s=58, zorder=4)
            keys.append(Line2D([], [], marker=marker, ls="none", color=color, markerfacecolor=face,
                               markersize=7, label=label + (" (selected)" if primary else "")))
    half_width = np.nan_to_num(d["delta_sem"], nan=0)
    low = min(0, np.min(change-half_width))
    high = max(0, np.max(change+half_width))
    padding = .09*max(high-low, 1)
    ax.set_ylim(low-padding, high+padding)
    ax.set_ylabel("Tone − pre-tone rate (spikes/s)")
    ax.set_title("A   Frequency tuning · mean ± paired SEM", loc="left")
    style_axes(ax)

    frequency_raster(fig.add_subplot(grid[0, 1]), d)

    acg = fig.add_subplot(grid[1, 0])
    lag, counts = d["acg"]
    acg.stairs(counts, lag, baseline=0, fill=True, color=INK, lw=0)
    acg.set(xlim=(lag[0], lag[-1]), ylim=(0, max(1, counts.max()*1.10)),
            xticks=[-50, -25, 0, 25, 50], xlabel="Lag (ms)", ylabel="Spike pairs per 1 ms bin")
    acg.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    acg.set_title("C   Full-recording autocorrelogram", loc="left")
    style_axes(acg)

    psth_grid(fig, grid[1, 1], d)
    keys.extend([Line2D([], [], color=BLUE, ls="--", lw=1.2, label="Tone onset"),
                 Line2D([], [], color=ORANGE, ls="--", lw=1.2, label="Tone offset"),
                 Line2D([], [], color="#59676f", ls=":", lw=1.3, label="Pre-tone rate (PSTHs)")])
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, .012), ncol=len(keys),
               frameon=False, columnspacing=2)
    unit = d["uid"].removeprefix("Set7_")
    fig.suptitle(f"Set 7 | Auditory tuning of {unit} at {d['level']:g} dB attenuation", y=.974)
    fig.text(.5, .919, selection_label(d), ha="center", va="center", fontsize=12, color=INK)
    unique, tied, n_sweeps = d["stability"]
    if n_sweeps:
        khz = freq[d["focus"]]/1000
        stability = (f"With one sweep omitted and the selection rule fixed, {khz:.2f} kHz was selected"
                     f" in {unique+tied}/{n_sweeps} fits ({unique} unique, {tied} tied).")
    else:
        stability = "Frequency stability requires at least two complete sweeps."
    fig.text(.5, .068, stability, ha="center", va="center", fontsize=10)
    return fig


def phase_figure(d):
    k = d["focus"]
    block = d["blocks"][d["stimuli"][k]]
    # Keep each spike's observed cycle position modulo ten, rather than repeating
    # its single-cycle phase at ten positions. Empty trials keep their raster row.
    folded = [cycles % DISPLAY_CYCLES for cycles in d["trial_cycles"]]
    phases = np.concatenate(d["trial_phases"])
    bins = np.linspace(0, 1, 13)
    counts, _ = np.histogram(phases, bins=bins)

    fig = plt.figure(figsize=(13.6, 6.8))
    grid = fig.add_gridspec(2, 2, width_ratios=(2.35, 1), height_ratios=(.90, 1),
                            left=.072, right=.975, top=.774, bottom=.212, hspace=.44, wspace=.28)
    wave = fig.add_subplot(grid[0, 0])
    raster = fig.add_subplot(grid[1, 0], sharex=wave)
    hist = fig.add_subplot(grid[:, 1])

    x = np.linspace(0, DISPLAY_CYCLES, 120*DISPLAY_CYCLES+1)
    wave.plot(x, np.sin(2*np.pi*x), color=BLUE, lw=1.85)
    wave.vlines(np.concatenate(folded), 1.17, 1.47, color=BLUE, lw=1.15)
    wave.set(ylim=(-1.16, 1.58), yticks=[-1, 0, 1], ylabel="Amplitude (a.u.)")
    wave.set_title("A   Nominal tone and observed spike times", loc="left", pad=8)
    wave.tick_params(axis="x", labelbottom=False)
    style_axes(wave)

    trial_raster(raster, folded, block)
    raster.set(xlim=(0, DISPLAY_CYCLES), xticks=np.arange(0, DISPLAY_CYCLES+1, 2),
               xlabel=f"Time from tone onset (modulo {DISPLAY_CYCLES} cycles)", ylabel="Trial")
    raster.set_title("B   Spike timing by trial", loc="left", pad=8)

    hist.bar(bins[:-1], counts, width=np.diff(bins), align="edge", color=BLUE,
             edgecolor="white", linewidth=.95)
    keys = []
    if phases.size:
        uniform = phases.size / len(counts)
        keys.append(hist.axhline(uniform, color=GRAY, ls=":", lw=1.25,
                                 label=f"Uniform expectation ({uniform:.2f} spikes/bin)"))
    low_count = phases.size < d["min_phase_spikes"]
    if not low_count and phases.size >= 2 and d["strength"] > 1e-12:
        mean_phase = (np.angle(np.exp(2j*np.pi*phases).mean())/(2*np.pi)) % 1
        keys.append(hist.axvline(mean_phase, color=ORANGE, ls="--", lw=1.3,
                                 label="Circular mean phase"))
    hist.set(xlim=(0, 1), ylim=(0, max(1, counts.max())*1.10),
             xlabel="Phase within one cycle", ylabel="Spike count")
    hist.set_xticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"])
    hist.set_title("C   Period histogram", loc="left", pad=8)
    hist.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    style_axes(hist)

    unit = d["uid"].removeprefix("Set7_")
    r_text = f"{d['strength']:.3f}" if phases.size else "undefined"
    fig.suptitle(f"Set 7 | Spike timing across tone cycles in {unit}", y=.972)
    fig.text(.5, .900, selection_label(d), ha="center", va="center", fontsize=12, color=INK)
    phase_stats = f"Vector strength R = {r_text}     ·     {phases.size} in-tone spikes     ·     {len(block)} trials"
    if low_count:
        phase_stats += "     ·     Descriptive only (low spike count)"
    fig.text(.5, .854, phase_stats, ha="center", va="center", fontsize=11)
    # Reserve the footer for the legend and caption, clear of all three data axes.
    if keys:
        fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(.5, .057), ncol=len(keys),
                   frameon=False, borderaxespad=0, columnspacing=2.2)
    fig.text(.5, .024, "A and B fold the full tone into ten cycles. C folds the same spikes into one."
             " Phase zero is electrical TTL onset.", ha="center", fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", help="Plot just this unit, e.g. U0014 or Set7_U0014 (default: all QC units).")
    parser.add_argument("--stage7-run", type=Path, help="Stage 7 result directory (default: latest complete)")
    args = parser.parse_args()
    run7 = args.stage7_run
    if run7 is None:
        candidates = sorted((PROJECT / "Set7_Stage7" / "Result").glob("*_Set7_frequency"), reverse=True)
        run7 = next((p for p in candidates if all((p / name).is_file() for name in
                     ("run_summary.json", "frequency_responses.csv", "unit_properties.csv"))), None)
        if run7 is None:
            parser.error("No completed Set 7 Stage 7 export found.")
    unit = "Set7_" + args.unit.removeprefix("Set7_") if args.unit is not None else None
    summaries = load_examples(run7, unit)
    root = SUMMARY / "Result"
    root.mkdir(parents=True, exist_ok=True)
    label = unit if unit is not None else f"Set7_all_{len(summaries)}_units"
    destination = root / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_") + label)
    with TemporaryDirectory(dir=root) as tmp:
        draft = Path(tmp) / "figures"
        draft.mkdir()
        for index, (uid, data) in enumerate(summaries.items(), 1):
            out = draft if unit is not None else draft / uid
            out.mkdir(exist_ok=True)
            for name, draw in [("Fig1_auditory_tuning", tuning_figure), ("Fig2_spike_phase", phase_figure)]:
                png = out / f"{name}_{uid}.png"
                fig = draw(data)
                try:
                    fig.savefig(png, dpi=220, facecolor="white")
                finally:
                    plt.close(fig)
                if png.name in REPORT_PANELS:
                    report = draft / "Report_Figures" / REPORT_PANELS[png.name]
                    report.mkdir(parents=True, exist_ok=True)
                    copy2(png, report / png.name)
            lo, hi = data["direction_ci"]
            print(f"[{index}/{len(summaries)}] {uid} | {selection_label(data)}"
                  f" | Net rate change 95% CI [{lo:.2f}, {hi:.2f}] spikes/s", flush=True)
        draft.rename(destination)
    first = next(iter(summaries.values()))
    print(f"Stage 7: {run7}\nStage 6: {first['run6']}\nStage 4: {first['run4']}")
    print(f"Figures: {destination}")
    if (destination / "Report_Figures").is_dir():
        print(f"Report figures: {destination / 'Report_Figures'}")


if __name__ == "__main__":
    main()
