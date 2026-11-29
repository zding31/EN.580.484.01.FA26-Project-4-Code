"""Plot the full cohort of Stage 4 pairwise-distinct candidates for a completed Stage 6 run."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from plot_stage6 import (BLUE, ORANGE, STAGE, TIME_LABEL, bin_label, display_bins,
                         find_run, panel_title, plt, rows, save, style_axes)
import numpy as np
from matplotlib.colors import AsinhNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

from stage6 import TICKS_PER_SAMPLE, analysis_windows, load_unit, unit_histogram
from stimulus_trials import Tone, Trial


PASSED = "putative_single_unit"
UNCERTAIN = "uncertain"


def cohort(meta):
    source = Path(meta["stage4_run"])
    if not source.is_dir():
        source = STAGE.parent / "Set7_Stage4" / "Result" / PureWindowsPath(meta["stage4_run"]).name
    scope = json.loads((source / "run_summary.json").read_text(encoding="utf-8"))["scope"]
    if (scope["stage1_run_id"] != meta["stage1_run_id"] or scope["dataset"] != meta["dataset"]
            or scope["sampling_rate_Hz"] != meta["sample_rate_hz"]
            or scope["recording_samples"] != meta["recording_samples"]
            or meta["ticks_per_sample"] != TICKS_PER_SAMPLE):
        raise ValueError("The Stage 4 spike trains and Stage 6 recording clock disagree.")
    curated = {r["unit_id"]: r for r in rows(source / "curation.csv")}
    quality = {r["unit_id"]: r for r in rows(source / "unit_quality.csv")}
    if curated.keys() != quality.keys():
        raise ValueError("Stage 4 curation and quality tables contain different units.")
    selected = []
    for uid, q in sorted(quality.items()):
        if int(q["unresolved_pairs"]) == 0:
            row = curated[uid]
            expected = UNCERTAIN if q["unit_review_reasons"].strip() else PASSED
            if row["status"] != expected:
                raise ValueError(f"{uid}: pair and unit QC disagree with curation.csv")
            selected.append(row)
    accepted = {r["unit_id"] for r in selected if r["status"] == PASSED}
    if accepted != set(meta["raster_spike_counts_by_unit"]):
        raise ValueError("Accepted units in the selected Stage 4 and Stage 6 runs disagree.")
    return source, selected


def trial_windows(run, meta):
    log = list(rows(run / "trials.csv"))
    reps = Counter(int(r["stimulus_id"]) for r in log)
    fs, first = meta["sample_rate_hz"], meta["first_acquisition_sample"]
    tones, trials = {}, []
    for row in log:
        sid = int(row["stimulus_id"])
        tone = Tone(sid, float(row["frequency_hz"]), float(row["attenuation_db"]),
                    float(row["nominal_duration_ms"]), reps[sid])
        if tones.setdefault(sid, tone) != tone:
            raise ValueError(f"Inconsistent metadata for stimulus {sid}.")
        trials.append(Trial(int(row["trial_id"]), tone, int(row["repetition"]),
                            int(row["ttl_onset_acq_sample"])-first, int(row["ttl_offset_acq_sample"])-first))
    edges, ends, reasons = analysis_windows(trials, meta["pre_onset_ms"], meta["post_tone_ms"],
                                           meta["bin_ms"], fs, meta["recording_samples"])
    included = [t for t, reason in zip(trials, reasons) if not reason]
    ms_per_tick = 1000 / (fs * TICKS_PER_SAMPLE)
    if (len(log) != meta["n_trials"] or not included or len(included) != meta["n_included_trials"]
            or any(int(r["included"]) != int(not reason) or r["exclusion_reason"] != reason
                   for r, reason in zip(log, reasons))
            or not np.allclose([float(r["window_start_ms"]) for r in log], edges[0]*ms_per_tick)
            or not np.allclose([float(r["window_stop_ms"]) for r in log], ends*ms_per_tick)):
        raise ValueError("Trial inclusion or timing differs from the saved Stage 6 windows.")
    return trials, included, edges, ends, reasons


@dataclass
class Response:
    uid: str
    status: str
    psth: np.ndarray
    by_tone: np.ndarray
    baseline: float
    during: float

    @property
    def label(self):
        return self.uid.removeprefix("Set7_") + ("*" if self.status == UNCERTAIN else "")


def rates(counts, seconds):
    return np.divide(counts, seconds, out=np.full(counts.shape, np.nan), where=seconds > 0)


def responses(run, meta):
    source, selected = cohort(meta)
    trials, included, edges, ends, reasons = trial_windows(run, meta)
    fs = meta["sample_rate_hz"]
    tick_seconds = 1 / (fs * TICKS_PER_SAMPLE)
    ms = edges * (tick_seconds * 1000)
    boundaries = sorted({t.tone.duration_ms for t in included} | set(ends * (tick_seconds * 1000)))
    keep, width = display_bins(ms, meta["bin_ms"], boundaries)
    tones = {t.tone.stimulus_id: t.tone for t in included}
    ordered = sorted(tones, key=lambda sid: (tones[sid].frequency_hz, tones[sid].attenuation_db, sid))
    pre_seconds = -edges[0] * tick_seconds * len(included)
    tone_seconds = sum(t.offset-t.onset for t in included) / fs
    if min(pre_seconds, tone_seconds) <= 0:
        raise ValueError("Baseline and tone epochs must both have positive exposure.")
    epoch_totals = Counter()
    for row in rows(run / "unit_trials.csv"):
        for epoch in ("pre_spikes", "tone_spikes"):
            epoch_totals[row["unit_id"], epoch] += int(row[epoch])
    units = []
    for row in selected:
        uid = row["unit_id"]
        ticks, ids = load_unit(source, row, fs, meta["recording_samples"])
        data = unit_histogram(uid, ticks, ids, trials, ends, reasons, edges, fs)
        if row["status"] == PASSED:
            if (data.counts.sum() != meta["raster_spike_counts_by_unit"][uid]
                    or data.pre_spikes != epoch_totals[uid, "pre_spikes"]
                    or data.tone_spikes != epoch_totals[uid, "tone_spikes"]):
                raise ValueError(f"{uid}: spike counts differ from the primary Stage 6 export.")
        order = [data.stimulus_ids.index(sid) for sid in ordered]
        counts = np.add.reduceat(data.counts[order], keep[:-1], axis=1)
        exposure = data.trials_per_bin[order] * (np.diff(edges) * tick_seconds)
        seconds = np.add.reduceat(exposure, keep[:-1], axis=1)
        units.append(Response(uid, row["status"], rates(counts.sum(axis=0), seconds.sum(axis=0)),
                              rates(counts, seconds), data.pre_spikes/pre_seconds, data.tone_spikes/tone_seconds))
    units.sort(key=lambda u: (u.status != PASSED, -(u.during-u.baseline), u.uid))
    return units, ms[keep], width, [tones[sid] for sid in ordered], len(included)


def tone_markers(ax, tones):
    ax.axvline(0, color=".35", ls="--", lw=.7)
    offsets = {t.duration_ms for t in tones}
    if len(offsets) == 1:
        ax.axvline(offsets.pop(), color=".4", ls=":", lw=.7)


def scale_ticks(upper, signed=False):
    positive = [k*10.**p for p in range(int(np.floor(np.log10(upper)))+1)
                for k in (1, 3) if k*10.**p <= upper]
    return ([-n for n in reversed(positive)] if signed else []) + [0] + positive


def cohort_slide(out, units, edges, width, tones, n_trials):
    groups = [(label, [u for u in units if u.status == status])
              for status, label in ((PASSED, "Passed all QC"), (UNCERTAIN, "Unit QC uncertain"))]
    groups = [(label, group) for label, group in groups if group]
    limit = max(1., max(np.nanmax(abs(u.psth-u.baseline)) for u in units))
    fig = plt.figure(figsize=(12.8, 7.2))
    grid = fig.add_gridspec(1, len(groups), left=.085, right=.97, bottom=.25, top=.84, wspace=.22)
    for i, (label, group) in enumerate(groups):
        ax = fig.add_subplot(grid[i])
        mat = np.array([u.psth-u.baseline for u in group])
        mesh = ax.pcolormesh(edges, np.arange(len(group)+1)-.5, mat,
                             norm=AsinhNorm(linear_width=1, vmin=-limit, vmax=limit),
                             cmap=plt.get_cmap("RdBu_r").with_extremes(bad=".8"))
        ax.set_yticks(np.arange(len(group)), [u.uid.removeprefix("Set7_") for u in group])
        ax.set(xlim=(edges[0], edges[-1]), ylim=(len(group)-.5, -.5), xlabel=TIME_LABEL)
        panel_title(ax, chr(65+i), f"{label} (n = {len(group)})")
        tone_markers(ax, tones)
        style_axes(ax)
    bar = fig.colorbar(mesh, cax=fig.add_axes([.31, .10, .42, .018]), orientation="horizontal",
                       ticks=scale_ticks(limit, signed=True), format=FuncFormatter(lambda v, _: f"{v:g}"))
    bar.set_label(f"Change from baseline (spikes/s, asinh scale) | {n_trials} trials, {bin_label(edges, width)}")
    bar.ax.minorticks_off()
    save(fig, out, "Slide_all_candidates.png", f"Tone responses in {len(units)} pairwise-distinct candidates")


def candidate_grid(out, units, edges, width, tones, n_trials, *, by_tone):
    cols = min(5, len(units))
    nrows = (len(units)+cols-1)//cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.05*cols+1.0, 1.9*nrows+1.7),
                             squeeze=False, sharex=True)
    fig.subplots_adjust(left=.080, right=.905 if by_tone else .975, bottom=.085, top=.925,
                        hspace=.70, wspace=.32)
    if by_tone:
        limit = max(1., max(np.nanmax(u.by_tone) for u in units))
        norm = AsinhNorm(linear_width=5, vmin=0, vmax=limit)
        cmap = plt.get_cmap("Blues").with_extremes(bad=".8")
        freq_ticks = np.unique(np.linspace(0, len(tones)-1, min(3, len(tones))).round().astype(int))
        freq_labels = [f"{tones[i].frequency_hz/1000:.2f}".rstrip("0").rstrip(".") for i in freq_ticks]
        duplicate_freq = len({t.frequency_hz for t in tones}) != len(tones)
        if duplicate_freq:
            freq_labels = [str(tones[i].stimulus_id) for i in freq_ticks]
    for i, ax in enumerate(axes.flat):
        if i >= len(units):
            ax.set_visible(False)
            continue
        u = units[i]
        ax.set_title(u.label, loc="left")
        if by_tone:
            mesh = ax.pcolormesh(edges, np.arange(len(tones)+1)-.5, u.by_tone, cmap=cmap, norm=norm)
            ax.set_yticks(freq_ticks, freq_labels)
        else:
            ax.stairs(u.psth, edges, baseline=None, color=ORANGE if u.status == UNCERTAIN else BLUE, lw=1.5)
            ax.set_ylim(0, max(1., float(np.nanmax(u.psth))*1.12))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.set_xlim(edges[0], edges[-1])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="x", labelbottom=(i+cols >= len(units)))
        tone_markers(ax, tones)
        style_axes(ax)
    if by_tone:
        bar = fig.colorbar(mesh, cax=fig.add_axes([.927, .38, .013, .27]),
                           ticks=scale_ticks(limit), format=FuncFormatter(lambda v, _: f"{v:g}"))
        bar.set_label("Firing rate (spikes/s, asinh scale)")
        bar.ax.minorticks_off()
        ylabel = "Stimulus ID" if duplicate_freq else "Tone frequency (kHz)"
        name, title = "Fig2_all_frequency_PSTHs.png", "Tone-specific PSTHs"
    else:
        ylabel = "Firing rate (spikes/s, individual panel scales)"
        name, title = "Fig1_all_pooled_PSTHs.png", "Trial-averaged PSTHs"
    fig.supylabel(ylabel, x=.012)
    fig.supxlabel(TIME_LABEL, y=.04)
    passed = sum(u.status == PASSED for u in units)
    fig.text(.5, .016, f"{passed} passed all QC.  * Unit QC uncertain (n = {len(units)-passed}).  "
             f"{n_trials} trials, {bin_label(edges, width)}.", ha="center", fontsize=plt.rcParams["legend.fontsize"])
    save(fig, out, name, f"{title} for {len(units)} pairwise-distinct candidates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Completed primary Stage 6 run (default: latest)")
    args = parser.parse_args()
    run = find_run(args.run)
    meta = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    units, edges, width, tones, n_trials = responses(run, meta)
    if not units:
        raise ValueError("Stage 4 contains no pairwise-distinct candidates.")
    out = run / "Report_Figures" / "Pairwise_Distinct"
    out.mkdir(parents=True, exist_ok=True)
    for by_tone in (False, True):
        candidate_grid(out, units, edges, width, tones, n_trials, by_tone=by_tone)
    cohort_slide(out, units, edges, width, tones, n_trials)


if __name__ == "__main__":
    main()
