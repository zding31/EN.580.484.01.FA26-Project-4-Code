"""Set 7 Step 6: export trial-aligned spikes and unsmoothed PSTHs for accepted units."""

import argparse
import csv
import json
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from stimulus_trials import read_trials


STAGE = Path(__file__).resolve().parents[1]
PROJECT = STAGE.parent
RAW = PROJECT / "raw_data" / "Set 7"
STEP1 = PROJECT / "Set7_Stage1" / "Result" / "Step2_Input" / "set7_stage1.npz"
STEP4 = PROJECT / "Set7_Stage4" / "Result"
TICKS_PER_SAMPLE = 10  # Final Stage 4 alignment grid.


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def latest_qc_run():
    runs = sorted(p for p in STEP4.glob("*_Set7_QC")
                  if (p / "run_summary.json").is_file() and (p / "accepted_units.csv").is_file())
    if not runs:
        raise FileNotFoundError(f"No completed Step 4 QC run found in {STEP4}")
    return runs[-1]


def read_inputs(run):
    summary = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    scope = summary["scope"]
    with np.load(STEP1, allow_pickle=False) as src:
        fs = float(src["fs"].item())
        first = int(src["first_acquisition_sample"].item())
        n_samples = int(src["n_samples"].item())
        run_id = str(src["run_id"].item())
    if (scope["dataset"] != "Set7" or fs != scope["sampling_rate_Hz"] or fs <= 0
            or n_samples != scope["recording_samples"] or run_id != scope["stage1_run_id"]):
        raise ValueError("Step 4 units and the Step 1 recording clock do not match")
    accepted = read_table(run / "accepted_units.csv")
    expected = {r["unit_id"] for r in read_table(run / "curation.csv") if r["status"] == "putative_single_unit"}
    if (len(accepted) != len(expected) or {r["unit_id"] for r in accepted} != expected
            or any(r["status"] != "putative_single_unit" for r in accepted)):
        raise ValueError("accepted_units.csv disagrees with final Step 4 curation")
    trials, pre_ms, post_ms = read_trials(RAW, fs, first, n_samples)
    return accepted, trials, pre_ms, post_ms, fs, first, n_samples, run_id


def ms_to_ticks(ms, fs):
    ticks = ms * fs * TICKS_PER_SAMPLE / 1000
    if not np.isfinite(ticks) or ticks < 0 or not np.isclose(ticks, round(ticks), atol=1e-6, rtol=0):
        raise ValueError(f"{ms} ms cannot be represented on the Step 4 timing grid")
    return int(round(ticks))


def analysis_windows(trials, pre_ms, post_ms, bin_ms, fs, n_samples):
    pre = ms_to_ticks(pre_ms, fs)
    bin_width = ms_to_ticks(bin_ms, fs)
    if bin_width < 1:
        raise ValueError("PSTH bin width must be positive")
    ends = np.array([ms_to_ticks(t.tone.duration_ms + post_ms, fs) for t in trials], dtype=np.int64)
    # Anchor bins at zero. Keep exact protocol boundaries, including any short outer bins.
    interior = np.arange(-(pre // bin_width) * bin_width, ends.max(), bin_width, dtype=np.int64)
    edges = np.unique(np.r_[-pre, interior, ends])
    onsets = np.array([t.onset for t in trials], dtype=np.int64) * TICKS_PER_SAMPLE
    offsets = np.array([t.offset for t in trials], dtype=np.int64) * TICKS_PER_SAMPLE
    reasons = []
    for i, onset in enumerate(onsets):
        left, right = onset - pre, onset + ends[i]
        if left < 0 or right > n_samples * TICKS_PER_SAMPLE:
            reasons.append("recording_boundary")
        elif (i > 0 and left < offsets[i-1]) or (i+1 < len(trials) and right > onsets[i+1]):
            reasons.append("adjacent_tone_in_window")
        else:
            reasons.append("")
    return edges, ends, reasons


def csv_output(stack, path, header):
    writer = csv.writer(stack.enter_context(path.open("w", encoding="utf-8", newline="")))
    writer.writerow(header.split())
    return writer


def export_trial_log(output, trials, ends, reasons, first, pre_ms, fs):
    with ExitStack() as stack:
        writer = csv_output(stack, output / "trials.csv",
                            "trial_id stimulus_id repetition frequency_hz attenuation_db nominal_duration_ms "
                            "ttl_onset_acq_sample ttl_offset_acq_sample onset_s offset_s ttl_width_ms "
                            "window_start_ms window_stop_ms included exclusion_reason")
        for t, end, reason in zip(trials, ends, reasons):
            tone = t.tone
            writer.writerow((t.trial_id, tone.stimulus_id, t.repetition, tone.frequency_hz, tone.attenuation_db,
                             tone.duration_ms, first+t.onset, first+t.offset, t.onset/fs, t.offset/fs,
                             (t.offset-t.onset)*1000/fs, -pre_ms, end*1000/(fs*TICKS_PER_SAMPLE),
                             int(not reason), reason))


def load_unit(run, unit, fs, n_samples):
    path = run / unit["spike_train"]
    with np.load(path, allow_pickle=False) as data:
        ticks = data["aligned_ticks"]
        event_ids = data["representative_event_id"]
        seconds = data["time_s"]
    if (ticks.ndim != 1 or ticks.dtype.kind != "i" or event_ids.shape != ticks.shape or seconds.shape != ticks.shape
            or np.unique(event_ids).size != len(ticks) or np.any(np.diff(ticks) < 0)
            or np.any(ticks < 0) or np.any(ticks >= n_samples*TICKS_PER_SAMPLE)
            or not np.allclose(seconds, ticks/(fs*TICKS_PER_SAMPLE), atol=1e-9, rtol=0)):
        raise ValueError(f"Invalid spike times or event IDs in {path}")
    return ticks, event_ids


@dataclass
class UnitHistogram:
    stimulus_ids: list
    counts: np.ndarray
    trials_per_bin: np.ndarray
    pre_spikes: int
    tone_spikes: int


def unit_histogram(unit_id, spikes, event_ids, trials, ends, reasons, edges, fs, raster=None, counts=None):
    tick_rate = fs * TICKS_PER_SAMPLE
    nbins = len(edges) - 1
    stimulus_ids = sorted({t.tone.stimulus_id for t in trials})
    row_for = {stim: row for row, stim in enumerate(stimulus_ids)}
    hist = np.zeros((len(stimulus_ids), nbins), dtype=np.int64)
    exposures = np.zeros_like(hist)
    n_aligned = pre_total = tone_total = 0
    for t, stop, reason in zip(trials, ends, reasons):
        if reason:
            continue
        start = t.onset*TICKS_PER_SAMPLE
        lo, hi = spikes.searchsorted([start+edges[0], start+stop], side="left")
        rel = spikes[lo:hi] - start
        if raster is not None:
            for event_id, absolute, lag in zip(event_ids[lo:hi], spikes[lo:hi], rel):
                raster.writerow((unit_id, t.trial_id, t.tone.stimulus_id, t.repetition, event_id,
                                 int(absolute), int(lag), lag*1000/tick_rate))
        # A spike at onset belongs to the tone. The measured falling edge starts the post-tone epoch.
        at_onset, at_offset = rel.searchsorted([0, (t.offset-t.onset)*TICKS_PER_SAMPLE])
        pre_total += int(at_onset)
        tone_total += int(at_offset-at_onset)
        if counts is not None:
            counts.writerow((unit_id, t.trial_id, t.tone.stimulus_id, t.repetition, len(rel),
                             at_onset, at_offset-at_onset, len(rel)-at_offset))
        bins = np.searchsorted(edges, rel, side="right") - 1
        row = row_for[t.tone.stimulus_id]
        hist[row] += np.bincount(bins, minlength=nbins)
        exposures[row] += edges[1:] <= stop
        n_aligned += len(rel)

    if hist.sum() != n_aligned:
        raise ValueError(f"Raster and PSTH counts disagree for {unit_id}")
    return UnitHistogram(stimulus_ids, hist, exposures, pre_total, tone_total)


def export_unit(unit_id, spikes, event_ids, trials, ends, reasons, edges, fs, raster, counts, psth):
    data = unit_histogram(unit_id, spikes, event_ids, trials, ends, reasons, edges, fs, raster, counts)
    tick_rate = fs * TICKS_PER_SAMPLE
    hist, exposures = data.counts, data.trials_per_bin
    tones = {t.tone.stimulus_id: t.tone for t in trials}
    groups = [("all_trials", "", "", "", hist.sum(axis=0), exposures.sum(axis=0))]
    for row, stim in enumerate(data.stimulus_ids):
        tone = tones[stim]
        groups.append(("stimulus", stim, tone.frequency_hz, tone.attenuation_db, hist[row], exposures[row]))
    for group, stim, freq, attn, total, n_trials in groups:
        for lo, hi, number, n in zip(edges[:-1], edges[1:], total, n_trials):
            exposure_s = n * (hi-lo) / tick_rate
            rate = number / exposure_s if n else ""
            psth.writerow((unit_id, group, stim, freq, attn, lo*1000/tick_rate, hi*1000/tick_rate,
                           int(number), int(n), exposure_s, rate))
    return int(hist.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage4-run", type=Path, help="Completed Stage 4 QC run (default: latest)")
    parser.add_argument("--bin-ms", type=float, default=5.0, help="PSTH bin width in ms (default: 5)")
    args = parser.parse_args()
    run = (args.stage4_run or latest_qc_run()).resolve()
    units, trials, pre_ms, post_ms, fs, first, n_samples, run_id = read_inputs(run)
    edges, ends, reasons = analysis_windows(trials, pre_ms, post_ms, args.bin_ms, fs, n_samples)
    result = STAGE / "Result"
    result.mkdir(exist_ok=True)
    dest = result / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_Set7_stimulus")
    with TemporaryDirectory(dir=result) as temp:
        out = Path(temp) / "completed"
        out.mkdir()
        export_trial_log(out, trials, ends, reasons, first, pre_ms, fs)
        totals = {}
        with ExitStack() as stack:
            raster = csv_output(stack, out / "raster_spikes.csv",
                                "unit_id trial_id stimulus_id repetition event_id recording_tick relative_tick relative_ms")
            counts = csv_output(stack, out / "unit_trials.csv",
                                "unit_id trial_id stimulus_id repetition spikes_in_window pre_spikes tone_spikes post_spikes")
            psth = csv_output(stack, out / "psth.csv",
                              "unit_id group stimulus_id frequency_hz attenuation_db bin_start_ms bin_end_ms "
                              "spike_count n_trials exposure_s rate_hz")
            for unit in units:
                uid = unit["unit_id"]
                spikes, event_ids = load_unit(run, unit, fs, n_samples)
                totals[uid] = export_unit(uid, spikes, event_ids, trials, ends, reasons, edges,
                                          fs, raster, counts, psth)
        metadata = dict(dataset="Set7", stage4_run=str(run), stage1_file=str(STEP1), stage1_run_id=run_id,
                        stimulus_file=str(RAW/"stimuli.m"), ttl_file=str(RAW/"Spike Data"/"all_channels.events"),
                        first_acquisition_sample=first, recording_samples=n_samples, sample_rate_hz=fs,
                        ticks_per_sample=TICKS_PER_SAMPLE, timing_reference="Electrical TTL rising edge",
                        ttl_processor=100, ttl_channel=0, acoustic_delay_calibrated=False,
                        condition_assignment="Random presentation order from stimuli.m paired with TTLs by ordinal",
                        pre_onset_ms=pre_ms, post_tone_ms=post_ms, bin_ms=args.bin_ms,
                        window_convention="Left inclusive, right exclusive; post window ends at nominal offset + post_tone_ms",
                        unit_selection="Step 4 putative_single_unit", n_units=len(units), n_trials=len(trials),
                        n_conditions=len({t.tone.stimulus_id for t in trials}), n_included_trials=reasons.count(""),
                        raster_spike_counts_by_unit=totals,
                        reference="Luczak, Bartho and Harris (2009), doi:10.1016/j.neuron.2009.03.014")
        (out / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        out.rename(dest)
    print(f"Saved {len(units)} units and {reasons.count('')}/{len(trials)} complete trials to {dest}")


if __name__ == "__main__":
    main()
