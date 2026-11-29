"""Set 7, stage 1. Run with Python, NumPy, SciPy and Matplotlib."""
from datetime import datetime
from pathlib import Path
import csv
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, find_peaks, welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import FontProperties

STAGE_DIR = Path(__file__).resolve().parents[1]
RESULT_ROOT = STAGE_DIR / "Result"
DATA = STAGE_DIR.parent / "raw_data" / "Set 7"
EXAMPLE = 44
NEO_K = 25
ALIGNMENT_PLOT_FRACTION = 0.10
NEO_ALL_CONNECTED = False  # True applies NEO to every connected contact.
BLOCK = np.dtype([("timestamp", "<i8"), ("n", "<u2"), ("recording", "<u2"),
                  ("samples", ">i2", 1024), ("marker", "u1", 10)])
BLUE = "#216da1"


def load_channel(ch, fs):
    path = DATA / "Spike Data" / f"100_CH{ch}.continuous"
    with path.open("rb") as stream:
        header = stream.read(1024).decode("ascii")
    fields = dict(part.strip().split(" = ", 1) for part in header.split(";") if " = " in part)
    assert float(fields["header.sampleRate"]) == fs
    assert fields["header.channel"].strip("' ") == f"CH{ch}"
    records = np.memmap(path, dtype=BLOCK, offset=1024, mode="r")
    assert np.all(records["n"] == 1024) and np.all(np.diff(records["timestamp"]) == 1024)
    assert np.all(records["recording"] == records["recording"][0])
    assert np.all(records["marker"] == [0,1,2,3,4,5,6,7,8,255])
    adc = records["samples"].reshape(-1)
    rails = np.count_nonzero((adc == -32768) | (adc == 32767))
    return adc.astype(float) * float(fields["header.bitVolts"]), int(records["timestamp"][0]), rails


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_waveforms(raw, filtered, peaks, fs, output_dir):
    # Display an interior second with a typical candidate count.
    boundaries = np.arange(1, len(raw) // fs) * fs
    counts = np.diff(np.searchsorted(peaks, boundaries))
    start = boundaries[np.argmin(np.abs(counts - np.median(counts)))]
    window = slice(start, start + fs)
    time = np.arange(fs) / fs
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.8), constrained_layout=True)
    fig.suptitle(f"Set 7  |  CH{EXAMPLE}  |  {start / fs:g}-{start / fs + 1:g} s",
                 fontsize=19, fontweight="bold", color="black")
    for ax, trace, title in zip(axes, (raw, filtered), ("Raw data", "Filtered data")):
        voltage = trace[window]
        # Center the voltage axis on zero and leave headroom for the largest peak.
        limit = max(1.03 * np.max(np.abs(voltage)), 0.1)
        ax.plot(time, voltage, color="#2674b6", linewidth=0.55)
        ax.set(xlim=(0, 1), ylim=(-limit, limit),
               xlabel="Time (s)", ylabel="Voltage (µV)")
        ax.set_title(title, fontsize=14, pad=6)
        ax.set_xticks(np.linspace(0, 1, 11))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.tick_params(direction="in", top=True, right=True, labelsize=10)
        ax.locator_params(axis="y", nbins=5)
    save(fig, output_dir / f"02_CH{EXAMPLE}_raw_filtered.png")
    return start


def compare_paper_alignment(channel, filtered, fs, neo_samples, offsets, samples, output_dir):
    # Project choice: search the existing 2 ms event clip. NEO detection excludes
    # 10 ms at both ends, leaving room to extract a second clip after alignment.
    waves = filtered[neo_samples[:, None] + offsets]
    middle = waves[:, 1:-1]
    peak_mask = (middle > 0) & (middle > waves[:, :-2]) & (middle >= waves[:, 2:])
    trough_mask = (middle < 0) & (middle < waves[:, :-2]) & (middle <= waves[:, 2:])
    peak = offsets[1:-1][np.argmax(np.where(peak_mask, middle, -np.inf), axis=1)]
    trough = offsets[1:-1][np.argmin(np.where(trough_mask, middle, np.inf), axis=1)]
    weights = np.abs(np.diff(waves, n=2, axis=1))
    total = weights.sum(axis=1)
    center = np.divide(weights @ offsets[1:-1], total, out=np.full(total.shape, np.nan),
                       where=total > 0)
    crossing_mask = (waves[:, :-1] < 0) & (waves[:, 1:] >= 0)
    j = np.argmax(crossing_mask, axis=1)
    rows = np.arange(len(waves))
    step = waves[rows, j+1] - waves[rows, j]
    crossing = offsets[j] + np.divide(-waves[rows, j], step, out=np.zeros_like(step),
                                      where=crossing_mask.any(axis=1))
    anchors = neo_samples[:, None] + np.column_stack((
        np.where(peak_mask.any(axis=1), peak, np.nan),
        np.where(trough_mask.any(axis=1), trough, np.nan),
        center, np.where(crossing_mask.any(axis=1), crossing, np.nan)))
    with (output_dir / f"CH{channel}_alignment_samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["neo_sample", "positive_peak_sample", "negative_trough_sample",
                         "curvature_center_sample", "first_rising_zero_sample"])
        for index, times in zip(neo_samples, anchors):
            writer.writerow([index, *(t if np.isfinite(t) else "" for t in times)])

    titles = ["Largest positive peak", "Deepest negative trough",
              "Curvature-weighted center", "First rising zero crossing"]
    time_ms = offsets * 1000 / fs
    for number, ids, label in samples:
        # Compare identical events in all four panels; report unavailable landmarks.
        paired = anchors[ids]
        paired = paired[np.isfinite(paired).all(axis=1)]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True,
                                 constrained_layout=True)
        fig.suptitle(f"Set 7  |  CH{channel}  |  K = {NEO_K}  |  "
                     f"{len(paired)} of {len(ids)} sampled events with all landmarks")
        for ax, title, positions in zip(axes.flat, titles, paired.T):
            # Evaluate fractional centers and crossings by linear interpolation.
            base = np.floor(positions).astype(int)
            fraction = (positions - base)[:, None]
            indices = base[:, None] + offsets
            clips = filtered[indices] + fraction * (filtered[indices+1] - filtered[indices])
            segments = np.stack((np.broadcast_to(time_ms, clips.shape), clips), axis=-1)
            ax.add_collection(LineCollection(segments, colors=BLUE, linewidths=0.7,
                                             alpha=0.65 if len(ids) <= 20 else 0.12))
            ax.axvline(0, color="#c44922", linestyle="--", linewidth=1)
            ax.set(title=title, xlabel="Time from landmark (ms)", ylabel="Filtered voltage (µV)",
                   xlim=(time_ms[0], time_ms[-1]))
            ax.autoscale_view(scalex=False)
        save(fig, output_dir / f"{number}_CH{channel}_paper_alignment_{label}.png")


def plot_alignment(channel, filtered, fs, neo_samples, output_dir):
    # Choose the nearest actual local voltage maximum; ties favor the earlier peak.
    maxima = find_peaks(filtered)[0]
    if neo_samples.size:
        right = np.searchsorted(maxima, neo_samples)
        before = maxima[np.maximum(right - 1, 0)]
        after = maxima[np.minimum(right, maxima.size - 1)]
        peaks = np.where(abs(before - neo_samples) <= abs(after - neo_samples), before, after)
    else:
        peaks = neo_samples.copy()

    # Find the steepest rising sample interval leading into that same maximum.
    rise_offsets = np.arange(-round(0.0004 * fs), 1)
    rise_indices = np.maximum(peaks[:, None] + rise_offsets, 0)
    slopes = np.diff(filtered[rise_indices], axis=1)
    slope_samples = rise_indices[np.arange(peaks.size), np.argmax(slopes, axis=1) + 1]

    offsets = np.arange(-round(0.0005 * fs), round(0.0015 * fs) + 1)
    time_ms = offsets * 1000 / fs
    methods = [
        ("04", "neo_reference", "Before realignment: NEO peak", neo_samples),
        ("05", "local_maximum", "Aligned to local voltage maximum", peaks),
        ("06", "maximum_slope", "Aligned to maximum rising slope", slope_samples),
    ]
    # Require complete windows for the same candidates across all three figures.
    valid = np.ones(neo_samples.size, dtype=bool)
    for _, _, _, anchors in methods:
        valid &= (anchors + offsets[0] >= 0) & (anchors + offsets[-1] < filtered.size)

    eligible = np.flatnonzero(valid)
    sample_size = min(eligible.size, max(1, int(np.ceil(eligible.size * ALIGNMENT_PLOT_FRACTION))))
    rng = np.random.default_rng(484)
    selected = np.sort(rng.choice(eligible, size=sample_size, replace=False))

    detail = np.sort(rng.choice(eligible, size=min(20, eligible.size), replace=False))
    compare_paper_alignment(channel, filtered, fs, neo_samples, offsets,
                            [(10, selected, "subset"), (11, detail, "20spikes")], output_dir)
    # Keep the scale common within each trio; the detail views use their own range.
    for indices, shift, suffix, width, opacity in (
        (selected, 0, "", 0.35, 0.12),
        (detail, 3, "_20spikes", 0.9, 0.70),
    ):
        figures = []
        low, high = 0.0, 0.0
        for number, name, title, anchors in methods:
            fig, ax = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
            ax.set_facecolor("white")
            anchors = anchors[indices]
            for begin in range(0, anchors.size, 1000):
                batch = anchors[begin:begin+1000]
                waves = filtered[batch[:, None] + offsets]
                low, high = min(low, waves.min()), max(high, waves.max())
                segments = np.stack((np.broadcast_to(time_ms, waves.shape), waves), axis=-1)
                ax.add_collection(LineCollection(segments, colors=BLUE, linewidths=width,
                                                 alpha=opacity), autolim=False)
            ax.axvline(0, color="#c44922", linestyle="--", linewidth=1.2)
            fig.suptitle(f"Set 7  |  CH{channel}  |  K = {NEO_K}", fontsize=18, fontweight="bold")
            ax.set(title=f"{title} | {indices.size:,} of {eligible.size:,} events", xlabel="Time relative to reference (ms)",
                   ylabel="Filtered voltage (µV)", xlim=(time_ms[0], time_ms[-1]))
            ax.set_xticks([-0.5, 0, 0.5, 1, 1.5])
            figures.append((fig, ax, output_dir / f"{int(number) + shift:02d}_CH{channel}_{name}{suffix}.png"))
        padding = max((high - low) * 0.04, 0.1)
        for fig, ax, path in figures:
            ax.set_ylim(low - padding, high + padding)
            save(fig, path)


def neo_candidates(filtered, fs):
    # neo[j] corresponds to voltage sample j + 1.
    neo = filtered[1:-1]**2 - filtered[:-2] * filtered[2:]
    margin = fs // 100
    interior = neo[margin-1:len(filtered)-margin-1]
    baseline = np.median(interior)
    scale = np.median(np.abs(interior - baseline)) / 0.67448975
    threshold = baseline + NEO_K * scale
    # Suppress repeated energy peaks within 1 ms, keeping the largest first.
    indexes = np.empty(0, dtype=int)
    if scale > 0:
        indexes = find_peaks(interior, height=threshold, distance=fs//1000)[0]
    energy_samples = indexes + margin
    energies = interior[indexes]
    # Use the strongest signed voltage excursion within +/-0.2 ms for the marker.
    offsets = np.arange(-round(fs*0.0002), round(fs*0.0002)+1)
    clips = filtered[energy_samples[:, None] + offsets]
    voltage_samples = energy_samples + offsets[np.argmax(np.abs(clips), axis=1)]
    return neo, threshold, energy_samples, energies, voltage_samples


def detect_neo(channel, filtered, fs, start, output_dir):
    neo, threshold, energy_samples, energies, voltage_samples = neo_candidates(filtered, fs)
    with (output_dir / f"CH{channel}_NEO_locations.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["neo_sample", "voltage_peak_sample", "peak_time_s", "peak_uV",
                         "neo_uV2", "K", "threshold_uV2"])
        writer.writerows((i, j, j/fs, filtered[j], energy, NEO_K, threshold)
                         for i, j, energy in zip(energy_samples, voltage_samples, energies))
    if start is None:
        return  # Full event table saved; only the example channel needs a plot.
    plot_neo_window(channel, filtered, fs, start, neo, threshold, voltage_samples,
                    output_dir / f"03_CH{channel}_NEO_K{NEO_K}.png")
    plot_alignment(channel, filtered, fs, energy_samples, output_dir)


def plot_neo_window(channel, filtered, fs, start, neo, threshold, voltage_samples, path):
    shown = voltage_samples[(voltage_samples >= start) & (voltage_samples < start+fs)]
    window = slice(start, start+fs)
    trace = filtered[window]
    energy_trace = neo[start-1:start+fs-1]
    t = (start + np.arange(fs)) / fs
    low = min(energy_trace.min(), threshold)
    high = max(energy_trace.max(), threshold)
    pad = max(0.04*(high-low), 0.1)
    vlim = max(1.06*np.max(np.abs(trace)), 0.1)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 6.8), constrained_layout=True)
    fig.suptitle(f"Set 7 | CH{channel} | NEO detection | K = {NEO_K} | {start/fs:g}–{start/fs+1:g} s")
    top.plot(t, energy_trace, color=BLUE, lw=0.5)
    top.axhline(threshold, color="#c44922", lw=1.0,
                label=f"Threshold = {threshold:.2f} µV²")
    top.legend(loc="upper right", frameon=False)
    top.set(title="NEO and detection threshold", ylabel="NEO (µV²)", ylim=(low-pad, high+pad))
    bottom.plot(t, trace, color=BLUE, lw=0.5)
    bottom.scatter(shown/fs, filtered[shown], marker="v", s=36,
                   facecolors="none", edgecolors="#c44922", linewidths=1, zorder=3)
    bottom.set(title=f"Filtered voltage | {len(shown)} candidate events",
               ylabel="Voltage (µV)", ylim=(-vlim, vlim))
    for ax in (top, bottom):
        ax.set(xlim=(start/fs, start/fs+1), xlabel="Time from recording start (s)")
        ax.set_xticks(start/fs + np.linspace(0, 1, 11))
        ax.xaxis.set_major_formatter("{x:g}")
        ax.tick_params(direction="in", top=True, right=True)
    save(fig, path)


def plot_raw_spectra(mapping, output_dir, archive, event_writer):
    fs = int(mapping["fs"])
    channels = np.sort(mapping["chanMap"][mapping["connected"].astype(bool)])
    fig, axes = plt.subplots(8, 8, figsize=(17, 13), sharex=True, sharey=True,
                             constrained_layout=True)
    reference = None
    traces = {}
    overview = slice(round(1.8*fs), round(2.8*fs))
    detail = slice(round(2.30*fs), round(2.40*fs))
    raw_map = np.full((64, detail.stop - detail.start), np.nan)
    # Include one second on either side to keep filter edges outside the figure.
    comparison_slice = slice(14*fs, 17*fs)
    for channel in channels:
        ch = int(channel)
        raw, first, _ = load_channel(ch, fs)
        if reference is None:
            reference = (first, len(raw))
            common_mean = np.zeros_like(raw)
        if reference != (first, len(raw)):
            raise ValueError(f"CH{ch} recording does not match the other channels")
        # Average windowed Fourier power over the recording (1 Hz bin spacing).
        freq, psd = welch(raw, fs=fs, window="hann", nperseg=fs, noverlap=fs//2,
                          detrend="constant", scaling="density")
        raw_map[ch-1] = raw[detail]
        if ch in (EXAMPLE, 1, 22):
            traces[ch] = raw[overview].copy()
        common_mean += raw
        if ch == EXAMPLE:
            example_raw = raw[comparison_slice].copy()
        ax = axes.flat[ch-1]
        ax.loglog(freq[1:], psd[1:], color=BLUE, linewidth=0.65)
        for cutoff in (300, 3000):
            ax.axvline(cutoff, color="#A64424", linestyle="--", linewidth=0.7, zorder=1)
        ax.set_title(f"CH{ch}", fontsize=10)
        ax.tick_params(labelsize=8)
        # A disconnected channel can leave a gap along the edge of the grid.
        ax.tick_params(labelbottom=ch > 56, labelleft=(ch-1) % 8 == 0)
    for ch in mapping["chanMap"][~mapping["connected"].astype(bool)]:
        ax = axes.flat[int(ch)-1]
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"CH{ch}\nDisconnected", transform=ax.transAxes,
                ha="center", va="center", color="gray")
    axes.flat[0].set_xlim(1, fs/2)
    fig.suptitle(f"Set 7 | Raw voltage power spectra | {len(channels)} connected channels",
                 fontsize=18, fontweight="bold")
    fig.supxlabel("Frequency (Hz)   |   Dashed lines: 300 Hz and 3000 Hz")
    fig.supylabel("Power spectral density (µV²/Hz)")
    save(fig, output_dir / "01_raw_voltage_power_spectra.png")
    common_mean /= len(channels)
    plot_raw_and_mean(traces, common_mean[overview], overview.start, fs, output_dir)
    plot_voltage_maps((raw_map, raw_map - common_mean[detail]),
                      ("Raw voltage", "After common mean subtraction"), detail.start, fs,
                      "Raw voltage and common mean subtraction", "Voltage (µV)",
                      output_dir / "03_raw_common_mean_heatmaps.png")
    plot_common_mean_comparison(example_raw, common_mean[comparison_slice], len(channels),
                                fs, output_dir)
    plot_neo_rasters(channels, common_mean, reference, fs, output_dir, archive, event_writer)


def save_array(archive, key, array):
    # Stream one array at a time into a NumPy-compatible, ZIP64-capable NPZ.
    with archive.open(key + ".npy", "w", force_zip64=True) as member:
        np.lib.format.write_array(member, np.asarray(array), allow_pickle=False)


def plot_event_spectra(voltage, samples, fs, output_dir):
    # Extract from the mean-subtracted voltage BEFORE band-pass filtering.
    half = round(0.008 * fs)
    length = 2 * half
    guard = fs // 100
    centers = np.sort(samples)
    candidates = centers[(centers >= half + guard) & (centers <= len(voltage)-half-guard)]
    background = np.arange(guard + half, len(voltage)-half-guard+1, length)
    # Leave an additional 1 ms around each background window free of candidates.
    radius = half + round(0.001 * fs)
    background = background[np.searchsorted(centers, background-radius) ==
                            np.searchsorted(centers, background+radius, side="right")]
    n = min(1000, len(candidates), len(background))
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    if n:
        rng = np.random.default_rng(7)
        offsets = np.arange(-half, half)
        for pool, label, color in ((candidates, "Candidate-centered", BLUE),
                                   (background, "Candidate-free background", "#555555")):
            clips = voltage[rng.choice(pool, n, replace=False)[:, None] + offsets]
            freq, psd = welch(clips, fs=fs, window="hann", nperseg=length, noverlap=0,
                              detrend="constant", scaling="density", axis=1)
            ax.loglog(freq[1:], psd.mean(axis=0)[1:], color=color, label=label)
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, "Insufficient eligible windows", transform=ax.transAxes, ha="center")
    for hz in (300, 3000):
        ax.axvline(hz, color="#a64424", ls="--", lw=1)
    ax.set(xlabel="Frequency (Hz)", ylabel="Power spectral density (µV²/Hz)",
           title=f"Before band-pass | 16 ms windows | {n} per group")
    fig.suptitle(f"Set 7 | CH{EXAMPLE} | Candidate and background spectra")
    save(fig, output_dir / f"09_CH{EXAMPLE}_candidate_background_spectra.png")


def plot_neo_rasters(channels, common_mean, reference, fs, output_dir, archive, event_writer):
    # Fixed interval includes the near-synchronous detections around 2.35 s.
    zoom_start, zoom_end = 2.30, 2.40
    first_sample, last_sample = round(zoom_start * fs), round(zoom_end * fs)
    bin_edges = np.linspace(zoom_start, zoom_end, 101)
    details = []
    counts = np.zeros((2, len(channels)), dtype=int)
    noise_rows = []
    sos = butter(3, [300, 3000], btype="bandpass", fs=fs, output="sos")
    save_array(archive, "filter_sos", sos)
    save_array(archive, "first_acquisition_sample", reference[0])
    save_array(archive, "n_samples", reference[1])
    for subtract_mean in (False, True):
        events = {}
        voltage_map = np.full((64, last_sample - first_sample), np.nan)
        active_channels = np.zeros(len(bin_edges) - 1, dtype=int)
        for column, channel in enumerate(channels):
            ch = int(channel)
            voltage, first, _ = load_channel(ch, fs)
            if (first, len(voltage)) != reference:
                raise ValueError(f"CH{ch} is not aligned to the common mean")
            if subtract_mean:
                voltage -= common_mean
            filtered = sosfiltfilt(sos, voltage)
            # Same signed-voltage peak timestamps as the original CH44 event table.
            neo, threshold, energy_samples, energies, peak_samples = neo_candidates(filtered, fs)
            interior = filtered[fs//100:- (fs//100)]
            sigma = np.median(np.abs(interior - np.median(interior))) / 0.67448975
            condition = "mean_subtracted_bandpass" if subtract_mean else "bandpass_only"
            noise_rows.append((ch, condition, sigma, threshold))
            if subtract_mean:
                table = np.empty(len(peak_samples), dtype=[
                    ("channel", "<i2"), ("neo_sample", "<i8"), ("peak_sample", "<i8"),
                    ("peak_time_s", "<f8"), ("peak_uV", "<f8"), ("neo_uV2", "<f8")])
                table["channel"], table["neo_sample"], table["peak_sample"] = ch, energy_samples, peak_samples
                table["peak_time_s"] = peak_samples / fs
                table["peak_uV"], table["neo_uV2"] = filtered[peak_samples], energies
                save_array(archive, f"events_CH{ch}", table)
                save_array(archive, f"filtered_uV_CH{ch}", filtered.astype(np.float32))
                event_writer.writerows(table)
            counts[int(subtract_mean), column] = peak_samples.size
            if subtract_mean and ch == EXAMPLE:
                plot_event_spectra(voltage, peak_samples, fs, output_dir)
                plot_neo_window(ch, filtered, fs, 15 * fs, neo, threshold, peak_samples,
                                output_dir / f"05_CH{ch}_NEO_K{NEO_K}.png")
            in_window = (peak_samples >= first_sample) & (peak_samples < last_sample)
            events[ch] = peak_samples[in_window] / fs
            del neo
            voltage_map[ch - 1] = filtered[first_sample:last_sample]
            active_channels += np.histogram(events[ch], bins=bin_edges)[0] > 0
        details.append((events, voltage_map, active_channels))
    noise = np.array(noise_rows, dtype=[("channel", "<i2"), ("condition", "U32"),
                                        ("noise_mad_uV", "<f8"), ("neo_threshold_uV2", "<f8")])
    save_array(archive, "channel_noise", noise)
    with (output_dir / "channel_noise.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(noise.dtype.names)
        writer.writerows(noise)
    plot_detection_counts(channels, counts, output_dir)
    plot_common_mean_detail(details, bin_edges, fs, first_sample, output_dir)


def plot_detection_counts(channels, counts, output_dir):
    totals = counts.sum(axis=1)
    with (output_dir / "06_neo_detection_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["channel", "bandpass_only", "mean_subtracted_bandpass",
                         "before_minus_after", "reduction_percent"])
        for channel, (before, after) in zip([*channels, "Total"], [*counts.T, totals]):
            difference = before - after
            writer.writerow([channel, before, after, difference,
                             f"{100 * difference / before:.2f}" if before else ""])

    labels = ("BP only", "Mean-subtracted + BP")
    colors = ("#80431F", "#165884")
    fig, axes = plt.subplots(4, 1, figsize=(13, 11), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 2, 2, 1]})
    axes[1].sharey(axes[0])
    for ax, first in zip(axes[:2], (1, 33)):
        use = (channels >= first) & (channels < first + 32)
        for values, offset, color, label in zip(counts, (-0.21, 0.21), colors, labels):
            ax.bar(channels[use] + offset, values[use], width=0.40, color=color, label=label)
        ax.set(xticks=np.arange(first, first + 32), xlim=(first-0.7, first+31.7),
               ylabel="Detections", title=f"Channels {first}–{first+31}")
        if first <= 38 < first + 32:
            ax.axvspan(37.5, 38.5, color="0.91", zorder=0)
    axes[0].legend(frameon=False, ncol=2)
    axes[1].set_xlabel("Recording channel | CH38 disconnected")
    # Common integer-width bins include connected channels with zero detections.
    bin_width = max(1, int(np.ceil((counts.max() + 1) / 12)))
    edges = np.arange(0, counts.max() + bin_width + 1, bin_width)
    axes[2].hist(counts.T, bins=edges, color=colors, label=labels, rwidth=0.9)
    axes[2].set(xlabel="Candidate detections per channel", ylabel="Number of channels",
                title=f"Distribution across channels | {len(channels)} per condition")
    axes[2].locator_params(axis="y", integer=True)
    axes[2].legend(frameon=False)
    bars = axes[3].barh(labels, totals, color=colors, height=0.55)
    axes[3].invert_yaxis()
    axes[3].bar_label(bars, labels=[f"{n:,}" for n in totals], padding=4)
    axes[3].set(xlim=(0, max(1, totals.max()) * 1.15), xlabel="Channel detections",
                title=f"Array total | {len(channels)} connected channels")
    fig.suptitle(f"Set 7 | Candidate spike counts | Full recording | NEO K = {NEO_K}")
    save(fig, output_dir / "06_neo_detection_counts.png")


def plot_common_mean_detail(details, edges, fs, first_sample, output_dir):
    titles = ("Band-pass only", "Common mean subtracted, then band-pass")
    colors = ("#80431F", "#165884")
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 9), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 2, 1]})
    for ax, (events, _, counts), title, color in zip(axes[:2], details, titles, colors):
        for ch, times in events.items():
            ax.plot(times, np.full(times.size, ch), linestyle="none", marker="o",
                    markersize=2.5, markeredgewidth=0, color=color)
        ax.axhspan(37.5, 38.5, color="0.92", zorder=0)
        ax.set(ylim=(0.5, 64.5), yticks=[1, 16, 32, 38, 48, 64], ylabel="Channel ID",
               title=f"{title} | {sum(t.size for t in events.values()):,} detections")
        axes[2].stairs(counts, edges, color=color, linewidth=1.5,
                       label=f"{title} (max {counts.max()}/63)")
    axes[2].set(xlim=(edges[0], edges[-1]), ylim=(-2, 66), yticks=[0, 21, 42, 63],
                xlabel="Time from recording start (s)", ylabel="Channels per 1 ms")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.40), ncol=2, frameon=False)
    fig.suptitle(f"Set 7 | Cross-channel NEO detections | K = {NEO_K}")
    save(fig, output_dir / "07_common_mean_detection_synchrony.png")

    maps = [detail[1] for detail in details]
    plot_voltage_maps(maps, titles, first_sample, fs, "Band-pass voltage across channels",
                      "Filtered voltage (µV)", output_dir / "08_common_mean_voltage_heatmaps.png")


def plot_voltage_maps(maps, titles, first_sample, fs, heading, label, path):
    limit = max(float(np.nanpercentile(np.abs(maps), 99)), 0.1)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("0.90")
    left = (first_sample - 0.5) / fs
    right = left + maps[0].shape[1] / fs
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 7), constrained_layout=True)
    for ax, matrix, title in zip(axes, maps, titles):
        image = ax.imshow(matrix, origin="lower", aspect="auto", interpolation="nearest",
                          extent=(left, right, 0.5, 64.5), cmap=cmap, vmin=-limit, vmax=limit)
        ax.set(title=title, ylabel="Channel ID", yticks=[1, 16, 32, 38, 48, 64])
    axes[-1].set_xlabel("Time from recording start (s)")
    fig.colorbar(image, ax=axes, extend="both", label=label)
    fig.suptitle(f"Set 7 | {heading} | CH38 disconnected")
    save(fig, path)


def plot_common_mean_comparison(raw, common_mean, channel_count, fs, output_dir):
    sos = butter(3, [300, 3000], btype="bandpass", fs=fs, output="sos")
    direct = sosfiltfilt(sos, raw)
    residual = raw - common_mean
    referenced = sosfiltfilt(sos, residual)
    windows = [(15.750, 15.820), (15.490, 15.510)]
    fig, axes = plt.subplots(5, 1, figsize=(12, 12), constrained_layout=True)
    axes[1].sharey(axes[0])
    axes[4].sharey(axes[3])
    samples = np.arange(round(fs), round(2 * fs))  # Input segment starts at 14 s.
    for ax, trace, title, color in zip(
        axes[:3], (raw, residual, referenced),
        ("Raw voltage", f"After {channel_count}-channel mean subtraction",
         "After mean subtraction and 300–3000 Hz band-pass"),
        (BLUE, "#b64a23", "#165884"),
    ):
        ax.plot(14 + samples / fs, trace[samples], color=color, lw=0.7)
        ax.set(title=f"{title} | 15–16 s", xlim=(15, 16), ylabel="Voltage (µV)")
        for start, end in windows:
            ax.axvspan(start, end, color="0.5", alpha=0.12)
    limit = max(1.05 * np.max(np.abs(referenced[samples])), 0.1)
    axes[2].set_ylim(-limit, limit)
    for ax, (start, end) in zip(axes[3:], windows):
        samples = np.arange(round((start-14)*fs), round((end-14)*fs))
        time = 14 + samples / fs
        ax.plot(time, direct[samples], color=BLUE, lw=0.85, label="BP only")
        ax.plot(time, referenced[samples], color="#b64a23", lw=0.8, alpha=0.85,
                label="Mean-subtracted + BP")
        ax.set(title=f"{start:.3f}–{end:.3f} s", xlim=(start, end), ylabel="Voltage (µV)")
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.legend(loc="lower right")
    fig.supxlabel("Time from recording start (s)")
    fig.suptitle(f"Set 7 | CH{EXAMPLE} | Common mean subtraction and 300–3000 Hz band-pass")
    save(fig, output_dir / f"04_CH{EXAMPLE}_common_mean_comparison.png")


def plot_raw_and_mean(traces, common_trace, first_sample, fs, output_dir):
    fig, axes = plt.subplots(4, 2, figsize=(13, 8), sharex="col", sharey=True,
                             gridspec_kw={"width_ratios": [2, 1]}, constrained_layout=True)
    time = (first_sample + np.arange(common_trace.size)) / fs
    zoom = (time >= 2.30) & (time < 2.40)
    rows = [(f"CH{ch}", traces[ch]) for ch in (EXAMPLE, 1, 22)]
    rows.append(("63-channel mean", common_trace))
    for (left, right), (label, trace) in zip(axes, rows):
        left.plot(time, trace, color=BLUE, lw=0.55)
        left.axvspan(2.30, 2.40, color="0.5", alpha=0.15)
        left.set(ylabel=f"{label} (µV)", xlim=(1.8, 2.8))
        right.plot(time[zoom], trace[zoom], color=BLUE, lw=0.75)
        right.set_xlim(2.30, 2.40)
    axes[0, 0].set_title("1.8–2.8 s")
    axes[0, 1].set_title("2.30–2.40 s")
    fig.supxlabel("Time from recording start (s)")
    fig.suptitle("Set 7 | Raw voltage and the simultaneous 63-channel mean")
    save(fig, output_dir / "02_raw_channels_and_common_mean.png")


def run_spike_analysis(mapping, output_dir):
    channels = mapping["chanMap"]
    fs = int(mapping["fs"])
    # This optional older diagnostic follows the same common reference as the handoff.
    connected_ids = channels[mapping["connected"].astype(bool)]
    common_mean, first_sample, _ = load_channel(int(connected_ids[0]), fs)
    for ch in connected_ids[1:]:
        voltage, first, _ = load_channel(int(ch), fs)
        if first != first_sample or len(voltage) != len(common_mean):
            raise ValueError("Cannot compute the common mean of misaligned recordings")
        common_mean += voltage
    common_mean /= len(connected_ids)
    sos = butter(3,[300,3000],btype="bandpass",fs=fs,output="sos")
    fig, ax = plt.subplots(figsize=(4.8,11), constrained_layout=True)
    fig.suptitle("Set 7   |   Probe contact map")
    ax.set(xlabel="x (map units)",ylabel="y (map units)",xlim=(4,96),ylim=(-5,335))
    ax.set_xticks([20,40,60,80])
    ax.set_title("Blue: connected    Orange: CH44    Gray: disconnected",fontsize=9)
    with (output_dir/"channel_qc.csv").open("w",newline="") as qfile, (output_dir/"candidate_events.csv").open("w",newline="") as efile:
        qc, events = csv.writer(qfile), csv.writer(efile)
        qc.writerow(["channel","map_x","map_y","connected","duration_s","adc_rail_samples","raw_sd_uV","filtered_center_uV","noise_MAD_sigma_uV","threshold_offset_uV","candidates","rate_Hz"])
        events.writerow(["channel","sample_zero_based","acquisition_sample","time_from_start_s","filtered_peak_uV"])
        reference = None
        for ch,x,y,connected in zip(channels,mapping["xcoords"],mapping["ycoords"],mapping["connected"]):
            ch = int(ch)
            color = "#888888" if not connected else ("#bd512c" if ch==EXAMPLE else BLUE)
            ax.scatter(x,y,s=470,color=color)
            ax.text(x,y,str(ch),ha="center",va="center",color="white",fontsize=9)
            raw,first,rails = load_channel(ch,fs)
            if reference is None:
                reference = (first,len(raw))
            assert reference == (first,len(raw))
            duration = len(raw)/fs
            row = [ch,x,y,int(connected),duration,rails,np.std(raw)]
            if not connected:
                qc.writerow(row+[""]*5)
                continue
            filtered = sosfiltfilt(sos, raw - common_mean)
            center = np.median(filtered)
            amplitude = np.abs(filtered-center)
            sigma = np.median(amplitude)/0.67448975
            peaks = np.array([],dtype=int)
            if sigma > 0:
                peaks = find_peaks(amplitude,height=5*sigma,distance=fs//1000)[0]
                peaks = peaks[(peaks>=fs//100) & (peaks<len(raw)-fs//100)]
            qc.writerow(row+[center,sigma,5*sigma,len(peaks),len(peaks)/duration])
            events.writerows((ch,i,first+i,f"{i/fs:.9f}",f"{filtered[i]:.6f}") for i in peaks)
            start = None
            if ch==EXAMPLE:
                start = plot_waveforms(raw, filtered, peaks, fs, output_dir)
            if ch == EXAMPLE or NEO_ALL_CONNECTED:
                detect_neo(ch, filtered, fs, start, output_dir)
    save(fig, output_dir / "01_probe_map.png")


def plot_probe_map(mapping, output_dir):
    channels = mapping["chanMap"]
    connected = mapping["connected"].astype(bool)
    x, y = mapping["xcoords"], mapping["ycoords"]
    fig, ax = plt.subplots(figsize=(4.3, 9), constrained_layout=True)
    for mask, label, color in (
        (connected, "Connected", BLUE),
        (~connected, "Disconnected", "#888888"),
    ):
        ax.scatter(x[mask], y[mask], s=40, marker="o", color=color,
                   label=f"{label} | {mask.sum()}")
    for ch, xpos, ypos in zip(channels, x, y):
        ax.annotate(str(int(ch)), (xpos, ypos), xytext=(5, 1),
                    textcoords="offset points", va="center", fontsize=9)
    # Reference tick positions are distance labels; contacts retain their file coordinates.
    ax.set(xlabel="X (µm)", ylabel="Y (µm)", aspect="equal",
           xticks=[25, 50, 75], yticks=np.arange(0, y.max() + 1, 50),
           xlim=(float(x.min()) - 6, float(x.max()) + 14),
           ylim=(0, float(y.max()) + 12))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, markerscale=0.65,
              frameon=False)
    fig.suptitle("Set 7 | Electrode geometry")
    save(fig, output_dir / "00a_probe_channel_map.png")


def plot_stage1_workflow(output_dir):
    steps = (
        ("Raw recording", "Voltage and spectra | 63 channels"),
        ("Common mean subtraction", "Subtract the array mean at each sample"),
        ("Band-pass filtering", "Zero-phase filter | 300–3000 Hz"),
        ("NEO detection", f"Channel-specific threshold | K = {NEO_K}"),
        ("Candidate spike locations", "Largest |voltage| within ±0.2 ms of NEO peak"),
    )
    fig, ax = plt.subplots(figsize=(5.6, 4.9), constrained_layout=True)
    # Size every box from the widest rendered line. Layout dimensions are in points.
    renderer = fig.canvas.get_renderer()
    widths = [renderer.get_text_width_height_descent(line, font, False)[0]
              for name, detail in steps
              for line, font in ((name, FontProperties(size=14, weight="bold")),
                                 (detail, FontProperties(size=11)))]
    width = max(widths) * 72 / fig.dpi + 20
    height, gap = 42, 15
    pitch = height + gap
    ax.set(xlim=(-10, width + 10), ylim=(-height / 2 - 5, (len(steps)-1)*pitch + height/2 + 5),
           aspect="equal")
    ax.axis("off")
    for i, (name, detail) in enumerate(steps):
        y = (len(steps) - i - 1) * pitch
        box = FancyBboxPatch((0, y - height/2), width, height,
                             boxstyle="round,pad=0,rounding_size=7",
                             facecolor="white", edgecolor="black", linewidth=1.2)
        ax.add_patch(box)
        ax.text(width/2, y + 8, name, ha="center", va="center", fontsize=14, fontweight="bold")
        ax.text(width/2, y - 9, detail, ha="center", va="center", fontsize=11)
        if i < len(steps) - 1:
            ax.annotate("", xy=(width/2, y - height/2 - gap), xytext=(width/2, y - height/2),
                        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.2})
    fig.suptitle("Set 7 | Stage 1 processing workflow")
    save(fig, output_dir / "00b_stage1_workflow.png")


def main():
    plt.rcParams.update({
        "figure.titlesize": 18, "figure.titleweight": "bold", "figure.labelsize": 12,
        "axes.titlesize": 14, "axes.titleweight": "normal", "axes.labelsize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    })
    output_dir = RESULT_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)
    mapping = loadmat(DATA / "chanMap.mat", squeeze_me=True)
    plot_probe_map(mapping, output_dir)
    plot_stage1_workflow(output_dir)
    handoff = RESULT_ROOT / "Step2_Input"
    handoff.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=handoff) as staging:
        package = Path(staging) / "set7_stage1.npz"
        with ZipFile(package, "w", allowZip64=True) as archive, (
            output_dir / "candidate_events.csv"
        ).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["channel", "neo_sample", "peak_sample", "peak_time_s", "peak_uV", "neo_uV2"])
            for key in ("fs", "chanMap", "connected", "xcoords", "ycoords"):
                save_array(archive, key, mapping[key])
            save_array(archive, "neo_k", NEO_K)
            save_array(archive, "run_id", output_dir.name)
            save_array(archive, "processing", "Connected-channel mean subtraction; 300-3000 Hz zero-phase Butterworth; per-channel NEO. Sample indices are zero-based from recording start. Events precede spatial deduplication.")
            plot_raw_spectra(mapping, output_dir, archive, writer)
        package.replace(handoff / package.name)
    # run_spike_analysis(mapping, output_dir)


if __name__ == "__main__":
    main()
