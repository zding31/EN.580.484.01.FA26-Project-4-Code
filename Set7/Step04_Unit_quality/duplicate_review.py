"""Pairwise diagnostics for possible repeat detections in final Stage 3 units."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def summarize_shared_events(folder):
    """Count distinct anchor events across high-coverage pairs without chaining matches."""
    with (folder / "pair_timing_review.csv").open(newline="") as stream:
        pairs = [p for p in csv.DictReader(stream) if float(p["fraction_smaller_train"]) >= .9]
    partners = defaultdict(set)
    sizes = {}
    for p in pairs:
        a, b = p["unit_a"], p["unit_b"]
        partners[a].add(b)
        partners[b].add(a)
        sizes.update({a: int(p["spikes_a"]), b: int(p["spikes_b"])})
    anchors = sorted(u for u in partners if len(partners[u]) >= 2)
    hits = {u: defaultdict(set) for u in anchors}
    with (folder / "matched_events.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            for side, opposite in (("a", "b"), ("b", "a")):
                u, v = row["unit_" + side], row["unit_" + opposite]
                if u in hits and v in partners[u]:
                    hits[u][row["representative_event_" + side]].add(v)
    with (folder / "shared_event_patterns.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["anchor", "anchor_spikes", "matched_neighbors", "neighbor_count", "events"])
        for u in anchors:
            patterns = Counter(tuple(sorted(v)) for v in hits[u].values())
            patterns[()] = sizes[u] - len(hits[u])
            for pattern, count in sorted(patterns.items()):
                writer.writerow([u, sizes[u], "|".join(pattern), len(pattern), count])


def match_indices(a, b, fs):
    """Maximum-cardinality chronological 1:1 matching of sorted tenth-sample ticks."""
    limit = int(np.floor(.2 * fs / 100))
    i = j = 0
    pairs = []
    while i < len(a) and j < len(b):
        delta = b[j] - a[i]
        if delta < -limit:
            j += 1
        elif delta > limit:
            i += 1
        else:
            pairs.append((i, j))
            i += 1
            j += 1
    return np.asarray(pairs, dtype=int).reshape(-1, 2).T


def timing(a, b, fs):
    ia, ib = match_indices(a, b, fs)
    radius = int(np.floor(3 * fs / 100))
    left, right = b.searchsorted(a - radius), b.searchsorted(a + radius, side="right")
    gaps = [b[lo:hi] - t for t, lo, hi in zip(a, left, right) if hi > lo]
    return ia, ib, np.concatenate(gaps) * (100 / fs) if gaps else np.empty(0)


def calculate(run, out, units, scope, voltage_path):
    fs = scope["sampling_rate_Hz"]
    folder = out / "duplicate_review"
    folder.mkdir()
    trains, ids, peaks = {}, {}, {}
    for row in units:
        uid = row["unit_id"]
        with np.load(run / "Step4_Input" / f"{uid}.npz") as z:
            trains[uid] = np.rint(z["samples"] * 10).astype(np.int64)
            ids[uid] = z["representative_event_id"].astype(str)
        peaks[uid] = int(row["peak_channel"])
    with (out / "pair_quality.csv").open(newline="") as stream:
        unresolved = [p for p in csv.DictReader(stream)
                      if p.get("requires_pair_review", p["unresolved"]).lower() == "true"]
    summary, jobs = [], []
    offsets = np.arange(-round(.0005 * fs), round(.0015 * fs) + 1)
    with (folder / "matched_events.csv").open("w", newline="") as stream:
        ledger = csv.writer(stream)
        ledger.writerow(["unit_a", "unit_b", "representative_event_a", "representative_event_b",
                         "aligned_sample_a", "aligned_sample_b", "lag_b_minus_a_ms"])
        for p in unresolved:
            a, b = p["unit_a"], p["unit_b"]
            ta, tb = trains[a], trains[b]
            ia, ib, gaps = timing(ta, tb, fs)
            lag = (tb[ib] - ta[ia]) * (100 / fs)
            ledger.writerows(zip([a]*len(ia), [b]*len(ib), ids[a][ia], ids[b][ib],
                                 ta[ia]/10, tb[ib]/10, lag))
            n = len(ia)
            coverage = n / min(len(ta), len(tb))
            stem = f"{a}__{b}"
            np.savez_compressed(folder / f"{stem}_timing.npz", lag_ms=gaps)
            waveform = ""
            if coverage >= .9:
                waveform = f"{stem}_waveforms.npz"
                channels = {peaks[a], peaks[b]}
                for owners in (ids[a][ia], ids[b][ib]):
                    channels.update(int(e.split(":")[0][2:]) for e in owners)
                # Use B's absolute timestamp for every matched event on every
                # contact. This gives matched and B-only groups the same anchor.
                groups = (tb[ib], np.delete(ta, ia), np.delete(tb, ib))
                jobs.append((waveform, sorted(channels), groups))
            summary.append([a, b, len(ta), len(tb), n, n/len(ta), n/len(tb), coverage,
                            p["overlap_index"], np.median(lag) if n else "", waveform])
    with (folder / "pair_timing_review.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["unit_a","unit_b","spikes_a","spikes_b","matches_within_0p2ms",
                         "fraction_a","fraction_b","fraction_smaller_train","overlap_index",
                         "median_lag_ms","waveform_file"])
        writer.writerows(sorted(summary, key=lambda x: -x[7]))

    summarize_shared_events(folder)
    # Group requests by contact so each compressed continuous trace is read once.
    products = {name: {} for name, _, _ in jobs}
    with np.load(voltage_path) as raw:
        if str(raw["run_id"].item()) != scope["stage1_run_id"] or float(raw["fs"].item()) != fs:
            raise ValueError("Continuous voltage and Stage 3 recording identities differ")
        for ch in sorted({ch for _, channels, _ in jobs for ch in channels}):
            trace = raw[f"filtered_uV_CH{ch}"]
            for name, channels, groups in jobs:
                if ch not in channels:
                    continue
                for label, ticks in zip(("matched", "a_only", "b_only"), groups):
                    centers = np.rint(ticks / 10).astype(int)
                    valid = centers[(centers + offsets[0] >= 0) & (centers + offsets[-1] < len(trace))]
                    clips = trace[valid[:, None] + offsets]
                    record = products[name]
                    if len(clips):
                        quantiles = np.percentile(clips, [10, 50, 90], axis=0)
                    else:
                        quantiles = np.full((3, len(offsets)), np.nan)
                    record.setdefault(label, []).append(quantiles)
                    record[label + "_count"] = len(clips)
                    if label == "matched":
                        # Identical chronological indices across contacts.
                        select = np.linspace(0, len(clips)-1, min(20,len(clips)), dtype=int)
                        record.setdefault("examples", []).append(clips[select])
                        record["example_samples"] = valid[select]
    for name, channels, _ in jobs:
        np.savez_compressed(folder / name, channels=channels, offsets_ms=offsets*1000/fs,
                            **products[name])
    return dict(unresolved_pairs=len(summary), waveform_pairs=len(jobs), matching_window_ms=.2,
                waveform_min_smaller_coverage=.9, matched_waveform_anchor="B rounded to nearest sample",
                voltage_file=str(Path(voltage_path).resolve()))
