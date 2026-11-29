"""Counterfactual checks on fixed single-mode groups, before alignment or PCA."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass

import numpy as np


SPAN_TEST_MS = (.35, .50)
WEAK_TEST_SIGMA = (2., 3.)
SUPPORTED_SPAN_MS = .50
SUPPORTED_SIGMA = 3.
REASON_LABELS = {
    "no_proto_with_neighbor": "No strong extremum, nearby trigger",
    "competing_modes": "Multiple candidate modes",
    "unconverged_mode": "Mode did not converge",
    "time_span": "Time span only",
    "disconnected_footprint": "Disconnected contacts only",
    "repeated_contact": "Repeated contact only",
    "multiple_group_conflicts": "Multiple group constraints",
}


@dataclass
class ModeGroup:
    mode: int
    members: list
    span: int
    disconnected: bool
    repeated: bool
    bridge_sigmas: tuple = ()

    def accepted(self, limit, weak_sigma=None):
        spatial_ok = not self.disconnected or weak_sigma in self.bridge_sigmas
        return not self.repeated and self.span <= limit and spatial_ok

    def waveform_supported(self, fs):
        return (not self.repeated and self.span <= int(np.floor(SUPPORTED_SPAN_MS*fs/1000))
                and SUPPORTED_SIGMA in self.bridge_sigmas)


def has_weak_path(traces, neighbor_rows, seeds, trigger_rows, threshold, near, required_seeds=()):
    """Look for one same-polarity component containing this mode and all triggers."""
    for sign in (-1, 1):
        active = sign * traces > threshold
        visited = set()
        for row, t in seeds:
            seed = row, t
            if not seeds[seed] or seed in visited or not active[seed]:
                continue
            stack = [seed]
            visited.add(seed)
            supported = set()
            touched = set()
            rival = False
            while stack:
                r, j = stack.pop()
                if required_seeds and seeds.get((r, j)):
                    touched.add((r, j))
                if r in trigger_rows and abs(j - trigger_rows[r]) <= near:
                    supported.add(r)
                if seeds.get((r, j)) is False:
                    rival = True
                adjacent = [(k, j) for k in neighbor_rows[r]]
                if j:
                    adjacent.append((r, j-1))
                if j+1 < active.shape[1]:
                    adjacent.append((r, j+1))
                for node in adjacent:
                    if active[node] and node not in visited:
                        visited.add(node)
                        stack.append(node)
            if not rival and len(supported) == len(trigger_rows) and all(s & touched for s in required_seeds):
                return True
    return False


def measure_weak_bridges(groups, times, contacts, lookup, voltage, noise, near, search, max_span,
                         *, required_extrema=None):
    # Read each continuous channel once for all eligible snippets. The Stage 1
    # archive can be several GB; per-group full-channel reads are prohibitive.
    requests = defaultdict(list)
    snippets = {}
    for g in groups:
        if (required_extrema is None and not g.disconnected and g.span <= near) or g.repeated or g.span > max_span:
            continue
        ts = {c: int(times[c][i]) for c, i in g.members}
        start = max(0, min(ts.values()) - search)
        stop = max(ts.values()) + search + 1
        local = {k for c in ts for k in contacts[c]}
        if required_extrema is not None:
            local.update(c for sites in required_extrema[g.mode] for c, _ in sites)
        snippets[g.mode] = (start, ts, {})
        for ch in local:
            requests[ch].append((g.mode, start, stop))
    for ch, spans in requests.items():
        trace = voltage(ch)
        for mode, start, stop in spans:
            snippet = trace[start:stop].astype(float)
            snippets[mode][2][ch] = snippet / noise[ch] if noise[ch] > 0 else np.zeros_like(snippet)
    for g in groups:
        if g.mode not in snippets:
            continue
        start, ts, clips = snippets.pop(g.mode)
        channels = sorted(clips)
        traces = np.stack([clips[c] for c in channels])
        rows = {c: r for r, c in enumerate(channels)}
        adjacent = [[rows[k] for k in contacts[c] if k != c and k in rows] for c in channels]
        triggers = {rows[c]: t-start for c, t in ts.items()}
        seeds = {}
        for c in channels:
            extrema = lookup[c]
            lo, hi = extrema[:, 0].searchsorted([start, start+traces.shape[1]])
            for t, mode, stable in extrema[lo:hi]:
                seeds[rows[c], int(t)-start] = bool(stable and mode == g.mode)
        # Lowering the threshold can also connect a rival strong mode.
        required = [] if required_extrema is None else [
            {(rows[c], t-start) for c,t in sites} for sites in required_extrema[g.mode]]
        thresholds = WEAK_TEST_SIGMA if required_extrema is None else (SUPPORTED_SIGMA,)
        g.bridge_sigmas = tuple(threshold for threshold in thresholds
                                if has_weak_path(traces, adjacent, seeds, triggers, threshold, near, required))


def write_sensitivity(root, groups, fs, base_ms, total_neo, pending):
    base_limit = int(np.floor(base_ms*fs/1000))
    deferred = [g for g in groups if not g.accepted(base_limit)]
    with (root/"association_sensitivity.csv").open("w", newline="", encoding="utf8") as stream:
        out = csv.writer(stream)
        out.writerow(["rule", "max_group_span_ms", "max_group_span_samples", "weak_bridge_sigma",
                      "additional_single_mode_groups", "additional_neo_detections",
                      "unresolved_neo", "total_neo", "unresolved_fraction"])
        for ms in sorted({base_ms, *SPAN_TEST_MS}):
            limit = int(np.floor(ms*fs/1000))
            for threshold in (None, *WEAK_TEST_SIGMA):
                eligible = [g for g in deferred if g.accepted(limit, threshold)]
                added = sum(len(g.members) for g in eligible)
                left = len(pending) - added
                out.writerow(["span_cutoff", ms, limit, threshold, len(eligible), added, left, total_neo,
                              left/total_neo if total_neo else ""])
        eligible = [g for g in deferred if g.waveform_supported(fs)]
        added = sum(len(g.members) for g in eligible)
        left = len(pending) - added
        out.writerow(["waveform_supported", SUPPORTED_SPAN_MS, int(np.floor(SUPPORTED_SPAN_MS*fs/1000)),
                      SUPPORTED_SIGMA, len(eligible), added, left, total_neo, left/total_neo if total_neo else ""])
    with (root/"deferred_mode_groups.csv").open("w", newline="", encoding="utf8") as stream:
        out = csv.writer(stream)
        out.writerow(["baseline_segment_id", "mode", "n_neo", "span_samples", "span_ms", "over_time_limit",
                      "disconnected_footprint", "repeated_contact", "passing_bridge_sigmas", "waveform_supported"])
        for g in deferred:
            out.writerow([pending[g.members[0]], g.mode, len(g.members), g.span, g.span*1000/fs,
                          g.span > base_limit, g.disconnected, g.repeated, " ".join(map(str, g.bridge_sigmas)),
                          g.waveform_supported(fs)])
    # Exact sample strata let the reader distinguish a one-sample overrun
    # from an extended sequence that would require a much wider window.
    spans = Counter()
    detections = Counter()
    for g in deferred:
        if not g.disconnected and not g.repeated:
            spans[g.span] += 1
            detections[g.span] += len(g.members)
    with (root/"time_span_only.csv").open("w", newline="", encoding="utf8") as stream:
        out = csv.writer(stream)
        out.writerow(["span_samples", "span_ms", "excess_samples", "n_groups", "n_neo"])
        for span in sorted(spans):
            out.writerow([span, span*1000/fs, span-base_limit, spans[span], detections[span]])
