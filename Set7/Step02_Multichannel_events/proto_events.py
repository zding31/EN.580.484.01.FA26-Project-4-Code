"""NEO-guided space-time extrema and voltage-weighted Gaussian mean shift."""
from collections import defaultdict
import csv
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree
from association_qc import ModeGroup, SPAN_TEST_MS, measure_weak_bridges, write_sensitivity
from second_ring import review_second_ring

SEARCH_MS = .5
NOISE_MULTIPLE = 5.
SIGMA_XY_UM = 25.
SIGMA_T_MS = .25
MERGE_DISTANCE = .25
AUDIT_FIELDS = ("candidate_mode_ids", "selected_mode_id", "group_span_samples", "group_span_ms",
                "baseline_group_conflict_flags", "baseline_segment_id", "decision_evidence")


def density_modes(points, amplitudes):
    """Move scouts against fixed proto-events in scaled x, y, time coordinates."""
    tree = cKDTree(points)
    scouts = points.copy()
    stable = np.zeros(len(points), dtype=bool)
    for _ in range(100):
        moving = np.flatnonzero(~stable)
        if not len(moving):
            break
        for start in range(0, len(moving), 4096):
            rows = moving[start:start+4096]
            old = scouts[rows]
            nearby = tree.query_ball_point(old, 4.)
            lengths = np.fromiter(map(len, nearby), dtype=int, count=len(rows))
            ids = np.concatenate(nearby).astype(int)
            origin = np.repeat(np.arange(len(rows)), lengths)
            delta = points[ids] - old[origin]
            w = amplitudes[ids] * np.exp(-np.einsum("ij,ij->i", delta, delta))
            starts = np.r_[0, np.cumsum(lengths[:-1])]
            step = np.add.reduceat(w[:,None]*delta, starts, axis=0)/np.add.reduceat(w, starts)[:,None]
            scouts[rows] += step
            stable[rows] = np.linalg.norm(step, axis=1) < .001
    # Merge converged scouts around fixed representatives, avoiding transitive chains.
    final = cKDTree(scouts)
    labels = np.full(len(points), -1, dtype=int)
    for seed in np.argsort(-amplitudes, kind="stable"):
        if labels[seed] >= 0:
            continue
        members = np.asarray(final.query_ball_point(scouts[seed], MERGE_DISTANCE))
        labels[members[labels[members] < 0]] = seed
    return labels, stable


def associate(data, times, contacts, coords, fs, root, coincidence_ms, *, reference_noise=None,
              apply_waveform_support=True, apply_second_ring=False):
    @lru_cache(maxsize=8)
    def voltage(ch):
        return data[f"filtered_uV_CH{ch}"]

    search = round(SEARCH_MS*fs/1000)
    offsets = np.arange(-search, search+1)
    half = round(.0004*fs)
    proto, peaks, vpp, noise = [], {}, {}, {}
    for ch, neighbors in contacts.items():
        trace = voltage(ch)
        sigma = (np.median(np.abs(trace))/.6745 if reference_noise is None else reference_noise[ch])
        noise[ch] = sigma
        seeds = np.unique(np.concatenate([times[c] for c in neighbors]))
        hits = []
        for start in range(0, len(seeds), 4096):
            t = np.unique(seeds[start:start+4096,None]+offsets)
            t = t[(t>0)&(t<len(trace)-1)]
            v = trace[t].astype(float)
            sign, height = np.sign(v), np.abs(v)
            keep = (height > NOISE_MULTIPLE*sigma) & (height > sign*trace[t-1]) & (height > sign*trace[t+1])
            for c in neighbors[1:]:
                keep &= height > sign*voltage(c)[t]
            hits.append(t[keep])
        for t in np.unique(np.concatenate(hits)) if hits else ():
            proto.append((ch, int(t), float(trace[t])))
        ix = np.clip(times[ch][:,None]+np.arange(-half,half+1), 0, len(trace)-1)
        clips = trace[ix].astype(float)
        peaks[ch], vpp[ch] = np.abs(clips).max(axis=1), np.ptp(clips, axis=1)

    by_channel = defaultdict(list)
    if proto:
        points = np.asarray([(*coords[c], t*1000/fs) for c,t,v in proto])
        points /= [SIGMA_XY_UM, SIGMA_XY_UM, SIGMA_T_MS]
        modes, stable = density_modes(points, np.abs([v for c,t,v in proto]))
    else:
        modes, stable = [], []
    with (root/"proto_events.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["channel","sample","voltage_uV","mode","converged"])
        for (c,t,v), mode, ok in zip(proto, modes, stable):
            writer.writerow((c,t,v,mode,ok))
            by_channel[c].append((t,mode,ok))

    # Each NEO detection may support several modes. Preserve unresolved detections.
    parent, ambiguous_first, reason, unsupported = {}, {}, {}, set()
    confirmed = defaultdict(list)
    audit = {}

    def find(e):
        while parent[e] != e:
            parent[e] = parent[parent[e]]
            e = parent[e]
        return e

    def join(e, other):
        parent[find(e)] = find(other)

    anchor = {c:ts.copy() for c,ts in times.items()}
    mode_sample = {}
    if proto:
        amplitudes = np.abs([v for c,t,v in proto])
        weighted = np.bincount(modes, weights=amplitudes*np.asarray([t for c,t,v in proto]))
        total = np.bincount(modes, weights=amplitudes)
        mode_sample = {m:int(round(weighted[m]/total[m])) for m in np.flatnonzero(total)}
    owner, status, source_mode = {}, {}, {}
    lookup = {c:np.asarray(by_channel[c], dtype=np.int64).reshape(-1,3) for c in times}
    for c, ts in times.items():
        evidence = [set() for _ in ts]
        for neighbor in contacts[c]:
            arr = lookup[neighbor]
            lo = arr[:,0].searchsorted(ts-search)
            hi = arr[:,0].searchsorted(ts+search, side="right")
            for i in np.flatnonzero(hi>lo):
                for _,mode,ok in arr[lo[i]:hi[i]]:
                    evidence[i].add(mode)
                    if not ok:
                        reason[c,i] = "unconverged_mode"
        for i, modes_here in enumerate(evidence):
            e = (c,i)
            owner[e] = e
            parent[e] = e
            candidate_ids = " ".join(map(str, sorted(modes_here)))
            if len(modes_here)>1 and e not in reason:
                # Accept a distinct local footprint only if a single mode has
                # a stable extremum on this detection contact near its trigger,
                # and the other modes have no local extremum on this contact.
                own = lookup[c]
                window = own[own[:,0].searchsorted(ts[i]-search):
                             own[:,0].searchsorted(ts[i]+search,side="right")]
                own_modes = set(window[:,1])
                if len(own_modes)==1 and np.min(np.abs(window[:,0]-ts[i])) <= coincidence_ms*fs/1000:
                    modes_here = own_modes
            if not modes_here:
                unsupported.add(e)
            elif len(modes_here)>1 and e not in reason:
                reason[e] = "competing_modes"
            if e in reason:
                # Group unresolved snippets only with other unresolved snippets.
                for mode in modes_here:
                    join(e, ambiguous_first.setdefault(mode,e))
            elif modes_here:
                mode = next(iter(modes_here))
                confirmed[mode].append(e)
                source_mode[e] = mode
            audit[e] = (candidate_ids, source_mode.get(e, ""))
    limit = int(np.floor(coincidence_ms*fs/1000))
    # An unsupported isolated trigger is eligible. Nearby competing triggers
    # without a separating mode must be kept together for later resolution.
    for c,i in unsupported:
        t = times[c][i]
        for k in contacts[c]:
            ts = times[k]
            for j in range(ts.searchsorted(t-limit),ts.searchsorted(t+limit,"right")):
                if (k,j)!=(c,i):
                    reason[c,i] = "no_proto_with_neighbor"
                    if (k,j) in unsupported or (k,j) in reason:
                        join((c,i),(k,j))
    assignments = defaultdict(list)
    for e in parent:
        if e not in source_mode:
            assignments[find(e)].append(e)
    segments = {}
    pending = {}
    matches = defaultdict(set)
    mode_groups = []
    all_groups = [*confirmed.values(), *assignments.values()]
    reports = []
    for members in all_groups:
        winner = min(members, key=lambda e:(-peaks[e[0]][e[1]], e))
        c, i = winner
        channels = {k for k,j in members}
        samples = [int(times[k][j]) for k,j in members]
        span = max(samples)-min(samples)
        flags = []
        if winner in source_mode:
            visited = {c}
            frontier = [c]
            while frontier:
                neighbors = channels.intersection(contacts[frontier.pop()]) - visited
                visited.update(neighbors)
                frontier.extend(neighbors)
            group = ModeGroup(source_mode[winner], members, span, visited != channels,
                              len(channels) != len(members))
            mode_groups.append(group)
            if span > limit:
                flags.append("time_span")
            if group.disconnected:
                flags.append("disconnected_footprint")
            if group.repeated:
                flags.append("repeated_contact")
        conflict = bool(flags) or any(e in reason for e in members)
        if conflict:
            segment = f"SEG{len(segments)+1:07d}"
            segments[segment] = members
        for e in members:
            if conflict:
                pending[e] = segment
        reports.append((members, winner, span, flags, segment if conflict else ""))
    max_span = int(np.floor(max(coincidence_ms, *SPAN_TEST_MS)*fs/1000))
    measure_weak_bridges(mode_groups, times, contacts, lookup, voltage, noise, limit, search, max_span)
    write_sensitivity(root, mode_groups, fs, coincidence_ms, len(parent), pending)
    supported = {g.mode for g in mode_groups if g.waveform_supported(fs)} if apply_waveform_support else set()
    for members, winner, span, flags, segment in reports:
        mode = source_mode.get(winner)
        recovered = bool(segment) and mode in supported
        if recovered:
            del segments[segment]
            for e in members:
                del pending[e]
        unresolved = bool(segment) and not recovered
        if not unresolved and mode is not None:
            anchor[winner[0]][winner[1]] = mode_sample[mode]
        channels = {k for k, _ in members}
        for e in members:
            if unresolved:
                # A shared review window may contain triggers with different reasons.
                status[e] = reason[e] if e in reason else (
                    flags[0] if len(flags) == 1 else "multiple_group_conflicts")
                evidence = status[e]
            else:
                owner[e] = winner
                status[e] = "no_proto" if e in unsupported else "single"
                evidence = "isolated_neo" if e in unsupported else "strong_mode"
                if recovered:
                    evidence = "weak_voltage_path"
                if len(members) > 1:
                    status[e] = "owner" if e == winner else "duplicate"
                    if e[0] == 44:
                        matches[e[1]].update(channels-{44})
            audit[e] += (span, span*1000/fs, " ".join(flags), segment, evidence)
    if apply_waveform_support:
        links = review_second_ring(root, times, contacts, lookup, voltage, noise, fs, limit, search,
                                   confirmed, owner, status, pending, anchor, apply_second_ring)
        if apply_second_ring:
            additions = defaultdict(list)
            for e, mode in links.items():
                additions[mode].append(e)
            for mode, extra in additions.items():
                original = confirmed[mode]
                winner = owner[original[0]]
                members = original + extra
                samples = [int(times[c][i]) for c,i in members]
                span = max(samples)-min(samples)
                channels = {c for c,i in members}
                status[winner] = "owner"
                for e in extra:
                    owner[e], status[e] = winner, "duplicate"
                    del pending[e]
                    # Keep the first-ring candidate list and baseline exclusion for provenance.
                    audit[e] = (audit[e][0], mode, *audit[e][2:-1], "second_ring_supported")
                for e in members:
                    audit[e] = (*audit[e][:2], span, span*1000/fs, *audit[e][4:])
                    if e[0] == 44:
                        matches[e[1]].update(channels-{44})
            segments = defaultdict(list)
            for e, segment in pending.items():
                segments[segment].append(e)
    elif apply_second_ring:
        raise ValueError("Second-ring review requires first-ring waveform support")
    save_segments(root, segments, times, contacts, voltage, fs)
    groups = {c:np.asarray([i for i in range(len(ts)) if (c,i) not in pending and owner[c,i]==(c,i)],dtype=int)
              for c,ts in times.items()}
    return owner, groups, peaks, vpp, status, matches, pending, anchor, noise, audit


def save_segments(root, segments, times, contacts, voltage, fs):
    """Store synchronous voltage once per segment/contact and index by acquisition sample."""
    folder = root/"unresolved_segments"
    folder.mkdir()
    intervals = defaultdict(list)
    for segment, members in segments.items():
        ts = [int(times[c][i]) for c,i in members]
        start = max(0,min(ts)-round(.0005*fs))
        stop = max(ts)+round(.0015*fs)+1
        for ch in sorted({k for c,i in members for k in contacts[c]}):
            intervals[ch].append((segment,start,stop))
    with (folder/"index.csv").open("w",encoding="utf8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["segment_id","channel","first_sample","stop_sample_exclusive","offset_in_channel_file","fs_Hz"])
        for ch, spans in intervals.items():
            trace = voltage(ch)
            offset = 0
            chunks = []
            for segment,start,stop in spans:
                stop = min(stop,len(trace))
                chunks.append(trace[start:stop])
                writer.writerow([segment,ch,start,stop,offset,fs])
                offset += stop-start
            np.save(folder/f"CH{ch}_uV.npy",np.concatenate(chunks),allow_pickle=False)
