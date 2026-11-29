"""Check unsupported triggers against fixed reconstructed modes two graph edges away."""
import csv
from collections import Counter, defaultdict

import numpy as np

from association_qc import ModeGroup, SUPPORTED_SPAN_MS, measure_weak_bridges


def review_second_ring(root, times, contacts, lookup, voltage, noise, fs, near, search,
                       confirmed, owner, status, pending, anchors, apply):
    # Freeze the eligible targets before review: a newly linked trigger cannot
    # become a new center or extend the search by another ring.
    targets = {m: owner[hits[0]] for m, hits in confirmed.items() if hits[0] not in pending}
    outer = {c: set().union(*(contacts[k] for k in contacts[c])) - set(contacts[c]) for c in contacts}
    proposals = defaultdict(list)
    rows = {}
    required = defaultdict(list)
    extrema = {}
    span_limit = int(np.floor(SUPPORTED_SPAN_MS * fs / 1000))
    for e in pending:
        if status[e] != "no_proto_with_neighbor":
            continue
        c, i = e
        t = int(times[c][i])
        hits = []
        for k in sorted(outer[c]):
            arr = lookup[k]
            lo, hi = arr[:, 0].searchsorted([t-search, t+search+1])
            hits.extend((k, int(sample), int(m), bool(ok)) for sample, m, ok in arr[lo:hi])
        modes = sorted({m for _, _, m, _ in hits})
        row = dict(channel=c, stage1_event_row=i, neo_sample=t, original_segment_id=pending[e],
                   mode_ids=" ".join(map(str, modes)), target_event_id="", outcome="no_center",
                   outer_extrema=" ".join(f"{k}@{s}" for k,s,_,_ in hits), applied=False)
        rows[e] = row
        if not hits:
            continue
        if len(modes) != 1 or not all(ok for _, _, _, ok in hits):
            row["outcome"] = "multiple_or_unstable"
            continue
        mode = modes[0]
        if mode not in targets:
            row["outcome"] = "target_unresolved"
            continue
        k, j = targets[mode]
        row["target_event_id"] = f"CH{k}:{j}"
        members = confirmed[mode]
        ts = [int(times[a][b]) for a,b in members] + [t]
        if any(a == c for a,_ in members):
            row["outcome"] = "contact_already_present"
        elif max(ts)-min(ts) > span_limit or abs(t-int(anchors[k][j])) > span_limit:
            row["outcome"] = "outside_event_window"
        else:
            proposals[mode].append(e)
            extrema[e] = {(a,s) for a,s,_,_ in hits}
    groups, tested = [], {}
    for mode, candidates in proposals.items():
        counts = Counter(c for c,_ in candidates)
        unique = []
        for e in candidates:
            if counts[e[0]] > 1:
                rows[e]["outcome"] = "competing_same_contact"
            else:
                unique.append(e)
        if not unique:
            continue
        members = confirmed[mode] + unique
        ts = [int(times[c][i]) for c,i in members]
        span = max(ts)-min(ts)
        if span > span_limit:
            for e in unique:
                rows[e]["outcome"] = "joint_span_conflict"
            continue
        # Original members and every proposed addition must touch the very
        # same component, including an outer extremum witnessed by each trigger.
        groups.append(ModeGroup(mode, members, span, False, False))
        tested[mode] = unique
        required[mode] = [extrema[e] for e in unique]
    measure_weak_bridges(groups, times, contacts, lookup, voltage, noise, near, search,
                         span_limit, required_extrema=required)
    links = {}
    for group in groups:
        passed = group.waveform_supported(fs)
        for e in tested[group.mode]:
            rows[e]["outcome"] = "second_ring_supported" if passed else "no_common_voltage_path"
            rows[e]["applied"] = passed and apply
            if passed:
                links[e] = group.mode
    with (root/"second_ring_review.csv").open("w", newline="", encoding="utf8") as stream:
        fields = ["channel","stage1_event_row","neo_sample","original_segment_id","mode_ids",
                  "target_event_id","outcome","outer_extrema","applied"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
    return links
