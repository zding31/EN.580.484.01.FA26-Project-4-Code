"""Compare local candidates using their original templates and a shared PCA."""
import csv
from dataclasses import dataclass
from itertools import combinations
from collections import Counter, defaultdict
import json

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Candidate:
    name: str
    ids: np.ndarray
    samples: np.ndarray
    footprint: np.ndarray
    peak: int
    offsets: np.ndarray


def read_candidates(folder):
    leaves = folder / "recursive"
    with (leaves / "event_assignments.csv").open(newline="") as stream:
        nodes = {row["local_candidate_id"]: int(row["last_node"]) for row in csv.DictReader(stream)
                 if row["status"] == "local_candidate"}
    candidates = []
    for name, node in sorted(nodes.items()):
        with np.load(leaves / f"node_{node:03d}" / "node_features.npz") as data:
            peak_index = np.ptp(data["template_uV"], axis=1).argmax()
            candidates.append(Candidate(name, data["event_id"], data["aligned_sample"],
                                        data["feature_contacts"], int(data["channels"][peak_index]),
                                        data["offsets_samples"]))
    return candidates


def compare_pair(a, b, local, fs, stage2, refit, out):
    contacts = np.union1d(a.footprint, b.footprint)
    offsets = a.offsets
    if not np.array_equal(offsets, b.offsets):
        raise ValueError("The two pools have different waveform windows.")
    templates = []
    for unit in (a, b):
        ticks = np.rint(unit.samples * stage2.PHASES).astype(np.int64)
        clips = stage2.interpolated_clips(local, contacts, ticks, offsets)
        templates.append(clips.mean(axis=0, dtype=float))
    time = offsets * 1000 / fs
    core = (time >= -.4) & (time <= .6)
    q = np.sqrt(np.mean((templates[0][:, core] - templates[1][:, core]) ** 2))

    ids = np.concatenate((a.ids, b.ids))
    samples = np.concatenate((a.samples, b.samples))
    rows, fitted = refit(local, contacts, fs, offsets, np.arange(len(ids)), samples)
    first = rows < len(a.ids)
    counts = [int(first.sum()), int((~first).sum())]
    overlap = np.nan
    if min(counts) >= 2:
        pcs = fitted[0][:, :2]
        smaller = first if counts[0] <= counts[1] else ~first
        small_rows = np.flatnonzero(smaller)
        # Fractional voting avoids an arbitrary label choice for co-located
        # waveforms (especially duplicate detections from two owner pools).
        tree = cKDTree(pcs)
        distances, neighbors = tree.query(pcs[small_rows], k=2)
        nearest = np.where(neighbors[:, 0] == small_rows, neighbors[:, 1], neighbors[:, 0])
        same = smaller[nearest].astype(float)
        for j, row in enumerate(small_rows):
            tied = np.asarray(tree.query_ball_point(pcs[row], np.nextafter(distances[j, 1], np.inf)))
            tied = tied[tied != row]
            if len(tied) > 1:
                same[j] = smaller[tied].mean()
        same_fraction = same.mean()
        overlap = (1 - same_fraction) / (1 - smaller.mean())
    shared = len(np.intersect1d(a.footprint, b.footprint))
    spatially_distinct = 2 * shared < min(len(a.footprint), len(b.footprint))
    if spatially_distinct or q > 25:
        decision = "distinct"
    elif counts != [len(a.ids), len(b.ids)] or not np.isfinite(overlap):
        decision = "insufficient_data"
    elif overlap < .05:
        decision = "distinct"
    elif q < 5 and overlap > .9:
        decision = "merge_candidate"
    elif .05 <= overlap < .15:
        decision = "test_reassignment"
    else:
        decision = "ambiguous"

    pair = f"{a.name}__{b.name}"
    plot_scores = fitted[0] if fitted is not None else np.empty((0, 3))
    np.savez_compressed(out / f"{pair}.npz", event_id=ids[rows], from_first=first,
                        aligned_sample=samples[rows], common_scores=plot_scores[:, :2],
                        scan_scores=plot_scores, channels=contacts, offsets_samples=offsets,
                        fs=fs, template_a_uV=templates[0], template_b_uV=templates[1])
    return (a.name, b.name, len(a.ids), len(b.ids), *counts, shared, q, overlap, decision)


def combine_coincident(ids, samples, aliases, phases):
    """Collapse identical common-fit ticks only across different owner pools."""
    times = np.rint(samples * phases).astype(np.int64)
    slots = defaultdict(list)
    keep = []
    updates = {}
    for idx, (ident, tick) in enumerate(zip(ids, times)):
        sources = aliases[ident]
        owners = {src.split(":")[0] for src in sources}
        for representative, used in slots[tick]:
            if used.isdisjoint(owners):
                used.update(owners)
                updates[representative].extend(sources)
                break
        else:
            keep.append(idx)
            slots[tick].append((ident, owners))
            updates[ident] = list(sources)
    return np.asarray(keep, dtype=int), updates


def finalize_array(root, folders, stage2, refit, scan, full_density, minimum, manual_inputs=None,
                   *, preserve_event_ids=False):
    review = root / "pair_review"
    final = root / "Step4_Input"
    review.mkdir()
    final.mkdir()
    source_info, unassigned, active = manual_inputs if manual_inputs is not None else ({}, {}, {})
    for channel, folder in (folders.items() if manual_inputs is None else ()):
        with (folder / "recursive" / "event_assignments.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                ident = row["event_id"]
                if ident in source_info:
                    raise ValueError(f"Non-unique source event: {ident}")
                source_info[ident] = (channel, row["local_candidate_id"])
                if row["status"] != "local_candidate":
                    unassigned[ident] = row["status"]
        for unit in read_candidates(folder):
            active[unit.name] = unit
    aliases = {ident: [ident] for unit in active.values() for ident in unit.ids}
    stage2.write_csv(review / "candidates.csv", ["candidate","events","peak_channel","footprint"],
                     ((u.name,len(u.ids),u.peak," ".join(map(str,u.footprint))) for u in active.values()))
    # Pairwise fits need only a few voltage traces at once. Evict old traces
    # so the full continuous recording need not fit in RAM.
    from functools import lru_cache
    class VoltageTraces:
        @lru_cache(maxsize=12)
        def __getitem__(self, key):
            with np.load(stage2.SOURCE, allow_pickle=False) as raw:
                return raw[key]
    local = VoltageTraces()
    with np.load(stage2.SOURCE, allow_pickle=False) as source:
        fs = float(source["fs"].item())
        run_id = str(source["run_id"].item())
        connected = source["connected"].ravel().astype(bool)
        channel_map = source["chanMap"].ravel()[connected]
        geometry = dict(zip(map(int,channel_map), np.column_stack(
            (source["xcoords"].ravel()[connected],source["ycoords"].ravel()[connected]))))
    n_samples = len(local[f"filtered_uV_CH{next(iter(folders))}"])
    evaluated, actions, handled = {}, [], set()
    # Never accept the same two-way partition twice (including a label swap).
    partitions = set()

    def partition(groups):
        return frozenset(frozenset(src for ident in group for src in aliases[ident]) for group in groups)

    while True:
        current = []
        for a_name, b_name in combinations(sorted(active), 2):
            key = (a_name, b_name)
            a, b = active[a_name], active[b_name]
            if key not in evaluated:
                shared = len(np.intersect1d(a.footprint, b.footprint))
                if 2 * shared < min(len(a.footprint), len(b.footprint)):
                    evaluated[key] = (*key, len(a.ids), len(b.ids), 0, 0, shared,
                                      np.nan, np.nan, "distinct_spatial")
                else:
                    evaluated[key] = compare_pair(a, b, local, fs, stage2, refit, review)
            current.append(key)
        pending = [k for k in current if k not in handled and
                   evaluated[k][-1] in ("merge_candidate", "test_reassignment")]
        if not pending:
            break
        # Paper order: resolve strong matches first; all affected pairs are
        # evaluated again under new candidate IDs after each accepted change.
        key = min(pending, key=lambda k: (evaluated[k][-1] != "merge_candidate", evaluated[k][-3], k))
        handled.add(key)
        a, b = (active[k] for k in key)
        pair = "__".join(key)
        action = evaluated[key][-1]
        if manual_inputs is not None:
            # A merge may link sightings in separate owner pools, but must never
            # join two confirmed clusters of the same owner, even transitively.
            owners_a = {source_info[s][0] for ident in a.ids for s in aliases[ident]}
            owners_b = {source_info[s][0] for ident in b.ids for s in aliases[ident]}
            if owners_a & owners_b or action == "test_reassignment":
                actions.append((*key, "ambiguous_manual_partition", "", 0))
                continue
        with np.load(review / f"{pair}.npz") as z:
            ids, samples, pcs = z["event_id"], z["aligned_sample"], z["scan_scores"]
        if len(ids) != len(a.ids) + len(b.ids):
            actions.append((*key, "ambiguous_incomplete_common_fit", "", 0))
            continue
        contacts = np.union1d(a.footprint, b.footprint)
        dropped = np.array([], dtype=int)
        updates = {}
        if action == "merge_candidate":
            # Current Step 2 gives each reconstructed event one globally unique ID.
            # Template refitting can align independent events to the very same tick.
            if preserve_event_ids:
                keep = np.arange(len(ids))
            else:
                keep, updates = combine_coincident(ids, samples, aliases, stage2.PHASES)
            groups = [keep]
        else:
            directory = review / f"{pair}_reassignment"
            directory.mkdir()
            stride = 1 if full_density else len(ids) // 5000 + 1
            labels, _, selected, _, _ = scan(pcs, ids, directory, stride, full_density, pair,
                                             require_two_groups=True)
            if selected is None:
                actions.append((*key, "ambiguous_no_stable_split", "", 0))
                continue
            small = np.bincount(labels)[labels] < minimum
            groups = [np.flatnonzero(labels == selected), np.flatnonzero((labels != selected) & ~small)]
            if min(map(len, groups)) < minimum:
                actions.append((*key, "ambiguous_no_two_sized_branches", "", 0))
                continue
            dropped = np.flatnonzero(small)
            partitions.add(partition([a.ids, b.ids]))
            new_partition = partition([ids[g] for g in groups])
            if new_partition in partitions:
                actions.append((*key, "ambiguous_unchanged_or_repeated_split", "", 0))
                continue
        replacements = []
        for group in groups:
            retained, fitted = refit(local, contacts, fs, a.offsets, group, samples)
            if len(retained) != len(group):
                break
            _, template, footprint = fitted
            peak = int(contacts[np.ptp(template, axis=1).argmax()])
            name = f"R{len(actions)+1:04d}_{len(replacements)+1}"
            replacements.append(Candidate(name, ids[group], samples[group], footprint, peak, a.offsets))
        if len(replacements) != len(groups):
            actions.append((*key, "ambiguous_refit_edge", "", 0))
            continue
        if action == "test_reassignment":
            partitions.add(new_partition)
        aliases.update(updates)
        for idx in dropped:
            for ident in aliases[ids[idx]]:
                unassigned[ident] = "small_after_reassignment"
        for name in key:
            del active[name]
        for unit in replacements:
            active[unit.name] = unit
        actions.append((*key, "merged" if action == "merge_candidate" else "reassigned",
                        " ".join(u.name for u in replacements), len(ids)-sum(map(len,groups))))

    headers = ["candidate_a","candidate_b","n_a","n_b","n_common_fit_a","n_common_fit_b",
               "shared_contacts","template_rms_uV","overlap_index","review_decision"]
    stage2.write_csv(review / "pair_decisions.csv", headers, evaluated.values())
    stage2.write_csv(review / "actions.csv", ["a","b","action","new_candidates","collapsed_or_rejected"],
                     actions)
    unresolved = set()
    final_pairs = []
    for k in current:
        record = evaluated[k]
        result = record[-1]
        if result in ("merge_candidate","test_reassignment"):
            result = next(row[2] for row in reversed(actions) if row[:2] == k)
        if result not in ("distinct","distinct_spatial"):
            unresolved.update(k)
        final_pairs.append((*record[:-1], result))
    stage2.write_csv(review / "final_pairs.csv", headers, final_pairs)
    totals = export_units(final, active, unresolved, source_info, unassigned, aliases, local, fs,
                         stage2, geometry, preserve_event_ids)
    (final / "scope.json").write_text(json.dumps(dict(dataset="Set7", stage1_run_id=run_id, compared_pools=sorted(folders),
        recording_samples=n_samples, recording_duration_s=n_samples/fs,
        sampling_rate_Hz=fs, merge_deduplication=("preserve distinct Step 2 event IDs and report zero ISIs"
           if preserve_event_ids else "equal tenth-sample across disjoint owner pools at merge and final export"),
        final_status_scope="all connected Set 7 channels", **totals), indent=2), encoding="utf8")


def export_units(folder, active, unresolved, info, unassigned, aliases, local, fs, stage2, geometry,
                 preserve_event_ids=False):
    mapping = {src: ("", "", "", why) for src, why in unassigned.items()}
    spikes, summaries = [], []
    for index, (name, unit) in enumerate(sorted(active.items()), 1):
        uid = f"Set7_U{index:04d}"
        # Reassignment and the final template fit can introduce new equal ticks.
        if preserve_event_ids:
            keep, sources_by_id = np.arange(len(unit.ids)), aliases
        else:
            keep, sources_by_id = combine_coincident(unit.ids, unit.samples, aliases, stage2.PHASES)
        order = keep[np.argsort(unit.samples[keep], kind="stable")]
        n_sources = 0
        origins = set()
        for number, i in enumerate(order, 1):
            sources = sources_by_id[unit.ids[i]]
            spike_id = f"{uid}_{number:06d}"
            for src in sources:
                if src in mapping:
                    raise ValueError(f"Duplicate final assignment of {src}")
                mapping[src] = (uid, spike_id, name, "assigned")
                origins.add(info[src][1])
            n_sources += len(sources)
            spikes.append((uid,spike_id,unit.samples[i],unit.samples[i]/fs,len(sources)))
        status = "ambiguous" if name in unresolved else "distinct_within_scope"
        samples = unit.samples[order]
        ticks = np.rint(samples * stage2.PHASES).astype(np.int64)
        wave = stage2.interpolated_clips(local,unit.footprint,ticks,unit.offsets)
        mean = wave.mean(axis=0)
        peak = int(unit.footprint[np.ptp(mean,axis=1).argmax()])
        summaries.append((uid,name,len(order),n_sources,n_sources-len(order),peak,status,
                          " ".join(sorted(origins)),len(unit.ids)-len(order),int(np.sum(np.diff(ticks)==0))))
        np.savez_compressed(folder / f"{uid}.npz", samples=samples, time_s=samples/fs,
                            channels=unit.footprint, coordinates_um=[geometry[c] for c in unit.footprint],
                            offsets_samples=unit.offsets, template_uV=mean, waveforms_uV=wave,
                            representative_event_id=unit.ids[order], fs=fs)
    if set(mapping) != set(info):
        raise ValueError("Final source ledger does not match the input event IDs")
    if preserve_event_ids and len(spikes) != len(info) - len(unassigned):
        raise ValueError("Each assigned reconstructed event must map to exactly one exported spike")
    stage2.write_csv(folder / "candidate_units.csv", ["unit_id","final_candidate","spikes","source_events",
                     "duplicate_records_collapsed","peak_channel","status","origin_clusters","collapsed_at_export","remaining_zero_isi"], summaries)
    stage2.write_csv(folder / "spike_trains.csv", ["unit_id","spike_id","aligned_sample","time_s",
                     "source_count"], spikes)
    stage2.write_csv(folder / "source_events.csv", ["source_event","owner_channel","local_candidate",
                     "unit_id","spike_id","final_candidate","status"],
                     ((src,*meta,*mapping[src]) for src,meta in info.items()))
    return dict(input_source_events=len(info), assigned_source_events=len(info)-len(unassigned),
                unassigned_by_reason=dict(Counter(unassigned.values())), candidate_units=len(active),
                distinct_within_scope=len(active)-len(unresolved), ambiguous_candidates=len(unresolved),
                exported_spikes=len(spikes))


