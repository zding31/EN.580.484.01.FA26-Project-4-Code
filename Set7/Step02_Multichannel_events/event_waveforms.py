"""Save a synchronous multichannel signature for each reconstructed Step 2 event."""
from collections import defaultdict
import csv

import numpy as np


def save_event_waveforms(root, data, owner, pending, anchors, contacts, coords, noise, audit, fs):
    folder = root / "Event_Waveforms"
    folder.mkdir()
    offsets = np.arange(-round(.0005*fs), round(.0015*fs)+1)
    footprints = defaultdict(lambda: defaultdict(list))
    for detection, (ch, row) in owner.items():
        if detection not in pending:
            footprints[ch][row].append(detection[0])

    with (folder/"events.csv").open("w", newline="", encoding="utf8") as stream:
        index = csv.writer(stream)
        index.writerow(["event_id", "owner_ch", "owner_row", "anchor_sample", "n_neo",
                        "n_waveform_contacts", "decision_evidence", "npz_event_row"])
        for ch in sorted(contacts):
            events = footprints[ch]
            rows = np.array(sorted(events), dtype=np.int64)
            samples = anchors[ch][rows]
            ids = np.array([f"CH{ch}:{r}" for r in rows], dtype=str)
            # Include every triggering electrode even if it lies beyond the owner's first ring.
            contact_lists = [sorted(set(contacts[ch]).union(events[r])) for r in rows]
            counts = np.array([len(cs) for cs in contact_lists], dtype=np.int64)
            indptr = np.r_[0, counts.cumsum()]
            channels = np.array([c for cs in contact_lists for c in cs], dtype=np.int32)
            centers = np.repeat(samples, counts)
            waves = np.full((len(channels), len(offsets)), np.nan, dtype=np.float32)
            for c in np.unique(channels):
                trace = data[f"filtered_uV_CH{c}"]
                dest = np.flatnonzero(channels == c)
                ix = centers[dest, None] + offsets
                valid = (ix >= 0) & (ix < len(trace))
                waves[dest] = np.where(valid, trace[np.clip(ix, 0, len(trace)-1)], np.nan)
            geometry = np.array([coords[c] for c in channels], dtype=float).reshape(-1, 2)
            np.savez(folder/f"CH{ch}.npz", event_id=ids, owner_stage1_row=rows, anchor_sample=samples,
                     fs=fs, offsets_samples=offsets, contact_indptr=indptr, channel=channels,
                     coordinates_um=geometry, noise_uV=np.array([noise[c] for c in channels]),
                     waveforms_uV=waves)
            index.writerows((ids[j], ch, r, samples[j], len(events[r]), counts[j], audit[ch, r][-1], j)
                            for j, r in enumerate(rows))
