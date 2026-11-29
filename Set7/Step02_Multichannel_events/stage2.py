"""Set 7 Step 2: reconstruct multichannel events and save their spatial waveforms."""
from collections import Counter
import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

import proto_events
from association_qc import SPAN_TEST_MS, WEAK_TEST_SIGMA, SUPPORTED_SIGMA, SUPPORTED_SPAN_MS
from event_waveforms import save_event_waveforms
from screen_channels import screen_run
from stage2_alignment import (
    METHODS, PHASES, SINC_HALF, compare_methods, landmarks, process_channel, review_ch64_templates,
    write_csv, fit_event_shifts, interpolated_clips, local_data, shift_ticks,
)
from stage2_report import event_signature_figure, input_figures, publish_step3_input, write_figures


STAGE_DIR = Path(__file__).resolve().parents[1]
SOURCE = STAGE_DIR.parent / "Set7_Stage1" / "Result" / "Step2_Input" / "set7_stage1.npz"
RADIUS_UM = 25.
COINCIDENCE_MS = .25


def check_pca_handoff(handoff, channel, status):
    """Count the rows Step 3 can use and verify their Stage 1 identities."""
    expected = sorted(row for row, value in status.items() if value == "exported")
    expected_ids = np.asarray([f"CH{channel}:{row}" for row in expected], dtype=str)
    with np.load(handoff / f"CH{channel}_pooled.npz", allow_pickle=False) as pool:
        rows = pool["stage1_event_rows"]
        scores = pool["scores"]
        if (scores.shape != (len(expected), 3) or
                not np.array_equal(rows, expected) or
                not np.array_equal(pool["event_id"], expected_ids)):
            raise ValueError(f"CH{channel}: PCA handoff does not match exported owner rows")
        return int(np.isfinite(scores).all(axis=1).sum())


def main(*, apply_second_ring=False):
    root = STAGE_DIR/"Result"/datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    root.mkdir(parents=True)
    handoff = root/"Step3_Input"
    handoff.mkdir()
    (root/"QC_Figures").mkdir()
    with np.load(SOURCE,allow_pickle=False) as data:
        if "connected-channel mean subtraction" not in str(data["processing"].item()).lower():
            raise ValueError("Expected Stage 1 common-mean-subtracted voltage")
        active = data["connected"].ravel().astype(bool)
        channels = data["chanMap"].ravel()[active].astype(int)
        xy = np.column_stack((data["xcoords"].ravel(),data["ycoords"].ravel()))[active].astype(float)
        coords = dict(zip(channels,xy))
        channels = sorted(channels)
        neighbors = {c:[j for j in channels if 0<np.linalg.norm(coords[c]-coords[j])<=RADIUS_UM] for c in channels}
        if any(c not in neighbors[j] for c in channels for j in neighbors[c]):
            raise ValueError("Neighbor geometry must be symmetric")
        contacts = {c:np.array([c,*neighbors[c]]) for c in channels}
        times = {c:data[f"events_CH{c}"]["neo_sample"].astype(np.int64) for c in channels}
        if any(np.any(np.diff(t)<0) for t in times.values()):
            raise ValueError("Stage 1 detections must be time ordered")
        fs,run_id = int(data["fs"].item()),str(data["run_id"].item())
        owner,groups,peaks,strength,association,matches,pending,anchors,noise,audit = proto_events.associate(
            data,times,contacts,coords,fs,root,COINCIDENCE_MS,apply_second_ring=apply_second_ring)
        save_event_waveforms(root, data, owner, pending, anchors, contacts, coords, noise, audit, fs)
        best,refs,comparison = compare_methods(data,channels,contacts,anchors,groups,fs,root)
        settings = dict(stage1_run_id=run_id, source=str(SOURCE), fs=fs, radius_um=RADIUS_UM,
                        coincidence_ms=COINCIDENCE_MS, search_each_side_ms=proto_events.SEARCH_MS,
                        threshold_noise_multiple=proto_events.NOISE_MULTIPLE, sigma_xy_um=proto_events.SIGMA_XY_UM,
                        sigma_time_ms=proto_events.SIGMA_T_MS, merge_distance=proto_events.MERGE_DISTANCE,
                        ownership_mode="NEO-guided voltage-weighted space-time mean shift; strongest absolute peak",
                        grouping_rule="Single stable mode with at most one trigger per contact. "
                            "Use a connected trigger footprint within the strict span or one continuous "
                            "same-polarity voltage component supporting all triggers within the extended span.",
                        strict_group_span_ms=COINCIDENCE_MS,
                        waveform_supported_span_ms=SUPPORTED_SPAN_MS,
                        waveform_support_sigma=SUPPORTED_SIGMA,
                        support_contact_tolerance_samples=int(np.floor(COINCIDENCE_MS*fs/1000)),
                        strong_threshold_source="Swindale & Spacek 2014, doi:10.3389/fnsys.2014.00006",
                        weak_support_source="Adapted from Rossant et al. 2016, doi:10.1038/nn.4268; "
                            "the extended span and weak threshold are project settings.",
                        association_audit_version=3, second_ring_applied=apply_second_ring,
                        strict_group_span_samples=int(np.floor(COINCIDENCE_MS*fs/1000)),
                        sensitivity_group_span_ms=sorted({COINCIDENCE_MS, *SPAN_TEST_MS}),
                        sensitivity_weak_bridge_sigma=WEAK_TEST_SIGMA,
                        sensitivity_scope="Diagnostic only; fixed modes, NEO triggers and candidate membership. "
                            "Test one same-polarity weak-voltage component anchored to the unique strong mode.",
                        event_reference="Voltage-weighted mode time; NEO time for isolated unsupported detections",
                        unresolved_segments=len(set(pending.values())), unresolved_detections=len(pending),
                        contact_weight="clip((peak absolute aligned voltage / channel noise - 2) / 2, 0, 1); descriptive only",
                        geometric_pairs=sum(map(len,neighbors.values()))//2, methods=METHODS,
                        selected_method=METHODS[best], selection="Mean within-channel rank of held-out median RMS",
                        template_center="Absolute second difference, summed over selected contacts",
                        interpolation_phases=PHASES, sinc_half_samples=SINC_HALF, fit_limit_ms=.2)
        (root/"run_parameters.json").write_text(json.dumps(settings,indent=2),encoding="utf8")
        input_figures(root,data,channels,coords,contacts,times,owner,fs,best,landmarks,RADIUS_UM,
                      proto_matches=matches,second_ring_applied=apply_second_ring)
        summary,states = [],{}
        finite_pca = {}
        for c in channels:
            status,qc = process_channel(data,c,contacts[c],np.array([coords[j] for j in contacts[c]]),
                                        times[c],groups[c],refs[c][best],METHODS[best],fs,run_id,root,handoff,
                                        anchor_samples=anchors[c],noise_uV=np.array([noise[k] for k in contacts[c]]))
            states.update({(c,row):v for row,v in status.items()})
            summary.append(qc)
            finite_pca[c] = check_pca_handoff(handoff, c, status)
            if c==64:
                review_ch64_templates(root,handoff,fs)
    link_targets = {c: Counter() for c in channels}
    unresolved_counts = Counter(c for c, _ in pending)
    def attribution_rows():
        for c in channels:
            for i,t in enumerate(times[c]):
                e = c,i
                if e in pending:
                    result = ("","","","unresolved","excluded_from_pca")
                else:
                    k,j = owner[e]
                    if e != (k, j):
                        link_targets[c][k] += 1
                    result = (k,j,f"CH{k}:{j}","owner" if e==(k,j) else "linked",states[k,j])
                yield (run_id,c,i,t,strength[c][i],*result,peaks[c][i],association[e],pending.get(e,""),*audit[e])
    write_csv(root/"event_attribution.csv",["stage1_run_id","channel","stage1_event_row","neo_sample",
              "local_vpp_uV","owner_ch","owner_row","event_id","role","owner_status","peak_abs_uV","association","segment_id",
              *proto_events.AUDIT_FIELDS],
              attribution_rows())
    channel_rows = []
    for qc in summary:
        c, detected, representatives, missing, edge, exported = qc[:6]
        targets = link_targets[c]
        linked = sum(targets.values())
        if representatives + linked + unresolved_counts[c] != detected or missing + edge + exported != representatives:
            raise ValueError(f"CH{c}: detection or alignment counts do not balance")
        # Resolve ties by channel number so repeated reports agree.
        top = min(targets, key=lambda k: (-targets[k], k)) if targets else None
        channel_rows.append((*qc, finite_pca[c], linked, unresolved_counts[c], top,
                             targets[top] if top is not None else 0))
    write_csv(root/"array_channel_summary.csv",
              ["channel","neo_detections","event_groups","no_landmark","edge_exclusions","exported",
               "fit_limit_hits","median_before_uV","median_after_uV","finite_pca_events",
               "linked_detections","unresolved_detections","top_link_owner_ch","top_link_owner_count"],
              channel_rows)
    write_figures(root,handoff,channels,summary,comparison,METHODS,best,proto=True)
    event_signature_figure(root)
    screen_run(root)
    total = sum(map(len,times.values()))
    representatives = len(states)
    linked = sum(sum(targets.values()) for targets in link_targets.values())
    if representatives + linked + len(pending) != total:
        raise ValueError("Incomplete detection attribution or representative count")
    evidence = Counter(audit[e][-1] for e in states)
    report = dict(stage1_neo_detections=total, reconstructed_events=representatives,
                  linked_detections=linked, unresolved_detections=len(pending),
                  exported_representatives=sum(int(qc[5]) for qc in summary),
                  finite_pca_events=sum(finite_pca.values()),
                  unresolved_fraction_of_neo=len(pending)/total if total else None,
                  unresolved_by_reason=dict(Counter(association[e] for e in pending)),
                  second_ring_linked_detections=sum(info[-1] == "second_ring_supported" for info in audit.values()),
                  events_by_evidence=dict(evidence), alignment_status=dict(Counter(states.values())))
    (root/"run_summary.json").write_text(json.dumps(report,indent=2), encoding="utf8")
    publish_step3_input(handoff,root.parent)
    (root/"auto_complete.txt").write_text("Step3_Input published\n",encoding="utf8")
    print(f"{report['finite_pca_events']:,} of {report['exported_representatives']:,} exported events "
          f"have three finite PC scores. Results: {root}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply-second-ring", action="store_true",
                        help="Apply supported second-ring links to this run and its Step 3 handoff. "
                             "By default only the proposed links are written to second_ring_review.csv.")
    main(apply_second_ring=parser.parse_args().apply_second_ring)
