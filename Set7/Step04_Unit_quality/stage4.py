"""Audit the isolation of final Set 7 candidates using Swindale & Spacek and Hill et al."""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from duplicate_review import calculate as calculate_duplicate_review, match_indices


STAGE = Path(__file__).resolve().parents[1]
STAGE3_RESULTS = STAGE.parent / "Set7_Stage3" / "Result"
DISTINCT = {"distinct", "distinct_spatial"}
# Project screening settings only. Passing flags a unit for confirmation.
SCREEN = dict(min_median_event_correlation=0.8,
              min_epoch_template_correlation=0.8, min_epoch_events=10,
              min_relative_peak_for_tie=0.90, min_epoch_amplitude_ratio=0.50,
              min_epoch_footprint_cosine=0.90)
# Swindale & Spacek (2014), pairwise distinctness and upstream action bands.
PAIR = dict(distinct_rms_uV=25.0, distinct_overlap=0.05, merge_rms_uV=5.0,
            merge_overlap=0.9, reassignment_overlap=0.15)


def read_table(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def correlations(waves, reference):
    """Pearson correlation across all contact/time values of each waveform."""
    flat = waves.reshape(len(waves), -1).astype(float)
    flat -= flat.mean(axis=1, keepdims=True)
    ref = reference.ravel().astype(float)
    ref -= ref.mean()
    norms = np.linalg.norm(flat, axis=1) * np.linalg.norm(ref)
    return np.divide(flat @ ref, norms, out=np.full(len(flat), np.nan), where=norms > 0)


def pair_metrics(run, units):
    by_name = {u["final_candidate"]: u["unit_id"] for u in units}
    pairs = read_table(run / "pair_review" / "final_pairs.csv")
    seen = set()
    for pair in pairs:
        a, b = pair["candidate_a"], pair["candidate_b"]
        key = tuple(sorted((a, b)))
        if key in seen or a == b:
            raise ValueError(f"Repeated or invalid pair: {key}")
        seen.add(key)
        ua, ub = by_name[a], by_name[b]
        pair.update(unit_a=ua, unit_b=ub, unresolved=pair["review_decision"] not in DISTINCT)
        pair["requires_pair_review"] = pair["unresolved"]
        # These scores and templates belong to the Stage 3 common fit, before
        # final export deduplication. Preserve the original group membership.
        archive = run / "pair_review" / f"{a}__{b}.npz"
        pair["stage3_common_fit_npz"] = ""
        if pair["review_decision"] != "distinct_spatial":
            if not archive.is_file():
                raise FileNotFoundError(archive)
            pair["stage3_common_fit_npz"] = archive.relative_to(run).as_posix()
    if seen != set(combinations(sorted(by_name), 2)):
        raise ValueError("Pair table does not cover all final candidates.")
    return pairs


def refractory_evidence(gaps, fs, n, duration, refractory_ms, censor_ms):
    """Observed adjacent intervals and optional Hill et al. (2011) model, Eq. 1."""
    # In tenth-sample ticks, gap * 100 / fs is the interval in milliseconds.
    count = int(np.count_nonzero(gaps * 100 < refractory_ms * fs))
    fraction = count / gaps.size if gaps.size else np.nan
    estimate = np.nan
    if not gaps.size:
        status = "insufficient_intervals"
    elif censor_ms is None:
        status = "censor_window_unspecified"
    elif np.any(gaps == 0) or np.any(gaps * 100 < censor_ms * fs):
        status = "timestamps_conflict_with_model"
    else:
        window_s = (refractory_ms - censor_ms) / 1000
        term = count * duration / (2 * window_s * n**2)
        if term > 0.25:
            status = "no_real_solution"
        else:
            # Smaller root of f*(1-f) = term. Stable near zero.
            estimate = 2 * term / (1 + np.sqrt(1 - 4 * term))
            status = "model_estimate"
    return dict(refractory_ms=refractory_ms, refractory_count=count,
                refractory_fraction=fraction, hill_censor_ms=censor_ms,
                hill_false_positive_fraction=estimate, hill_model_status=status)


def measure_unit(unit, source, destination, scope, refractory_ms, censor_ms):
    uid = unit["unit_id"]
    with np.load(source / f"{uid}.npz", allow_pickle=False) as z:
        wave = z["waveforms_uV"]
        time = z["time_s"]
        samples = z["samples"]
        channels = z["channels"]
        xy = z["coordinates_um"]
        template = z["template_uV"]
        offsets = z["offsets_samples"]
        event_ids = z["representative_event_id"]
        fs = float(z["fs"].item())
    n = len(time)
    duration = scope["recording_duration_s"]
    if (n != int(unit["spikes"]) or n < 1 or fs != scope["sampling_rate_Hz"]
            or wave.shape != (n, len(channels), len(offsets))
            or template.shape != wave.shape[1:] or xy.shape != (len(channels), 2)
            or samples.shape != (n,) or event_ids.shape != (n,) or len(np.unique(event_ids)) != n
            or not np.isfinite(wave).all()
            or not np.allclose(time, samples / fs, rtol=0, atol=1e-10)
            or np.any(np.diff(samples) < 0) or time[0] < 0 or time[-1] >= duration):
        raise ValueError(f"Inconsistent Stage 3 waveform or timestamp export for {uid}")
    # Stage 3 stores aligned times on a tenth-sample grid. Integer comparisons
    # keep intervals of exactly 1 or 2 ms out of the strict '<' counts.
    ticks = np.rint(samples * 10).astype(np.int64)
    if not np.allclose(ticks, samples * 10, rtol=0, atol=1e-5):
        raise ValueError(f"Unexpected alignment grid for {uid}")
    gaps = np.diff(ticks)
    isi_ms = gaps * (100.0 / fs)
    zero = int(np.count_nonzero(gaps == 0))
    if zero != int(unit["remaining_zero_isi"]):
        raise ValueError(f"Zero-ISI count differs from Stage 3 for {uid}")
    short1 = int(np.count_nonzero(gaps * 100 < fs))
    short2 = int(np.count_nonzero(gaps * 100 < 2 * fs))
    frac2 = short2 / gaps.size if gaps.size else np.nan
    refractory = refractory_evidence(gaps, fs, n, duration, refractory_ms, censor_ms)

    band = np.percentile(wave, [10, 50, 90], axis=0)
    footprint = np.ptp(template, axis=1)
    peak = int(footprint.argmax())
    if channels[peak] != int(unit["peak_channel"]):
        raise ValueError(f"Peak contact differs from Stage 3 for {uid}")
    event_ptp = np.ptp(wave[:, peak, :], axis=1)
    event_corr = correlations(wave, band[1])
    finite = event_corr[np.isfinite(event_corr)]
    median_corr = float(np.median(finite)) if finite.size else np.nan

    # Equal recording-time thirds, including silence. Empty epochs remain NaN.
    edges = np.linspace(0, duration, 4)
    epochs = np.searchsorted(edges[1:-1], time, side="right")
    counts = np.bincount(epochs, minlength=3)
    epoch_templates = np.full((3, *template.shape), np.nan)
    epoch_ptp = np.full(3, np.nan)
    epoch_peak = np.full(3, -1, dtype=int)
    for i in np.flatnonzero(counts):
        mask = epochs == i
        epoch_templates[i] = wave[mask].mean(axis=0, dtype=float)
        epoch_peak[i] = channels[np.ptp(epoch_templates[i], axis=1).argmax()]
        epoch_ptp[i] = np.median(event_ptp[mask])
    # Require support in both epochs before interpreting a stability estimate.
    epoch_corr = np.full(3, np.nan)
    epoch_footprints = np.ptp(epoch_templates, axis=2)
    footprint_cosines = np.full(3, np.nan)
    for k, (i, j) in enumerate(combinations(range(3), 2)):
        if min(counts[i], counts[j]) >= SCREEN["min_epoch_events"]:
            epoch_corr[k] = correlations(epoch_templates[i:i+1], epoch_templates[j])[0]
            a, b = epoch_footprints[[i, j]]
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if len(channels) > 1 and norm > 0:
                footprint_cosines[k] = np.clip(a @ b / norm, 0, 1)
    min_epoch_corr = float(epoch_corr.min()) if np.isfinite(epoch_corr).all() else np.nan
    supported = counts.min() >= SCREEN["min_epoch_events"]
    amp_ratio = float(epoch_ptp.min() / epoch_ptp.max()) if supported and epoch_ptp.max() > 0 else np.nan
    footprint_cosine = float(footprint_cosines.min()) if np.isfinite(footprint_cosines).all() else np.nan
    epoch_rates = counts / np.diff(edges)
    np.savez_compressed(destination / f"{uid}.npz", channels=channels, coordinates_um=xy,
                        offsets_ms=offsets * 1000 / fs, time_s=time, isi_ms=isi_ms,
                        representative_event_id=event_ids,
                        aligned_ticks=ticks, refractory_ms=refractory_ms,
                        waveform_residual_sd_uV=wave.std(axis=0, ddof=1, dtype=float)
                        if n > 1 else np.full_like(template, np.nan, dtype=float),
                        waveform_percentiles=[10, 50, 90], waveform_quantiles_uV=band,
                        template_uV=template, footprint_ptp_uV=footprint,
                        event_peak_channel_ptp_uV=event_ptp, event_template_correlation=event_corr,
                        epoch_edges_s=edges, epoch_counts=counts, epoch_templates_uV=epoch_templates,
                        epoch_peak_channels=epoch_peak, epoch_median_peak_channel_ptp_uV=epoch_ptp,
                        epoch_correlation_01_02_12=epoch_corr, epoch_rates_Hz=epoch_rates,
                        epoch_footprint_ptp_uV=epoch_footprints, footprint_cosine_01_02_12=footprint_cosines)

    flags = []
    if zero:
        flags.append("zero_lag_events")
    if not gaps.size:
        flags.append("undefined_isi")
    elif refractory["refractory_count"] > zero:
        flags.append("positive_refractory_violation")
    if len(finite) != n or median_corr < SCREEN["min_median_event_correlation"]:
        flags.append("variable_or_undefined_waveform")
    if not np.isfinite(min_epoch_corr):
        flags.append("insufficient_epoch_evidence")
    elif min_epoch_corr < SCREEN["min_epoch_template_correlation"]:
        flags.append("epoch_template_change")
    notes = []
    if supported and (not np.isfinite(amp_ratio) or amp_ratio < SCREEN["min_epoch_amplitude_ratio"]):
        flags.append("epoch_amplitude_change")
    if supported and len(channels) > 1 and (
            not np.isfinite(footprint_cosine) or footprint_cosine < SCREEN["min_epoch_footprint_cosine"]):
        flags.append("epoch_footprint_change")
    if len(channels) == 1:
        notes.append("single_contact_footprint")
    peak_changed = len(set(epoch_peak[counts >= SCREEN["min_epoch_events"]])) > 1
    if peak_changed:
        heights = np.ptp(epoch_templates[counts >= SCREEN["min_epoch_events"]], axis=2)
        # A swap between nearly equal contacts can leave the footprint stable.
        if (np.isfinite(min_epoch_corr) and min_epoch_corr >= SCREEN["min_epoch_template_correlation"]
                and np.all(heights[:, peak] >= SCREEN["min_relative_peak_for_tie"] * heights.max(axis=1))):
            notes.append("near_tied_peak_channels")
        else:
            flags.append("peak_channel_change")
    if short2 > short1:
        notes.append("isi_1_to_2ms_present")
    return dict(unit_id=uid, final_candidate=unit["final_candidate"], stage3_status=unit["status"],
                spikes=n, rate_Hz=n / duration, peak_channel=int(channels[peak]),
                peak_template_ptp_uV=footprint[peak], footprint_contacts=len(channels),
                median_event_template_correlation=median_corr, isi_count=len(gaps),
                **refractory,
                zero_isi_count=zero, isi_positive_lt1ms_count=short1-zero, isi_lt1ms_count=short1,
                one_interval_fraction=1 / gaps.size if gaps.size else np.nan,
                isi_lt1ms_fraction=short1 / gaps.size if gaps.size else np.nan,
                isi_lt2ms_count=short2, isi_lt2ms_fraction=frac2,
                isi_1_to_2ms_count=short2-short1,
                isi_1_to_2ms_fraction=(short2-short1)/gaps.size if gaps.size else np.nan,
                quality_notes="|".join(notes),
                min_epoch_events=int(counts.min()), min_epoch_template_correlation=min_epoch_corr,
                min_epoch_amplitude_ratio=amp_ratio, min_epoch_footprint_cosine=footprint_cosine,
                **{f"epoch_{i+1}_rate_Hz": rate for i, rate in enumerate(epoch_rates)},
                unit_review_reasons="|".join(flags))


def matching_rows_by_id(archive_ids, rows, final_ids):
    """Match one cluster's PCA rows to its unique, sorted final event IDs."""
    if len(rows) != len(final_ids):
        return None
    ordered = rows[np.argsort(archive_ids[rows])]
    return ordered if np.array_equal(archive_ids[ordered], final_ids) else None


def audit_pair(pair, run, units, fs):
    """Apply the paper's ordered distinctness tests to the final candidates."""
    a, b = (units[pair[k]] for k in ("unit_a", "unit_b"))
    shared = len(np.intersect1d(a["channels"], b["channels"]))
    if shared != int(pair["shared_contacts"]):
        raise ValueError(f"Footprints disagree with the pair export: {pair['candidate_a']}, {pair['candidate_b']}")
    rms = float(pair["template_rms_uV"])
    overlap = float(pair["overlap_index"])
    result = dict(unit_a=pair["unit_a"], unit_b=pair["unit_b"], stage3_decision=pair["review_decision"],
                  shared_contacts=shared, footprint_a=len(a["channels"]), footprint_b=len(b["channels"]),
                  template_rms_uV=rms, overlap_index=overlap, common_fit_matches_export="",
                  template_matches_export="", common_fit_shifted_events="",
                  common_fit_median_abs_shift_ms="", common_fit_max_abs_shift_ms="",
                  matches="", fraction_a="", fraction_b="", template_correlation="",
                  decision="distinct", decision_basis="spatial_footprints")
    # Less than half in BOTH directions is a sufficient spatial distinction.
    if 2 * shared < min(len(a["channels"]), len(b["channels"])):
        return result
    if not pair["stage3_common_fit_npz"]:
        raise ValueError("Spatially overlapping final units require a shared-fit archive")
    with np.load(run / pair["stage3_common_fit_npz"], allow_pickle=False) as z:
        ids, samples = z["event_id"], z["aligned_sample"]
        first = z["from_first"].astype(bool)
        pcs = z["common_scores"]
        if (ids.ndim != 1 or ids.shape != samples.shape or first.shape != ids.shape
                or pcs.ndim != 2 or len(pcs) != len(ids) or not np.isfinite(samples).all()
                or float(z["fs"].item()) != fs or not np.array_equal(
                    np.sort(z["channels"]), np.union1d(a["channels"], b["channels"]))):
            raise ValueError(f"Inconsistent common-PC rows in {pair['stage3_common_fit_npz']}")
        rows_a = matching_rows_by_id(ids, np.flatnonzero(first), a["ids"])
        rows_b = matching_rows_by_id(ids, np.flatnonzero(~first), b["ids"])
        complete = (int(pair["n_a"]) == len(a["ticks"]) and int(pair["n_b"]) == len(b["ticks"])
                    and rows_a is not None and rows_b is not None)
        result["common_fit_matches_export"] = complete
        if complete:
            # The shared-template fit moves the waveform alignment of the same events.
            # Measure that shift on the Stage 3 tenth-sample grid, after matching by ID.
            common_ticks = np.rint(samples * 10).astype(np.int64)
            shifts = np.concatenate((common_ticks[rows_a] - a["ticks_by_id"],
                                     common_ticks[rows_b] - b["ticks_by_id"]))
            abs_shift_ms = np.abs(shifts) * (100.0 / fs)
            result.update(common_fit_shifted_events=int(np.count_nonzero(shifts)),
                          common_fit_median_abs_shift_ms=float(np.median(abs_shift_ms)),
                          common_fit_max_abs_shift_ms=float(abs_shift_ms.max()))
        # Stage 3 builds these means from all events before fitting the common PCs.
        # A failed PC fit can leave valid templates. Compare on each unit's own contacts.
        channels = z["channels"].tolist()
        templates = z["template_a_uV"], z["template_b_uV"]
        offsets_ms = z["offsets_samples"] * 1000 / fs
        templates_match = all(
            int(pair[count]) == len(group["ticks"]) and np.array_equal(offsets_ms, group["offsets_ms"])
            and np.allclose(template[[channels.index(ch) for ch in group["channels"]]], group["template"],
                            rtol=1e-4, atol=1e-3)
            for template, group, count in zip(templates, (a, b), ("n_a", "n_b")))
        result["template_matches_export"] = templates_match
        result["template_correlation"] = correlations(templates[0][None], templates[1])[0]
        overlap_valid = (pcs.shape[1] == 2 and min(np.count_nonzero(first), np.count_nonzero(~first)) >= 2
                         and np.isfinite(pcs).all() and np.isfinite(overlap) and overlap >= 0)
    # Compare final timestamps for review. Coincidence cannot identify a neuron by itself.
    matched, _ = match_indices(a["ticks"], b["ticks"], fs)
    result.update(matches=len(matched), fraction_a=len(matched) / len(a["ticks"]),
                  fraction_b=len(matched) / len(b["ticks"]))
    if templates_match and np.isfinite(rms) and rms > PAIR["distinct_rms_uV"]:
        result["decision_basis"] = "distinct_template_rms"
        return result
    elif complete and overlap_valid and overlap < PAIR["distinct_overlap"]:
        result["decision_basis"] = "distinct_common_pc"
        return result
    elif not complete:
        basis = "check_common_fit_membership"
    elif not templates_match:
        basis = "check_template_against_export"
    elif not overlap_valid or not np.isfinite(rms):
        basis = "insufficient_pair_evidence"
    elif rms < PAIR["merge_rms_uV"] and overlap > PAIR["merge_overlap"]:
        basis = "review_merge"
    elif PAIR["distinct_overlap"] <= overlap < PAIR["reassignment_overlap"]:
        basis = "review_reassignment"
    else:
        basis = "review_ambiguous"
    result.update(decision="uncertain", decision_basis=basis)
    return result


def curate(run, out, rows, pairs, fs):
    """Every incident pair must be distinct before an isolated unit can pass."""
    units = {}
    for row in rows:
        uid = row["unit_id"]
        with np.load(out / "units" / f"{uid}.npz", allow_pickle=False) as z:
            ids, ticks = z["representative_event_id"], z["aligned_ticks"]
            order = np.argsort(ids)
            units[uid] = dict(channels=z["channels"], template=z["template_uV"], offsets_ms=z["offsets_ms"],
                              ticks=ticks, ids=ids[order], ticks_by_id=ticks[order])
    neighbors = defaultdict(list)
    decisions = []
    for pair in pairs:
        decision = audit_pair(pair, run, units, fs)
        decisions.append(decision)
        pair["requires_pair_review"] = decision["decision"] == "uncertain"
        pair["stage4_basis"] = decision["decision_basis"]
        for side, other in (("unit_a", "unit_b"), ("unit_b", "unit_a")):
            neighbors[pair[side]].append((pair[other], decision))
    fields = ("unit_a unit_b stage3_decision shared_contacts footprint_a footprint_b template_rms_uV "
              "overlap_index common_fit_matches_export template_matches_export common_fit_shifted_events "
              "common_fit_median_abs_shift_ms common_fit_max_abs_shift_ms matches fraction_a fraction_b template_correlation "
              "decision decision_basis").split()
    write_table(out / "pair_decisions.csv", decisions, fields)

    results = []
    for row in rows:
        uid = row["unit_id"]
        unresolved = [(other, p) for other, p in neighbors[uid] if p["decision"] == "uncertain"]
        measured = [(other, p) for other, p in neighbors[uid] if np.isfinite(p["overlap_index"])]
        # Keep the most overlapping review neighbor; ID breaks ties for reproducible reports.
        other, pair = max(unresolved or measured, default=("", {}),
                          key=lambda x: (x[1]["overlap_index"] if np.isfinite(x[1]["overlap_index"])
                                         else -np.inf, x[0]))
        flags = list(filter(None, row["unit_review_reasons"].split("|")))
        if unresolved:
            flags.append("unresolved_pair")
        reasons = "|".join(flags)
        status = "uncertain" if flags else "putative_single_unit"
        row.update(unresolved_pairs=len(unresolved), review_neighbor=other,
                   neighbor_overlap=pair.get("overlap_index", ""), neighbor_rms_uV=pair.get("template_rms_uV", ""),
                   screening_status="review_needed" if flags else "passes_screen",
                   review_reasons=reasons, manual_review_reasons=reasons)
        results.append(dict(unit_id=uid, status=status, reasons=reasons,
                            paired_units="|".join(sorted(other for other, _ in unresolved)),
                            representative="", spike_train=f"units/{uid}.npz"))
    write_table(out / "curation.csv", results, results[0].keys())
    write_table(out / "accepted_units.csv", [r for r in results if r["status"] == "putative_single_unit"],
                results[0].keys())
    return dict(Counter(r["status"] for r in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--stage3-run", type=Path, help="Stage 3 result directory containing Step4_Input")
    inputs.add_argument("--manual-latest", action="store_true",
                        help="Reuse the newest completed manual handoff without rebuilding it")
    parser.add_argument("--plot", action="store_true",
                        help="Generate report PNGs for this run after saving the quality tables")
    parser.add_argument("--review-figures", action="store_true",
                        help="Also generate figures and editable review sheets for every uncertain unit and pair")
    parser.add_argument("--refractory-ms", type=float, default=2.0,
                        help="Absolute refractory window for review (default 2 ms, strict upper bound)")
    parser.add_argument("--censor-ms", type=float,
                        help="Known effective censor window of the final spike trains, for the optional Hill model")
    parser.add_argument("--full-audit", action="store_true",
                        help="Also export legacy matched-event ledgers and continuous-voltage clips")
    parser.add_argument("--voltage-file", type=Path, default=STAGE.parent / "Set7_Stage1" / "Result"
                        / "Step2_Input" / "set7_stage1.npz")
    args = parser.parse_args()
    if not np.isfinite(args.refractory_ms) or args.refractory_ms <= 0:
        parser.error("--refractory-ms must be finite and positive")
    if args.censor_ms is not None and not 0 <= args.censor_ms < args.refractory_ms:
        parser.error("--censor-ms must be at least zero and smaller than --refractory-ms")
    run = args.stage3_run
    if args.manual_latest:
        from stage4_manual import confirmed_inputs, saved_handoff
        source_run, _, versions = confirmed_inputs(STAGE3_RESULTS)
        run = saved_handoff(STAGE3_RESULTS, source_run, versions)
        if run is None:
            parser.error("Run stage4_manual.py once to save a merge for the current confirmations.")
    if run is None:
        required = ("Step4_Input/scope.json", "Step4_Input/candidate_units.csv", "pair_review/final_pairs.csv")
        runs = sorted(p for p in STAGE3_RESULTS.glob("*_Set7_all63") if all((p / name).is_file() for name in required))
        if not runs:
            parser.error("No completed Set 7 whole-array run found. Specify --stage3-run.")
        run = runs[-1]
    run = run.resolve()
    source = run / "Step4_Input"
    scope = json.loads((source / "scope.json").read_text(encoding="utf-8"))
    units = read_table(source / "candidate_units.csv")
    if scope["dataset"] != "Set7" or not units:
        raise ValueError("Expected a nonempty Set 7 candidate export.")
    for key in ("unit_id", "final_candidate"):
        if len({u[key] for u in units}) != len(units):
            raise ValueError(f"Duplicate {key} in candidate_units.csv")
    result = STAGE / "Result"
    result.mkdir(exist_ok=True)
    destination = result / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_Set7_QC")
    with TemporaryDirectory(dir=result) as temporary:
        out = Path(temporary) / "Set7"
        details = out / "units"
        details.mkdir(parents=True)
        pairs = pair_metrics(run, units)
        rows = [measure_unit(u, source, details, scope, args.refractory_ms, args.censor_ms) for u in units]
        counts = curate(run, out, rows, pairs, scope["sampling_rate_Hz"])
        pair_fields = ("unit_a unit_b candidate_a candidate_b n_a n_b n_common_fit_a n_common_fit_b "
                       "shared_contacts template_rms_uV overlap_index review_decision unresolved "
                       "requires_pair_review stage4_basis stage3_common_fit_npz").split()
        write_table(out / "pair_quality.csv", pairs, pair_fields)
        write_table(out / "unit_quality.csv", rows, rows[0].keys())
        duplicate_review = (calculate_duplicate_review(run, out, units, scope, args.voltage_file)
                            if args.full_audit else None)
        metadata = dict(stage3_run=str(run), scope=scope, screening_settings=SCREEN,
                        duplicate_review=duplicate_review,
                        pair_distinctness_settings=PAIR, refractory_ms=args.refractory_ms,
                        hill_censor_ms=args.censor_ms, matching_window_ms=0.2,
                        curation_counts=counts, pair_basis_counts=dict(Counter(p["stage4_basis"] for p in pairs)),
                        units=len(rows), status_counts=dict(Counter(r["screening_status"] for r in rows)),
                        note="ISI fractions describe observed adjacent intervals (N-1), including zero lags. "
                             "They are not contamination estimates. Per-contact NEO peak spacing is about 1 ms. "
                             "Epoch screening thresholds are project settings. Epoch rates are descriptive. "
                             "Any observed sub-refractory interval prompts review. The optional Hill estimate "
                             "assumes an applicable censor window and uncorrelated contamination. "
                             "Common-PC overlap is the Stage 3 normalized nearest-neighbor index. "
                             "Common-fit membership is verified by event ID within each cluster. "
                             "Alignment shifts are descriptive and ISIs use the final spike train. "
                             "Merge and reassignment bands on surviving pairs require review of upstream sorting. "
                             "Putative units are automated selections. Pair paths are relative to stage3_run.",
                        references=["Hill, Mehta & Kleinfeld (2011), doi:10.1523/JNEUROSCI.0971-11.2011",
                                    "Swindale & Spacek (2014), doi:10.3389/fnsys.2014.00006"])
        (out / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        out.rename(destination)
    print(f"Set 7 quality metrics saved to {destination}")
    if args.plot or args.review_figures:
        plot_script = Path(__file__).with_name("plot_stage4.py")
        command = [sys.executable, str(plot_script), "--run", str(destination)]
        if args.review_figures:
            command.append("--review-figures")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
