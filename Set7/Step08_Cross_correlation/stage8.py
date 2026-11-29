"""Set 7 Step 8: interval jitter, tone-matched shift predictors and a two-bin covariance screen."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np


STAGE = Path(__file__).resolve().parents[1]
if STAGE.name == "Submission":
    STAGE = STAGE.parent
PROJECT = STAGE.parent
BIN_MS = 1
MAX_LAG_MS = 50
JITTER_MS = 20
ALPHA = 0.05
COV_BIN_MS = 0.5
COV_MAX_LAG_MS = 20


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def summary(run):
    return json.loads((run / "run_summary.json").read_text(encoding="utf-8"))


def source_run(folder, recorded_path):
    path = Path(recorded_path)
    if (path / "run_summary.json").is_file():
        return path
    relocated = PROJECT / folder / "Result" / PureWindowsPath(recorded_path).name
    if (relocated / "run_summary.json").is_file():
        return relocated
    raise FileNotFoundError(f"Cannot find the referenced run: {recorded_path}")


def load_inputs(stage7):
    if stage7 is None:
        runs = sorted((PROJECT / "Set7_Stage7" / "Result").glob("*_Set7_frequency/run_summary.json"))
        if not runs:
            raise FileNotFoundError("No completed Set 7 Step 7 result found.")
        stage7 = runs[-1].parent
    stage7 = stage7.resolve()
    m7 = summary(stage7)
    stage6 = source_run("Set7_Stage6", m7["stage6_run"])
    m6 = summary(stage6)
    stage4 = source_run("Set7_Stage4", m6["stage4_run"])
    scope = summary(stage4)["scope"]
    fs = float(scope["sampling_rate_Hz"])
    samples = int(scope["recording_samples"])
    subdivision = int(m6["ticks_per_sample"])
    if ({m7["dataset"], m6["dataset"], scope["dataset"]} != {"Set7"}
            or fs != m6["sample_rate_hz"] or samples != m6["recording_samples"]
            or scope["stage1_run_id"] != m6["stage1_run_id"]
            or not np.isfinite(fs) or fs <= 0 or samples <= 0 or subdivision <= 0):
        raise ValueError("The source runs disagree on the dataset or recording clock.")
    accepted = table(stage4 / "accepted_units.csv")
    cohort = {r["unit_id"] for r in table(stage4 / "curation.csv") if r["status"] == "putative_single_unit"}
    ids = sorted(cohort)
    if (len(ids) < 2 or sorted(m7["units"]) != ids or sorted(m6["raster_spike_counts_by_unit"]) != ids
            or sorted(r["unit_id"] for r in accepted) != ids
            or any(r["status"] != "putative_single_unit" for r in accepted)):
        raise ValueError("Expected the same accepted single units in Steps 4, 6 and 7.")
    tick_rate = fs * subdivision
    duration_ticks = samples * subdivision
    trains = {}
    for row in accepted:
        with np.load(stage4 / row["spike_train"], allow_pickle=False) as src:
            ticks, seconds = src["aligned_ticks"], src["time_s"]
        if (ticks.ndim != 1 or ticks.dtype.kind != "i" or ticks.shape != seconds.shape
                or np.any(ticks[1:] < ticks[:-1]) or np.any(ticks < 0) or np.any(ticks >= duration_ticks)
                or not np.allclose(seconds, ticks/tick_rate, atol=1e-9, rtol=0)):
            raise ValueError(f"Invalid aligned spike times for {row['unit_id']}")
        trains[row["unit_id"]] = ticks.astype(np.int64, copy=False)
    meta = dict(dataset="Set7", stage4_run=str(stage4), stage6_run=str(stage6), stage7_run=str(stage7),
                units=ids, spikes_per_unit={uid: len(trains[uid]) for uid in ids},
                tick_rate_hz=tick_rate, recording_duration_s=samples/fs)
    return trains, duration_ticks, meta


def grid_ticks(ms, tick_rate):
    value = ms * tick_rate / 1000
    if not np.isclose(value, round(value), rtol=0, atol=1e-8):
        raise ValueError(f"{ms} ms cannot be represented on the recording clock.")
    return int(round(value))


def histograms(target_times, match, ref_times, left, width, bins):
    """Count all candidate spike pairs for each row of target times."""
    index = (target_times[:, match] - ref_times - left) // width
    valid = (index >= 0) & (index < bins)
    row_offset = bins * np.arange(len(target_times), dtype=np.int64)[:, None]
    flat = (index + row_offset)[valid]
    return np.bincount(flat, minlength=len(target_times)*bins).reshape(-1, bins)


def pair_histograms(reference, target, edges, jitter, duration, repeats, rng):
    """Jitter B in fixed recording-anchored intervals, conditional on A and B's interval counts."""
    bins = len(edges) - 1
    width = int(edges[1] - edges[0])
    starts = (target // jitter) * jitter
    ends = np.minimum(starts + jitter, duration)
    # Include every possible reference match under jitter, even if absent in the observed CCH.
    first = np.searchsorted(reference, starts - edges[-1], side="right")
    stop = np.searchsorted(reference, ends - edges[0], side="left")
    active = np.flatnonzero(stop > first)
    if not active.size:
        zero = np.zeros(bins, dtype=np.int64)
        return zero, zero.astype(float), zero, zero, 1.0

    refs = np.concatenate([reference[first[i]:stop[i]] for i in active])
    # One jitter draw per target spike, shared across all its candidate reference matches.
    match = np.repeat(np.arange(len(active)), (stop-first)[active])
    observed = histograms(target[active][None, :], match, refs, edges[0], width, bins)[0]
    starts = starts[active]
    lengths = ends[active] - starts

    # Exact null mean: number of integer ticks in the intersection of each lag bin and jitter interval.
    expected = np.zeros(bins, dtype=float)
    for chunk in range(0, len(refs), 2048):
        sel = slice(chunk, chunk+2048)
        owner = match[sel]
        offsets = refs[sel, None] + edges - starts[owner, None]
        cumulative = np.clip(offsets, 0, lengths[owner, None])
        expected += (np.diff(cumulative, axis=1) / lengths[owner, None]).sum(axis=0)

    null = np.empty((repeats, bins), dtype=np.int64)
    batch = max(1, min(128, 500_000 // len(match)))
    for i in range(0, repeats, batch):
        n = min(batch, repeats-i)
        draws = starts + rng.integers(0, lengths, size=(n, len(active)))
        null[i:i+n] = histograms(draws, match, refs, edges[0], width, bins)
    deviation = np.max(np.abs(observed - expected))
    null_max = np.max(np.abs(null - expected), axis=1)
    p = (1 + np.count_nonzero(null_max >= deviation - 1e-10)) / (repeats + 1)
    low = np.quantile(null, .025, axis=0, method="lower")
    high = np.quantile(null, .975, axis=0, method="higher")
    return observed, expected, low, high, float(p)


def holm(p_values):
    order = np.argsort(p_values, kind="stable")
    ranked = np.asarray(p_values)[order]
    adjusted = np.empty_like(ranked)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(ranked * np.arange(len(ranked), 0, -1)))
    return adjusted


@dataclass
class ToneGroup:
    n: int
    trains: dict
    permutation_draws: list


def tone_groups(trains, duration, meta, repeats, rng):
    """Align to the actual electrical onset in each included trial; include silent repetitions."""
    stage6 = Path(meta["stage6_run"])
    m6 = summary(stage6)
    groups = defaultdict(list)
    seen = set()
    first = int(m6["first_acquisition_sample"])
    subdiv = int(m6["ticks_per_sample"])
    for row in table(stage6 / "trials.csv"):
        if not int(row["included"]):
            continue
        trial_id = int(row["trial_id"])
        start = (int(row["ttl_onset_acq_sample"]) - first) * subdiv
        end = (int(row["ttl_offset_acq_sample"]) - first) * subdiv
        if trial_id in seen or not (0 <= start < end <= duration):
            raise ValueError(f"Invalid included trial or TTL boundary in trial {trial_id}")
        seen.add(trial_id)
        key = (float(row["frequency_hz"]), float(row["attenuation_db"]), float(row["nominal_duration_ms"]))
        groups[key].append((int(row["repetition"]), start, end))
    if len(seen) != m6["n_included_trials"]:
        raise ValueError("Included trial count disagrees with the Step 6 run.")
    prepared, design = [], []
    for (freq, attenuation, nominal_ms), trials in sorted(groups.items()):
        n = len(trials)
        if len({rep for rep, _, _ in trials}) != n:
            raise ValueError(f"Repeated repetition ID at {freq} Hz.")
        starts = np.array([start for _, start, _ in sorted(trials)], dtype=np.int64)
        width = min(end - start for _, start, end in trials)
        design.append(dict(frequency_hz=freq, attenuation_db=attenuation, nominal_ms=nominal_ms,
                           n_trials=n, onset_window_ticks=width, used=n >= 2))
        if n < 2:
            continue
        aligned = {}
        for uid, ticks in trains.items():
            firsts = np.searchsorted(ticks, starts)
            stops = np.searchsorted(ticks, starts + width)
            aligned[uid] = [ticks[i:j] - start for i, j, start in zip(firsts, stops, starts)]
        # Each randomization assigns every B repetition once, independently within each tone group.
        permutations = rng.permuted(np.broadcast_to(np.arange(n), (repeats, n)), axis=1)
        draws = [[np.flatnonzero(permutations[:, i] == j) for j in range(n)] for i in range(n)]
        prepared.append(ToneGroup(n, aligned, draws))
    if not prepared:
        raise ValueError("The shift predictor requires a tone condition with at least two repetitions.")
    meta["shift_conditions"] = design
    return prepared


def shifted_cch(groups, a, b, edges, repeats):
    bins = len(edges) - 1
    bin_width = edges[1] - edges[0]
    observed = np.zeros(bins, dtype=np.int64)
    predictor = np.zeros(bins)
    permuted = np.zeros((repeats, bins))
    center = np.zeros(bins)
    for group in groups:
        same = np.zeros(bins, dtype=np.int64)
        all_matches = np.zeros(bins, dtype=np.int64)
        n = group.n
        for i, ta in enumerate(group.trains[a]):
            if not ta.size:
                continue
            for j, tb in enumerate(group.trains[b]):
                if not tb.size:
                    continue
                lag = (tb[None, :] - ta[:, None]).ravel()
                lag = lag[(lag >= edges[0]) & (lag < edges[-1])]
                if not lag.size:
                    continue
                cols, counts = np.unique((lag - edges[0]) // bin_width, return_counts=True)
                all_matches[cols] += counts
                if i == j:
                    same[cols] += counts
                # Recompute the leave-diagonal-out predictor under each relabeling.
                ix = np.ix_(group.permutation_draws[i][j], cols)
                permuted[ix] += counts * (n / (n-1))
        observed += same
        predictor += (all_matches - same) / (n-1)
        center += all_matches / (n-1)
    residual = observed - predictor
    permuted -= center
    observed_max = np.max(np.abs(residual))
    null_max = np.max(np.abs(permuted), axis=1)
    p = (1 + np.count_nonzero(null_max >= observed_max - 1e-10)) / (repeats + 1)
    return observed, predictor, residual, float(p)


def covariance_screen(a, b, n_bins, lags):
    """Count-domain approximation to the stationary independent-Poisson covariance limits."""
    # a and b contain unique occupied half-ms bins; equal bin IDs are true zero-lag matches.
    firsts = np.searchsorted(b, a + lags[0])
    stops = np.searchsorted(b, a + lags[-1], side="right")
    counts = np.zeros(len(lags), dtype=np.int64)
    for i in np.flatnonzero(stops > firsts):
        counts[b[firsts[i]:stops[i]] - a[i] - lags[0]] += 1
    exposure = n_bins - np.abs(lags)
    chance = (len(a) / n_bins) * (len(b) / n_bins)
    expected = exposure * chance
    resid = counts - expected
    bound = 3 * np.sqrt(expected)
    side = np.where(resid > bound, 1, np.where(resid < -bound, -1, 0))
    adjacent = (side[1:] == side[:-1]) & (side[1:] != 0)
    in_run = np.r_[False, adjacent] | np.r_[adjacent, False]
    cov = counts / exposure - chance  # binary occupancy covariance per overlapping bin
    return counts, expected, bound, cov, side, in_run


def literature_comparison(out, trains, duration, meta, pairs, centers, edges, repeats, seed):
    # An independent stream keeps original jitter p-values reproducible for the same seed.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 8, 2]))
    groups = tone_groups(trains, duration, meta, repeats, rng)
    width = grid_ticks(COV_BIN_MS, meta["tick_rate_hz"])
    n_bins = duration // width
    max_lag = round(COV_MAX_LAG_MS / COV_BIN_MS)
    if n_bins <= max_lag:
        raise ValueError("Recording is shorter than the covariance lag range.")
    lags = np.arange(-max_lag, max_lag+1)
    occupied = {u: np.unique(t[t < n_bins*width] // width) for u, t in trains.items()}
    qualities = table(Path(meta["stage4_run"]) / "unit_quality.csv")
    contact = {r["unit_id"]: int(r["peak_channel"]) for r in qualities if r["unit_id"] in trains}
    if set(contact) != set(trains):
        raise ValueError("Missing peak-channel information for the literature screen.")
    comparison = []
    with (out/"shift_predictor_cch.csv").open("w", newline="", encoding="utf-8") as sf, (
            out/"covariance_cch.csv").open("w", newline="", encoding="utf-8") as cf:
        sw, cw = csv.writer(sf), csv.writer(cf)
        sw.writerow(["unit_a", "unit_b", "lag_ms", "same_trial_count", "cross_trial_expected_count",
                     "same_minus_cross_count"])
        cw.writerow(["unit_a", "unit_b", "lag_ms", "observed_binary_pairs", "poisson_expected_pairs",
                     "count_deviation_3sd_limit", "binary_cross_covariance", "two_bin_direction"])
        for row in pairs:
            a, b = row["unit_a"], row["unit_b"]
            same, predictor, resid, p = shifted_cch(groups, a, b, edges, repeats)
            sw.writerows((a, b, lag, obs, pred, diff) for lag, obs, pred, diff in
                         zip(centers, same, predictor, resid))
            counts, exp, bound, cov, side, run = covariance_screen(occupied[a], occupied[b], n_bins, lags)
            cw.writerows((a, b, step*COV_BIN_MS, c, e, lim, q, s if inside else 0)
                         for step, c, e, lim, q, s, inside in zip(lags, counts, exp, bound, cov, side, run))
            candidate_bins = np.flatnonzero(run)
            strongest_lag = ""
            if candidate_bins.size:
                strongest = candidate_bins[np.argmax(np.abs(cov[candidate_bins]))]
                strongest_lag = float(lags[strongest]*COV_BIN_MS)
            max_abs = np.abs(resid).max()
            tied = np.flatnonzero(np.isclose(np.abs(resid), max_abs, rtol=0, atol=1e-10))
            k = tied[np.argmin(np.abs(centers[tied]))]
            comparison.append(dict(unit_a=a, unit_b=b, peak_channel_a=contact[a], peak_channel_b=contact[b],
                                   same_peak_channel=int(contact[a] == contact[b]),
                                   jitter_p_pair=row["p_pair"], jitter_p_holm=row["p_holm"],
                                   jitter_pass=row["correlated"], shift_p_pair=p,
                                   shift_extremum_lag_ms=int(centers[k]) if max_abs > 1e-10 else "",
                                   shift_extremum_signed_count=float(resid[k]), shift_same_trial_total=int(same.sum()),
                                   shift_expected_total=float(predictor.sum()),
                                   covariance_excess=int(np.any(run & (side == 1))),
                                   covariance_deficit=int(np.any(run & (side == -1))),
                                   covariance_candidate_lag_ms=strongest_lag,
                                   covariance_expected_pairs_zero_lag=float(exp[max_lag]),
                                   covariance_screen_candidate=int(run.any())))
    for row, adjusted in zip(comparison, holm([r["shift_p_pair"] for r in comparison])):
        row.update(shift_p_holm=float(adjusted), shift_pass=int(adjusted <= ALPHA))
    with (out/"method_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    method_counts = dict(pairs=len(pairs), jitter_holm_pass=sum(r["jitter_pass"] for r in comparison),
                         shift_holm_pass=sum(r["shift_pass"] for r in comparison),
                         covariance_candidates=sum(r["covariance_screen_candidate"] for r in comparison),
                         same_peak_pairs=sum(r["same_peak_channel"] for r in comparison),
                         same_peak_covariance_candidates=sum(r["covariance_screen_candidate"] for r in comparison
                                                             if r["same_peak_channel"]))
    meta.update(method_counts=method_counts, covariance_bin_ms=COV_BIN_MS, covariance_max_lag_ms=COV_MAX_LAG_MS,
                covariance_rule="2 consecutive same-sign bins outside stationary Poisson +/-3 SD",
                shift_window="TTL onset to shortest included tone width within each matched condition",
                shift_repeats=repeats, shift_multiplicity="Holm across pairs, separately from primary jitter")


def analyze(out, trains, duration, meta, repeats, seed):
    ids = meta["units"]
    centers = np.arange(-MAX_LAG_MS, MAX_LAG_MS+1, BIN_MS)
    rate = meta["tick_rate_hz"]
    half = grid_ticks(BIN_MS/2, rate)
    edges = (np.arange(len(centers)+1)*2*half) + grid_ticks(-MAX_LAG_MS, rate) - half
    jitter = grid_ticks(JITTER_MS, rate)
    if half < 1 or jitter < 1:
        raise ValueError("The timing grid is too coarse for the specified bins.")
    rng = np.random.default_rng(seed)
    pairs = []
    with (out/"correlograms.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unit_a", "unit_b", "lag_ms", "observed_count", "jitter_expected_count",
                         "jitter_pointwise_low", "jitter_pointwise_high"])
        for a, b in combinations(ids, 2):
            obs, exp, lo, hi, p = pair_histograms(trains[a], trains[b], edges, jitter, duration, repeats, rng)
            writer.writerows((a, b, int(lag), int(n), float(e), int(l), int(h))
                             for lag, n, e, l, h in zip(centers, obs, exp, lo, hi))
            resid = obs - exp
            largest = np.abs(resid).max()
            tied = np.flatnonzero(np.isclose(np.abs(resid), largest, rtol=0, atol=1e-10))
            k = tied[np.argmin(np.abs(centers[tied]))]
            direction = "flat" if largest <= 1e-10 else ("excess" if resid[k] > 0 else "deficit")
            pairs.append(dict(unit_a=a, unit_b=b, spikes_a=len(trains[a]), spikes_b=len(trains[b]),
                              cch_total=int(obs.sum()), extremum=direction,
                              extremum_lag_ms=int(centers[k]) if direction != "flat" else "",
                              observed_at_extremum=int(obs[k]) if direction != "flat" else "",
                              expected_at_extremum=float(exp[k]) if direction != "flat" else "",
                              max_abs_count_difference=float(largest), p_pair=p))
    adjusted = holm([row["p_pair"] for row in pairs])
    for row, p_adj in zip(pairs, adjusted):
        row.update(p_holm=float(p_adj), correlated=int(p_adj <= ALPHA))
    hits = [row for row in pairs if row["correlated"]]
    for filename, rows in [("pair_summary.csv", pairs), ("correlated_pairs.csv", hits)]:
        with (out/filename).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(rows)
    literature_comparison(out, trains, duration, meta, pairs, centers, edges, repeats, seed)
    meta.update(n_pairs=len(pairs), n_correlated_pairs=len(hits), bin_ms=BIN_MS,
                max_lag_center_ms=MAX_LAG_MS, jitter_interval_ms=JITTER_MS, n_surrogates=repeats,
                seed=seed, alpha=ALPHA, lag_definition="target B time minus reference A time",
                data_window="whole recording", test="two-sided max absolute count deviation across bins",
                multiplicity="Holm across all unit pairs", jitter_reference="Amarasingham et al. (2012), doi:10.1152/jn.00633.2011")
    (out/"run_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage7-run", type=Path, help="Use a specific completed Step 7 result")
    parser.add_argument("--surrogates", type=int, default=9999)
    parser.add_argument("--seed", type=int, default=484)
    args = parser.parse_args()
    if args.surrogates < 1 or args.seed < 0:
        parser.error("Use at least one surrogate and a nonnegative seed.")
    trains, duration, meta = load_inputs(args.stage7_run)
    n = len(trains)
    if 1/(args.surrogates+1) > ALPHA/(n*(n-1)//2):
        print("This surrogate count cannot resolve the first Holm cutoff; use more draws for inference.")
    root = STAGE/"Result"
    root.mkdir(parents=True, exist_ok=True)
    dest = root/datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_Set7_pairs")
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp)/"completed"
        out.mkdir()
        analyze(out, trains, duration, meta, args.surrogates, args.seed)
        out.rename(dest)
    counts = meta["method_counts"]
    print(f"Whole recording (interval jitter, Holm): {counts['jitter_holm_pass']}/{counts['pairs']}")
    print(f"Tone trials (shift predictor, Holm): {counts['shift_holm_pass']}/{counts['pairs']}")
    print(f"Two-bin covariance screen: {counts['covariance_candidates']}/{counts['pairs']} candidates "
          f"({counts['same_peak_covariance_candidates']}/{counts['same_peak_pairs']} same-peak-channel pairs)")
    print(f"Compare individual pairs: {dest/'method_comparison.csv'}")


if __name__ == "__main__":
    main()
