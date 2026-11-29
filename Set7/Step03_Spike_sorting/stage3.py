"""Set 7 whole-array multiscale GAC and candidate-unit export."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


STAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE.parent / "Set7_Stage2" / "code"))
import stage2
INPUT_DIR = STAGE.parent / "Set7_Stage2" / "Result" / "Step3_Input"
START_UV = 5.0
BANDWIDTH_FACTOR = 1.10
MIN_SIZE = 50
SCORE_THRESHOLD = 8
STOP_UV = 0.001
STOP_STEPS = 25
MAX_ITERATIONS = 5000


def local_gac(points, sigma, density_points):
    """Move scouts toward Gaussian density modes. Keep original observations fixed."""
    scouts = points.copy()
    membership = np.arange(len(points))
    quiet = np.zeros(len(points), dtype=int)
    for iteration in range(1, MAX_ITERATIONS + 1):
        moved = scouts.copy()
        # Density subsampling affects only the reference observations (paper Eq. 7).
        # Continue updating every surviving scout until all have settled.
        for start in range(0, len(scouts), 128):
            block = slice(start, start + 128)
            weights = cdist(scouts[block], density_points, metric="sqeuclidean")
            weights -= weights.min(axis=1, keepdims=True)
            weights /= -2 * sigma**2
            np.exp(weights, out=weights)
            moved[block] = (weights @ density_points) / weights.sum(axis=1, keepdims=True)

        # Merge scouts within one bandwidth of a surviving representative.
        # Fixed row order keeps tied choices reproducible and avoids chain merging.
        moved_tree = cKDTree(moved)
        parent = np.full(len(moved), -1, dtype=int)
        survivors = []
        for i, position in enumerate(moved):
            if parent[i] >= 0:
                continue
            nearby = np.asarray(moved_tree.query_ball_point(position, sigma))
            parent[nearby[parent[nearby] < 0]] = len(survivors)
            survivors.append(i)
        membership = parent[membership]
        steps = np.linalg.norm(moved - scouts, axis=1)
        quiet = np.where(steps < STOP_UV, quiet + 1, 0)
        quiet = quiet[survivors]
        scouts = moved[survivors]
        if quiet.min() >= STOP_STEPS:
            # Label clusters in descending size for readable figures.
            order = np.argsort(-np.bincount(membership), kind="stable")
            return np.argsort(order)[membership] + 1, iteration
    raise RuntimeError(f"GAC did not converge at {sigma:g} µV in {MAX_ITERATIONS} iterations.")


def scan_bandwidths(points, event_ids, out, density_stride, full_density, channel, *, require_two_groups=False):
    sigma = START_UV
    levels, tracks, records, history = [], [], [], []
    previous = []
    density_points = np.ascontiguousarray(points[::density_stride])
    print(f"CH{channel}: {len(points)} events, {len(density_points)} density reference points", flush=True)
    while True:
        started = perf_counter()
        labels, iterations = local_gac(points, sigma, density_points)
        sizes = np.bincount(labels)[1:]
        centers = np.column_stack([np.bincount(labels, weights=axis)[1:] / sizes
                                   for axis in points.T])
        level = len(levels)
        # Match adjacent scales by size and mean position. Resolve competing
        # eligible matches by nearest center, with each cluster used only once.
        current = [None] * len(sizes)
        if previous:
            distances = cdist(old_centers, centers)
            changes = np.abs(old_sizes[:, None] - sizes) / old_sizes[:, None]
            matches = np.argwhere((changes < 0.05) & (distances < 0.14 * sigma))
            used = set()
            for a, b in sorted(matches, key=lambda pair: distances[tuple(pair)]):
                if a not in used and current[b] is None:
                    current[b] = previous[a]
                    used.add(a)
        for i, size in enumerate(sizes):
            if current[i] is None:
                current[i] = len(tracks)
                tracks.append([])
            track = current[i]
            tracks[track].append((level, i))
            records.append((level, sigma, i + 1, int(size), *centers[i], track))
        elapsed = perf_counter() - started
        levels.append((sigma, len(sizes), int((sizes >= MIN_SIZE).sum()), iterations, elapsed))
        history.append(labels)
        print(f"CH{channel}: sigma={sigma:.3f} uV, K={len(sizes)}, K(n>=50)={levels[-1][2]}, "
              f"{iterations} iterations, {elapsed:.1f} s", flush=True)
        if len(sizes) == 1:
            break
        old_sizes, old_centers, previous = sizes, centers, current
        sigma *= BANDWIDTH_FACTOR

    with (out / f"CH{channel}_bandwidth_scan.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sigma_uV", "n_clusters", "n_at_least_50", "iterations", "elapsed_s"])
        writer.writerows(levels)
    with (out / f"CH{channel}_cluster_tracks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "sigma_uV", "local_cluster", "n_events", "mean_PC1",
                         "mean_PC2", "mean_PC3", "track_id", "stability_score"])
        for level, sigma, group, size, *center, track in records:
            writer.writerow([level + 1, sigma, group, size, *center, track + 1, len(tracks[track])])
    bandwidths = [row[0] for row in levels]
    np.savez_compressed(out / f"CH{channel}_scan_labels.npz", sigma_uV=bandwidths,
                        event_id=event_ids, local_cluster=np.stack(history))
    # Select the most stable eligible subcluster for inspection. On a plateau
    # use its middle eligible scale. Equal scores favor the larger cluster.
    eligible = {}
    for level, sigma, group, size, *center, track in records:
        # A stable core surrounded only by small groups is also actionable (Fig. 5F).
        # A bandwidth where the entire pool is one group cannot establish a split.
        can_reassign = not require_two_groups or levels[level][2] >= 2
        if can_reassign and MIN_SIZE <= size < len(points) and len(tracks[track]) > SCORE_THRESHOLD:
            eligible.setdefault(track, []).append((level, group, size))
    selected_group = None
    display_level = len(levels) - 1
    if eligible:
        best = max(eligible, key=lambda t: (len(tracks[t]), max(row[2] for row in eligible[t]), -t))
        options = eligible[best]
        display_level, selected_group, _ = options[len(options) // 2]
    stability = len(tracks[best]) if eligible else 0
    return history[display_level], levels[display_level], selected_group, len(levels), stability


def template_contact_mask(wave, template, core):
    """Use waveform amplitude, independently of the top-variance PCA features."""
    height = np.ptp(template[:, core], axis=1)
    center = height.argmax()
    sd = np.sqrt(wave[:, center, core].var(axis=0, dtype=float).mean())
    selected = (height >= .2 * height[center]) & (height > 2 * sd)
    selected[center] = True
    return selected


def refit_node(local, contacts, fs, offsets, rows, samples):
    """Refit to this branch's template using the same voltage and sinc kernels as Stage 2."""
    refs = np.rint(samples[rows]).astype(np.int64)
    wide = round(.0015 * fs)
    window = np.arange(-wide, wide + 1)
    pad = stage2.SINC_HALF + int(np.ceil(stage2.shift_ticks(fs)[-1] / stage2.PHASES)) + 1
    length = local[f"filtered_uV_CH{contacts[0]}"].size
    safe = (refs - wide - pad >= 0) & (refs + wide + pad < length)
    rows, refs = rows[safe], refs[safe]
    if not len(rows):
        return rows, None
    ticks = np.rint(samples[rows] * stage2.PHASES).astype(np.int64)
    wave = stage2.interpolated_clips(local, contacts, ticks, window)
    core = (window * 1000 / fs >= -.4) & (window * 1000 / fs <= .6)
    template = wave.mean(axis=0, dtype=float)
    selected = template_contact_mask(wave, template, core)
    del wave
    # Each batch fits to the same template. Pool its mean by event count.
    updated = np.zeros_like(template)
    for start in range(0, len(rows), 256):
        block = slice(start, start + 256)
        safe_fit, shifts, _, _, _, aligned, _, _ = stage2.fit_event_shifts(
            local, refs[block], contacts, selected, template, window, fs)
        if not safe_fit.all():
            raise ValueError("Unexpected recording edge after node window validation")
        updated += aligned.sum(axis=0)
        ticks[block] = refs[block] * stage2.PHASES + np.rint(shifts * stage2.PHASES).astype(int)
    curvature = np.abs(np.diff(updated[selected], n=2, axis=1)).sum(axis=0)
    if curvature.sum() > 0:
        ticks += int(np.rint(stage2.PHASES * (curvature @ window[1:-1]) / curvature.sum()))
    whole = ticks // stage2.PHASES
    keep = ((whole + offsets[0] - stage2.SINC_HALF >= 0)
            & (whole + offsets[-1] + stage2.SINC_HALF < length))
    rows, ticks = rows[keep], ticks[keep]
    if not len(rows):
        return rows, None
    samples[rows] = ticks / stage2.PHASES
    wave = stage2.interpolated_clips(local, contacts, ticks, offsets)
    core = (offsets * 1000 / fs >= -.4) & (offsets * 1000 / fs <= .6)
    features = wave[:, selected][:, :, core].reshape(len(rows), -1).astype(float)
    keep_features = np.argsort(-features.var(axis=0), kind="stable")[:100]
    features = features[:, keep_features]
    u, singular, _ = np.linalg.svd(features - features.mean(axis=0), full_matrices=False)
    scores = u[:, :3] * singular[:3]
    return rows, (scores, wave.mean(axis=0), contacts[selected])


def recursive_sort(data, out, valid, root_scan, full_density):
    ids = data["event_id"]
    contacts, offsets = data["channels"], data["offsets_samples"]
    fs = float(data["fs"].item())
    base = data["final_sample"]
    samples = base.copy()
    status = np.full(len(ids), "nonfinite_pc", dtype=object)
    nodes = np.full(len(ids), "", dtype=object)
    units = np.full(len(ids), "", dtype=object)
    channel = int(contacts[0])
    root = out / "recursive"
    root.mkdir()
    with np.load(stage2.SOURCE, allow_pickle=False) as source:
        if (str(source["run_id"].item()) != str(data["stage1_run_id"].item())
                or float(source["fs"].item()) != fs):
            raise ValueError("Stage 1 run ID or sampling rate differs from the Stage 2 handoff")
        local = stage2.local_data(source, contacts)

    queue = [(1, 0, "root", np.flatnonzero(valid))]
    decisions = []
    next_node = 2
    for node, parent, branch, incoming in queue:
        folder = root / f"node_{node:03d}"
        folder.mkdir()
        nodes[incoming] = node
        rows = incoming
        if parent == 0:
            scan = root_scan
            scores = data["scores"][rows]
            wave = data["waveforms_uV"][rows]
            template = wave.mean(axis=0)
            core = (offsets * 1000 / fs >= -.4) & (offsets * 1000 / fs <= .6)
            matching = contacts[template_contact_mask(wave, template, core)]
            del wave
        else:
            rows, fitted = refit_node(local, contacts, fs, offsets, incoming, samples)
            status[np.setdiff1d(incoming, rows)] = "recording_edge"
            if fitted is not None:
                scores, template, matching = fitted
            scan = None
            if len(rows) > MIN_SIZE:
                print(f"CH{channel} recursive node {node}: scanning {len(rows)} events", flush=True)
                stride = 1 if full_density else len(rows) // 5000 + 1
                scan = scan_bandwidths(scores, ids[rows], folder, stride, full_density, channel)
        group, score, sigma, rejected = None, 0, None, 0
        if scan is not None:
            labels, display, group, _, score = scan
            sigma = display[0]
        if len(rows):
            np.savez_compressed(folder / "node_features.npz", event_id=ids[rows],
                                aligned_sample=samples[rows], scores=scores, channels=contacts,
                                offsets_samples=offsets, template_uV=template, feature_contacts=matching)
        if group is not None:
            sizes = np.bincount(labels)
            small = sizes[labels] < MIN_SIZE
            rejected = int(small.sum())
            status[rows[small]] = "small_cluster"
            remainder = (labels != group) & ~small
            for role, mask in (("stable", labels == group), ("remainder", remainder)):
                child = rows[mask]
                if not len(child):
                    continue
                if not MIN_SIZE <= len(child) < len(rows):
                    raise ValueError("Recursive split did not produce two smaller eligible branches")
                queue.append((next_node, node, role, child))
                next_node += 1
            outcome = "split" if remainder.any() else "stable_core_with_small_outliers"
        elif len(rows) >= MIN_SIZE:
            outcome = "no_stable_split" if scan is not None else "too_small_to_split"
            status[rows] = "local_candidate"
            units[rows] = f"CH{channel}_N{node:03d}"
        else:
            outcome = "below_minimum_size"
            status[rows] = "small_cluster"
        decisions.append((node, parent, branch, len(incoming), len(incoming)-len(rows),
                          len(rows), outcome, sigma, group, score, rejected))
    if np.any(status[valid] == "nonfinite_pc"):
        raise ValueError("A valid event has no recursive disposition")
    stage2.write_csv(root / "split_history.csv",
                     ["node","parent","branch","incoming","edge_exclusions","fitted","decision",
                      "sigma_uV","selected_group","stability_score","small_cluster_events"], decisions)
    stage2.write_csv(root / "event_assignments.csv",
                     ["event_id","stage2_sample","latest_aligned_sample","time_s","last_node",
                      "local_candidate_id","status"], zip(ids, base, samples, samples/fs, nodes, units, status))


def save_outputs(data, out, channel, full_density=False, input_dir=INPUT_DIR):
    scores = data["scores"].astype(float)
    ids = data["event_id"]
    channels = data["channels"]
    fs = float(data["fs"].item())
    time_ms = data["offsets_samples"] * 1000 / fs
    wave = data["waveforms_uV"]
    final_samples = data["final_sample"]
    data_rows = data["stage1_event_rows"]
    neo_samples = data["neo_samples"]
    if (scores.shape != (len(ids), 3) or len(np.unique(ids)) != len(ids)
            or wave.shape != (len(ids), len(channels), len(time_ms)) or channels[0] != channel):
        raise ValueError(f"Unexpected CH{channel} waveform, event ID or PCA layout.")
    valid = np.isfinite(scores).all(axis=1)
    if not valid.any():
        raise ValueError(f"CH{channel} has no events with three finite PC scores.")
    labels = np.zeros(len(ids), dtype=int)
    n_valid = int(valid.sum())
    density_stride = 1 if full_density else n_valid // 5000 + 1
    root_scan = scan_bandwidths(
        scores[valid], ids[valid], out, density_stride, full_density, channel)
    display_labels, display, selected_group, n_steps, _ = root_scan
    sigma, _, _, iterations, _ = display
    labels[valid] = display_labels
    clusters = np.unique(labels[valid])
    with (out / f"CH{channel}_events.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["event_id", "stage1_event_row", "neo_sample", "final_sample",
                         "time_s", "PC1", "PC2", "PC3", "local_cluster", "status"])
        for i, event_id in enumerate(ids):
            status = "scan_cluster" if valid[i] else "nonfinite_pc"
            writer.writerow([event_id, data_rows[i], neo_samples[i], final_samples[i],
                             final_samples[i] / fs, *scores[i], labels[i], status])

    with (out / f"CH{channel}_clusters.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["local_cluster", "n_events", "fraction_of_classified", "peak_channel",
                         "template_peak_to_peak_uV", "mean_PC1", "mean_PC2", "mean_PC3"])
        for group in clusters:
            mask = labels == group
            clips = wave[mask]
            template = clips.mean(axis=0)
            amplitudes = np.ptp(template, axis=1)
            peak = amplitudes.argmax()
            writer.writerow([group, mask.sum(), mask.sum()/valid.sum(), channels[peak],
                             amplitudes[peak], *scores[mask].mean(axis=0)])
    report = dict(input=str(input_dir / f"CH{channel}_pooled.npz"), stage1_run_id=str(data["stage1_run_id"].item()),
                  n_input=len(ids), n_classified=int(valid.sum()), n_invalid=int((~valid).sum()),
                  scan_steps=n_steps, start_uV=START_UV, bandwidth_factor=BANDWIDTH_FACTOR,
                  display_clusters=len(clusters), display_sigma_uV=sigma, display_iterations=iterations,
                  selected_cluster=selected_group, minimum_candidate_size=MIN_SIZE,
                  stability_score_must_exceed=SCORE_THRESHOLD, convergence_uV=STOP_UV,
                  consecutive_stationary_iterations=STOP_STEPS, kernel="full Gaussian",
                  density_stride=density_stride, density_reference_count=len(range(0, n_valid, density_stride)),
                  freeze_stationary_scouts=False)
    (out / "run_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    recursive_sort(data, out, valid, root_scan, full_density)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-density", action="store_true",
                        help="Use every event to estimate density at every bandwidth.")
    parser.add_argument("--step2-run", type=Path, help="Completed timestamped Step 2 result directory.")
    args = parser.parse_args()
    source_run = args.step2_run
    if source_run is None:
        source_run = max((p.parent for p in INPUT_DIR.parent.glob("*/auto_complete.txt")
                          if (p.parent / "Step3_Input").is_dir()), default=None)
    if source_run is not None:
        source_run = source_run.resolve()
        if not (source_run / "auto_complete.txt").is_file():
            parser.error(f"Incomplete Step 2 run: {source_run}")
    input_dir = source_run / "Step3_Input" if source_run is not None else INPUT_DIR
    result = STAGE / "Result"
    result.mkdir(exist_ok=True)
    from pair_review import finalize_array
    destination = result / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_Set7_all63")
    with np.load(stage2.SOURCE, allow_pickle=False) as source:
        connected = source["connected"].ravel().astype(bool)
        channels = sorted(map(int, source["chanMap"].ravel()[connected]))
        run_id = str(source["run_id"].item())
        fs = float(source["fs"].item())
    paths = {ch: input_dir / f"CH{ch}_pooled.npz" for ch in channels}
    missing = [ch for ch, path in paths.items() if not path.is_file()]
    if len(set(channels)) != 63 or len(channels) != 63 or missing:
        raise ValueError(f"Expected all 63 connected Set 7 channels; missing pools: {missing}")
    with TemporaryDirectory(dir=result) as temporary:
        pending = Path(temporary) / "Set7"
        pending.mkdir()
        folders = {}
        handoff_kinds = set()
        for index, (channel, path) in enumerate(paths.items(), 1):
            print(f"Local sorting {index}/63: CH{channel}", flush=True)
            folder = pending / "channels" / f"CH{channel}"
            folder.mkdir(parents=True)
            folders[channel] = folder
            with np.load(path, allow_pickle=False) as data:
                handoff_kinds.add("event_anchor_sample" in data.files)
                if (int(data["channels"][0]) != channel or str(data["stage1_run_id"].item()) != run_id
                        or float(data["fs"].item()) != fs):
                    raise ValueError(f"Inconsistent Stage 2 input: {path}")
                if np.isfinite(data["scores"]).all(axis=1).any():
                    save_outputs(data, folder, channel, args.full_density, input_dir)
                else:
                    leaf = folder / "recursive"
                    leaf.mkdir()
                    ids = data["event_id"]
                    stage2.write_csv(leaf / "event_assignments.csv",
                        ["event_id","stage2_sample","latest_aligned_sample","time_s","last_node","local_candidate_id","status"],
                        ((ident,t,t,t/fs,"","","nonfinite_pc") for ident,t in zip(ids,data["final_sample"])))
        print("All local pools complete. Reviewing candidates across Set 7.", flush=True)
        if len(handoff_kinds) != 1:
            raise ValueError("Mixed reconstructed-event and legacy channel pools in Step 2 input")
        finalize_array(pending, folders, stage2, refit_node, scan_bandwidths, args.full_density, MIN_SIZE,
                       preserve_event_ids=handoff_kinds.pop())
        scope_file = pending / "Step4_Input" / "scope.json"
        scope = json.loads(scope_file.read_text(encoding="utf8"))
        scope.update(step2_input=str(input_dir), step2_run=source_run.name if source_run else None,
                     clustering_reference="Swindale and Spacek 2014, doi:10.3389/fnsys.2014.00006",
                     cluster_min_size=MIN_SIZE, stability_score_must_exceed=SCORE_THRESHOLD,
                     full_density=args.full_density)
        scope_file.write_text(json.dumps(scope, indent=2), encoding="utf8")
        pending.rename(destination)
    print(f"Set 7 results: {destination}")


if __name__ == "__main__":
    main()
