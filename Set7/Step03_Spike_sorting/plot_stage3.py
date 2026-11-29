"""Generate report figures from a completed Set 7 Stage 3 run."""

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, ScalarFormatter


STAGE = Path(__file__).resolve().parents[1]
GRID_CHANNELS = (44, 55, 18, 14, 15, 64, 32, 36, 46)

# Main colors used for signals and comparisons in the Stage 2 report.
BLUE = "#216da1"
ORANGE = "#b64a23"
GRAY = "#7695ab"
LIGHT_GRAY = "#b9c4cb"
GREEN = "#287364"

# Additional categorical colors for panels containing more than two groups.
CLUSTER_COLORS = (
    BLUE, ORANGE, GREEN, "#805a9a", "#ac8430", "#a75572",
    "#477f87", "#756452", "#625f9b", "#759441",
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.titlesize": 18,
    "figure.titleweight": "bold",
    "figure.labelsize": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "normal",
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
})


class FigureWriteError(Exception):
    """The output directory or figure file could not be written."""


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def find_run(requested):
    if requested is not None:
        run = requested.expanduser().resolve()
    else:
        runs = sorted(
            folder for folder in (STAGE / "Result").glob("*_Set7_all63")
            if (folder / "Step4_Input" / "scope.json").is_file()
        )
        if not runs:
            raise FileNotFoundError(
                f"No completed *_Set7_all63 result under {STAGE / 'Result'}. "
                "Use --run to specify a completed result directory."
            )
        run = runs[-1]

    required = (
        "Step4_Input/candidate_units.csv",
        "pair_review/actions.csv",
        "pair_review/pair_decisions.csv",
        "pair_review/final_pairs.csv",
        "channels/CH44/recursive/split_history.csv",
    )
    for name in required:
        path = run / name
        if not path.is_file():
            raise FileNotFoundError(path)
    return run


def write_figure(fig, target):
    """Finish writing a temporary file before replacing the destination."""
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w+b",
            dir=target.parent,
            prefix=f".{target.stem}_",
            suffix=target.suffix,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            fig.savefig(
                stream,
                format=target.suffix[1:],
                dpi=220,
                bbox_inches="tight",
            )
        os.replace(temporary, target)
    except OSError as exc:
        raise FigureWriteError(f"Could not write {target}\n{exc}") from exc
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def save_panel(fig, dest, stem, title):
    """Save the figure as a PNG and report any write failure."""
    fig.suptitle(f"Set 7 | Stage 3 | {title}")
    target = dest / f"{stem}.png"

    try:
        write_figure(fig, target)
    except FigureWriteError as exc:
        print(f"  [FAILED] {target.name}\n    {exc}", flush=True)
        return [target]
    finally:
        plt.close(fig)

    print(f"  [SAVED]  {target.name}", flush=True)
    return []


def workflow_figure(dest):
    """Fig. 1. Follow the six-step Stage 2 workflow layout."""
    steps = (
        ("Aligned event pools", "Multichannel waveforms from Stage 2"),
        ("Local clustering", "Scan Gaussian bandwidths in local PC space"),
        ("Recursive splitting", "Refit and split stable branches"),
        ("Pairwise review", "Compare footprints, templates and PC overlap"),
        ("Merge or reassign", "Update pairs and flag unresolved candidates"),
        ("Candidate unit export", "Save spike times, source event IDs and templates"),
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.9), constrained_layout=True)
    renderer = fig.canvas.get_renderer()
    name_font = FontProperties(size=14, weight="bold")
    detail_font = FontProperties(size=11)

    widths = [
        renderer.get_text_width_height_descent(line, font, False)[0]
        for name, detail in steps
        for line, font in ((name, name_font), (detail, detail_font))
    ]
    width = max(widths) * 72 / fig.dpi + 20
    height, gap = 42, 15
    pitch = height + gap

    ax.set(
        xlim=(-10, width + 10),
        ylim=(-height / 2 - 5, (len(steps) - 1) * pitch + height / 2 + 5),
        aspect="equal",
    )
    ax.axis("off")

    for i, (name, detail) in enumerate(steps):
        y = (len(steps) - 1 - i) * pitch
        ax.add_patch(FancyBboxPatch(
            (0, y - height / 2),
            width, height,
            boxstyle="round,pad=0,rounding_size=7",
            facecolor="white", edgecolor="black", linewidth=1.2,
        ))
        ax.text(width / 2, y + 8, name, ha="center", va="center",
                fontproperties=name_font)
        ax.text(width / 2, y - 9, detail, ha="center", va="center",
                fontproperties=detail_font)

        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(width / 2, y - height / 2 - gap),
                xytext=(width / 2, y - height / 2),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.2),
            )

    return save_panel(fig, dest, "Fig1_workflow", "Processing workflow")


def load_pool(run, channel):
    """Read root-level scores and the displayed partition of one owner pool."""
    folder = run / "channels" / f"CH{channel}"
    meta = json.loads((folder / "run_summary.json").read_text("utf-8"))
    rows = [
        r for r in read_csv(folder / f"CH{channel}_events.csv")
        if r["status"] == "scan_cluster"
    ]
    if not rows:
        raise ValueError(f"CH{channel} has no valid root-level events.")

    ids = [r["event_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in CH{channel}_events.csv.")

    xy = np.array([[float(r["PC1"]), float(r["PC2"])] for r in rows])
    labels = np.array([int(r["local_cluster"]) for r in rows])
    return folder, meta, ids, xy, labels


def qualifying_groups(labels, minimum):
    groups, counts = np.unique(labels, return_counts=True)
    return groups[counts >= minimum]


def palette(keys):
    keys = list(dict.fromkeys(keys))
    colors = CLUSTER_COLORS
    if len(keys) > len(colors):
        colors = plt.get_cmap("turbo")(np.linspace(.06, .94, len(keys)))
    return dict(zip(keys, colors))


def scatter_clusters(ax, xy, labels, minimum, colors):
    groups = qualifying_groups(labels, minimum)
    small = ~np.isin(labels, groups)

    if small.any():
        ax.scatter(
            xy[small, 0], xy[small, 1],
            s=6, color=LIGHT_GRAY, alpha=.65,
            linewidths=0, rasterized=True,
        )

    for group in groups:
        points = xy[labels == group]
        ax.scatter(
            points[:, 0], points[:, 1],
            s=6, color=colors[int(group)], alpha=.55,
            linewidths=0, rasterized=True,
        )


def choose_scales(selected, n_large, n_all):
    """Choose illustrative scales without changing the algorithm's selection."""
    before = np.arange(selected)
    after = np.arange(selected + 1, len(n_all))

    fine = None
    if len(before):
        # Prefer the closest lower bandwidth that shows two more large groups.
        # For this CH44 run the selected count is two, so the target is four.
        target = int(n_large[selected]) + 2
        eligible = before[n_large[before] >= target]
        if len(eligible):
            fine = int(eligible[-1])
        else:
            best = int(n_large[before].max())
            fine = int(before[n_large[before] == best][-1])

    coarse = None
    if len(after):
        one_cluster = after[n_all[after] == 1]
        if len(one_cluster):
            coarse = int(one_cluster[0])
        else:
            smallest = int(n_all[after].min())
            coarse = int(after[n_all[after] == smallest][0])

    return (("A", "Fine", fine),
            ("B", "Selected", selected),
            ("C", "Coarse", coarse))


def bandwidth_figure(run, dest):
    """Fig. 2a. Three partitions of the same events with shared PC axes."""
    folder, meta, ids, xy, displayed = load_pool(run, 44)
    minimum = int(meta["minimum_candidate_size"])
    display_sigma = float(meta["display_sigma_uV"])

    with np.load(folder / "CH44_scan_labels.npz", allow_pickle=False) as data:
        sigmas = np.asarray(data["sigma_uV"], dtype=float)
        history = np.asarray(data["local_cluster"])
        scan_ids = data["event_id"].astype(str).tolist()

    if history.shape != (len(sigmas), len(scan_ids)):
        raise ValueError("Unexpected CH44 scan-label dimensions.")
    if len(set(scan_ids)) != len(scan_ids) or set(scan_ids) != set(ids):
        raise ValueError("CH44 event IDs differ between scan labels and PC scores.")

    csv_index = {event_id: i for i, event_id in enumerate(ids)}
    order = [csv_index[event_id] for event_id in scan_ids]
    xy = xy[order]

    matches = np.flatnonzero(np.isclose(sigmas, display_sigma))
    if len(matches) != 1:
        raise ValueError("Cannot identify the selected CH44 bandwidth.")
    selected = int(matches[0])
    if not np.array_equal(history[selected], displayed[order]):
        raise ValueError("Selected CH44 scan disagrees with the displayed CSV labels.")

    scan = read_csv(folder / "CH44_bandwidth_scan.csv")
    scan_sigmas = np.array([float(r["sigma_uV"]) for r in scan])
    n_all = np.array([int(r["n_clusters"]) for r in scan])
    n_large = np.array([int(r["n_at_least_50"]) for r in scan])
    if len(scan_sigmas) != len(sigmas) or not np.allclose(scan_sigmas, sigmas):
        raise ValueError("Bandwidths differ between CH44 CSV and NPZ files.")
    if minimum != 50:
        # The saved summary column is explicitly defined for 50 events.
        n_large = np.array([
            len(qualifying_groups(labels, minimum)) for labels in history
        ])

    examples = choose_scales(selected, n_large, n_all)

    tracks = {
        (int(r["step"]) - 1, int(r["local_cluster"])): int(r["track_id"])
        for r in read_csv(folder / "CH44_cluster_tracks.csv")
    }

    # Give the selected-scale clusters the first colors. Reuse colors only
    # when the sorting algorithm actually tracked a cluster across scales.
    levels = [selected] + [
        level for _, _, level in examples
        if level is not None and level != selected
    ]
    track_colors = palette(
        tracks[level, int(group)]
        for level in levels
        for group in qualifying_groups(history[level], minimum)
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.5), constrained_layout=True)
    scan_ax = axes[0, 0]
    scan_ax.plot(sigmas, n_all, color=GRAY, lw=1.6, label="All clusters")
    scan_ax.plot(sigmas, n_large, color=BLUE, lw=2,
                 label=f"Clusters with ≥{minimum} events")
    scan_ax.axvline(display_sigma, color=ORANGE, lw=1.1, ls="--")

    scan_ax.set_xscale("log")
    if np.all(n_large > 0) and np.all(n_all > 0):
        scan_ax.set_yscale("log")
        scan_ax.set_ylim(bottom=.78, top=max(n_all) * 1.22)
        ticks = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
                 if v <= max(n_all)]
        scan_ax.set_yticks(ticks, labels=[str(v) for v in ticks])
    else:
        scan_ax.set_ylim(bottom=0)
        scan_ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    scan_ax.xaxis.set_major_formatter(ScalarFormatter())
    scan_ax.set(
        title="CH44 | Bandwidth scan",
        xlabel="Gaussian bandwidth (µV)",
        ylabel="Cluster count",
    )
    scan_ax.legend(frameon=False, loc="upper right")

    for letter, _, level in examples:
        if level is None:
            continue
        color = ORANGE if level == selected else BLUE
        scan_ax.plot(sigmas[level], n_large[level], "o", ms=5, color=color)
        scan_ax.annotate(
            letter, (sigmas[level], n_large[level]),
            xytext=(0, 7), textcoords="offset points",
            ha="center", color=color, weight="bold", fontsize=10,
        )

    span = np.ptp(xy, axis=0)
    pad = np.where(span > 0, .04 * span, 1)
    lo, hi = xy.min(axis=0) - pad, xy.max(axis=0) + pad

    for ax, (letter, name, level) in zip(axes.flat[1:], examples):
        if level is None:
            ax.axis("off")
            ax.text(.5, .5, f"No {name.lower()} comparison available",
                    transform=ax.transAxes, ha="center", va="center")
            continue

        labels = history[level]
        groups = qualifying_groups(labels, minimum)
        colors = {int(g): track_colors[tracks[level, int(g)]] for g in groups}
        scatter_clusters(ax, xy, labels, minimum, colors)
        ax.set(
            title=f"{letter}  {name} | σ = {sigmas[level]:.2f} µV",
            xlabel="Local PC1", ylabel="Local PC2",
            xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]),
        )
        ax.text(
            .025, .975, f"All: {n_all[level]}   ≥{minimum} events: {len(groups)}",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=.88, pad=2),
        )
        print(
            f"  CH44 {letter} ({name}): σ={sigmas[level]:.2f} µV, "
            f"{n_all[level]} total, {len(groups)} with ≥{minimum} events."
        )

    fig.supxlabel(
        f"Same {len(xy):,} events and PC axes in A–C. "
        f"Gray points belong to clusters with fewer than {minimum} events.",
        fontsize=10,
    )
    return save_panel(fig, dest, "Fig2a_CH44_bandwidth", "CH44 | Bandwidth and local clustering")


def nine_channel_figure(run, dest):
    """Fig. 2b. Independent local PCA projections at the displayed scales."""
    fig = plt.figure(figsize=(12.0, 9.0), constrained_layout=True)
    grid = fig.add_gridspec(4, 3, height_ratios=(1, 1, 1, .09))
    minimums = set()

    for index, ch in enumerate(GRID_CHANNELS):
        row, col = divmod(index, 3)
        ax = fig.add_subplot(grid[row, col])
        _, meta, _, xy, labels = load_pool(run, ch)
        minimum = int(meta["minimum_candidate_size"])
        minimums.add(minimum)
        groups = qualifying_groups(labels, minimum)
        scatter_clusters(ax, xy, labels, minimum, palette(groups))
        sigma = float(meta["display_sigma_uV"])
        ax.set_title(f"CH{ch} | σ = {sigma:.2f} µV")
        text = f"n = {len(labels):,}   k = {len(groups)}"
        ax.text(.025, .975, text, transform=ax.transAxes, va="top", fontsize=10,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.5))

    threshold = (
        f"{next(iter(minimums))} events"
        if len(minimums) == 1 else "the channel-specific size threshold"
    )
    caption = fig.add_subplot(grid[3, :])
    caption.axis("off")
    caption.text(
        .5, .45,
        f"n = events; k = clusters reaching {threshold}. "
        "Smaller clusters are gray. Colors are local to each channel.",
        ha="center", va="center", transform=caption.transAxes, fontsize=10,
    )
    fig.supxlabel("Local PC1")
    fig.supylabel("Local PC2")
    return save_panel(fig, dest, "Fig2b_nine_channel_PCA", "Local clustering across nine owner channels")


def choose_pairs(review, units=None):
    actions = read_csv(review / "actions.csv")
    merges = [r for r in actions if r["action"] == "merged"]
    ch44_merges = [
        r for r in merges
        if r["a"].startswith("CH44_") or r["b"].startswith("CH44_")
    ]

    accepted = None
    if merges:
        action = (ch44_merges or merges)[0]
        key = action["a"], action["b"]
        accepted = next(
            (r for r in read_csv(review / "pair_decisions.csv")
             if (r["candidate_a"], r["candidate_b"]) == key
             and r["review_decision"] == "merge_candidate"),
            None,
        )
        if accepted is None:
            raise ValueError(f"Missing pairwise decision for executed merge {key}.")

    ambiguous = [
        r for r in read_csv(review / "final_pairs.csv")
        if r["review_decision"].startswith("ambiguous")
        and np.isfinite(float(r["overlap_index"]))
    ]
    unresolved = max(ambiguous,
                     key=lambda r: float(r["overlap_index"]), default=None)

    return (("Accepted merge", accepted), ("Unresolved pair", unresolved))


def recursive_tree_figure(run, dest, accepted):
    """Fig. 2c. Compact left-to-right tree with aligned terminal labels."""
    rows = read_csv(run / "channels" / "CH44" / "recursive" / "split_history.csv")
    nodes = {int(r["node"]): r for r in rows}
    children = defaultdict(list)
    roots = []

    for node, r in nodes.items():
        parent = int(r["parent"])
        if parent:
            children[parent].append(node)
        else:
            roots.append(node)
    if len(roots) != 1:
        raise ValueError("Expected one root in CH44 split_history.csv.")
    root = roots[0]

    marked = set()
    if accepted is not None:
        marked = {accepted[key] for key in ("candidate_a", "candidate_b")
                  if accepted[key].startswith("CH44_N")}

    leaves = []
    positions = {}

    def place(node, depth):
        branch_nodes = sorted(
            children[node], key=lambda child: nodes[child]["branch"] != "stable"
        )
        if branch_nodes:
            ys = [place(child, depth + 1) for child in branch_nodes]
            y = (ys[0] + ys[-1]) / 2
        else:
            y = -len(leaves)
            leaves.append(node)
        positions[node] = (depth, y)
        return y

    place(root, 0)
    if len(positions) != len(nodes):
        raise ValueError("Disconnected CH44 split history.")

    candidate_states = {"no_stable_split", "too_small_to_split"}
    retained = sum(int(nodes[n]["fitted"]) for n in leaves
                   if nodes[n]["decision"] in candidate_states)
    candidates = sum(nodes[n]["decision"] in candidate_states for n in leaves)
    small = sum(int(r["small_cluster_events"]) for r in rows)
    small += sum(int(nodes[n]["fitted"]) for n in leaves
                 if nodes[n]["decision"] == "below_minimum_size")
    edge = sum(int(r["edge_exclusions"]) for r in rows)
    total = int(nodes[root]["incoming"])
    if retained + small + edge != total:
        raise ValueError("CH44 terminal and exclusion counts do not match the input.")

    end_x = max(1, max(depth for depth, _ in positions.values()))
    for node in leaves:
        _, y = positions[node]
        positions[node] = (end_x, y)

    fig, ax = plt.subplots(
        figsize=(max(7.6, 1.65 * end_x + 3), max(3.1, .49 * len(leaves) + 1.15)),
        constrained_layout=True,
    )
    ax.axis("off")

    # All lines join parent and child nodes. The upper child is the stable
    # branch and the lower child is the remainder.
    for parent, branch_nodes in children.items():
        if not branch_nodes:
            continue
        px, py = positions[parent]
        fork_x = px + .33
        ys = [positions[c][1] for c in branch_nodes]
        ax.plot([px, fork_x], [py, py], color=GRAY, lw=1.25)
        ax.plot([fork_x, fork_x], [min(ys), max(ys)], color=GRAY, lw=1.25)
        for child in branch_nodes:
            cx, cy = positions[child]
            ax.plot([fork_x, cx], [cy, cy], color=GRAY, lw=1.25)

    for node, r in nodes.items():
        x, y = positions[node]
        count = int(r["fitted"])
        uid = f"CH44_N{node:03d}"

        if node in leaves:
            is_candidate = r["decision"] in candidate_states
            color = ORANGE if uid in marked else (BLUE if is_candidate else GRAY)
            name = f"N{node:03d}" if is_candidate else "Below minimum"
            ax.plot(x, y, marker="o", ms=4.5, color=color)
            label = f"{name}   {count:,}"
            if uid in marked:
                label += "   (Fig. 3)"
            ax.annotate(
                label, (x, y), xytext=(6, 0), textcoords="offset points",
                ha="left", va="center", color=color,
                fontsize=11, weight="bold" if uid in marked else "normal",
            )
        else:
            text = f"CH44\n{total:,}" if node == root else f"{count:,}"
            ax.text(
                x, y, text, ha="center", va="center", fontsize=11,
                bbox=dict(boxstyle="round,pad=.22", facecolor="white",
                          edgecolor="black", linewidth=.9),
            )

    ax.set_xlim(-.38, end_x + 1.35)
    ax.set_ylim(-len(leaves) + .60, .55)
    note = (
        f"{total:,} input events  |  {retained:,} in {candidates} candidates  |  "
        f"{small:,} in small clusters"
    )
    if edge:
        note += f"  |  {edge:,} at recording edges"
    fig.supxlabel(
        note + "\nA single child retains the stable core after small groups are removed.",
        fontsize=10,
    )
    return save_panel(fig, dest, "Fig2c_CH44_recursive_tree", "CH44 | Recursive cluster splitting")


def pair_figure(run, dest, pairs):
    """Fig. 3. Compare each candidate pair in PC space and across contacts."""
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(13.0, 9.6), constrained_layout=True)
    grid = fig.add_gridspec(
        4, 2,
        height_ratios=(0.11, 1.0, 0.11, 1.0),
        width_ratios=(1.0, 1.08),
    )

    for row, (decision, record) in enumerate(pairs):
        header = fig.add_subplot(grid[2 * row, :])
        header.axis("off")
        pc_ax = fig.add_subplot(grid[2 * row + 1, 0])
        wave_ax = fig.add_subplot(grid[2 * row + 1, 1])

        if record is None:
            pc_ax.axis("off")
            wave_ax.axis("off")
            header.text(
                0, .5, f"{decision} | No eligible pair in this run",
                transform=header.transAxes, va="center", fontsize=12,
            )
            continue

        a = record["candidate_a"]
        b = record["candidate_b"]
        overlap = float(record["overlap_index"])
        rms = float(record["template_rms_uV"])

        path = run / "pair_review" / f"{a}__{b}.npz"
        with np.load(path, allow_pickle=False) as data:
            xy = data["common_scores"]
            first = data["from_first"].astype(bool)
            contacts = data["channels"]
            t = data["offsets_samples"] * 1000 / float(data["fs"].item())
            wave_a = data["template_a_uV"]
            wave_b = data["template_b_uV"]

        # A shared key sits outside the data axes. Its line styles also
        # identify the waveform templates on the right.
        n_a = int(first.sum())
        n_b = int((~first).sum())
        if decision == "Accepted merge":
            row_label = "A   Accepted merge"
        elif overlap > .90 and rms >= 5:
            row_label = "B   Unresolved pair | RMS exceeds merge limit"
        else:
            row_label = "B   Unresolved pair"

        header.text(
            0, .5, row_label,
            transform=header.transAxes,
            ha="left", va="center",
            fontsize=12, fontweight="bold",
        )
        handles = [
            Line2D([], [], color=BLUE, lw=2.2, ls="-",
                   label=f"{a}  (n = {n_a:,})"),
            Line2D([], [], color=ORANGE, lw=2.2, ls="--",
                   label=f"{b}  (n = {n_b:,})"),
        ]
        header.legend(
            handles=handles, loc="center right", ncol=2,
            frameon=False, fontsize=10,
            handlelength=2.7, columnspacing=1.8, borderaxespad=0,
        )

        # Draw the larger group first so it cannot cover the smaller
        # group's points merely because it was plotted last.
        groups = sorted(
            ((first, BLUE), (~first, ORANGE)),
            key=lambda item: int(item[0].sum()),
            reverse=True,
        )
        for mask, color in groups:
            pc_ax.scatter(
                xy[mask, 0], xy[mask, 1],
                s=8, color=color, alpha=.42,
                linewidths=0, rasterized=True,
            )
        pc_ax.set(
            title=f"Common PC space | Overlap = {overlap:.3f}",
            xlabel="Common PC1",
            ylabel="Common PC2",
        )

        # Within a row, both templates and every recording contact share
        # one voltage scale. Vertical offsets separate the contacts.
        spacing = max(float(np.ptp(np.stack((wave_a, wave_b)))), 1.0) * 1.15
        baselines = np.arange(len(contacts))[::-1] * spacing

        for i, baseline in enumerate(baselines):
            wave_ax.plot(t, wave_a[i] + baseline, color=BLUE, lw=1.6)
            wave_ax.plot(t, wave_b[i] + baseline, color=ORANGE, lw=1.6, ls="--")

        wave_ax.set_yticks(baselines, labels=[f"CH{ch}" for ch in contacts])
        wave_ax.set(
            title=f"Waveform templates | RMS = {rms:.2f} µV",
            xlabel="Time from alignment (ms)",
            ylabel="Recording contact",
        )

        span = float(np.ptp(t))
        bar_height = 10 ** np.floor(np.log10(spacing / 2))
        bar_x = t[-1] + .07 * span
        wave_ax.plot([bar_x, bar_x], [0, bar_height], color="black", lw=1.7)
        wave_ax.annotate(
            f"{bar_height:g} µV", (bar_x, bar_height / 2),
            xytext=(4, 0), textcoords="offset points",
            va="center", fontsize=10,
        )
        wave_ax.set_xlim(t[0], bar_x + .22 * span)

    fig.supxlabel(
        "For spatially eligible pairs, merging requires "
        "overlap > 0.90 and template RMS < 5 µV.",
        fontsize=10,
    )
    return save_panel(fig, dest, "Fig3_pair_review", "Pairwise candidate review")


def final_figure(run, dest, units):
    """Fig. 4. Candidate status and example multichannel templates."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)
    statuses = {"distinct_within_scope": "Distinct within array",
                "ambiguous": "Ambiguous"}
    counts = [sum(r["status"] == s for r in units.values()) for s in statuses]
    total = sum(int(r["spikes"]) for r in units.values())

    ax = axes[0, 0]
    bars = ax.barh(list(statuses.values()), counts, color=[BLUE, GRAY], height=.5)
    ax.bar_label(bars, fmt="%d", padding=4, fontsize=10)
    ax.set_xlim(0, max(max(counts) * 1.18, 1))
    ax.invert_yaxis()
    ax.set(title=f"{len(units):,} candidates | {total:,} spikes",
           xlabel="Candidate units")

    examples = []
    for pool in ([u for u in units.values() if u["peak_channel"] == "44"],
                 [u for u in units.values() if u["status"] == "distinct_within_scope"],
                 [u for u in units.values() if u["status"] == "ambiguous"]):
        eligible = sorted((u for u in pool if u["unit_id"] not in examples),
                          key=lambda u: (int(u["spikes"]), u["unit_id"]))
        if eligible and len(examples) < 3:
            examples.append(eligible[(len(eligible)-1)//2]["unit_id"])
    remaining = sorted((u for u in units.values() if u["unit_id"] not in examples),
                       key=lambda u: (int(u["spikes"]), u["unit_id"]))
    while len(examples) < 3 and remaining:
        examples.append(remaining.pop((len(remaining)-1)//2)["unit_id"])
    for index, ax in enumerate(axes.flat[1:]):
        if index >= len(examples):
            ax.axis("off")
            continue
        uid = examples[index]
        record = units[uid]
        with np.load(run / "Step4_Input" / f"{uid}.npz", allow_pickle=False) as d:
            template, wave = d["template_uV"], d["waveforms_uV"]
            contacts = d["channels"]
            t = d["offsets_samples"] * 1000 / float(d["fs"].item())

        order = np.argsort(-np.ptp(template, axis=1), kind="stable")[:3]
        for idx, color in zip(order, (BLUE, ORANGE, GREEN)):
            ax.plot(t, template[idx], color=color, lw=1.7,
                    label=f"CH{contacts[idx]}")
        if len(order):
            peak = order[0]
            low, high = np.percentile(wave[:, peak, :], [10, 90], axis=0)
            ax.fill_between(t, low, high, color=BLUE, alpha=.16)

        short_id = uid.removeprefix("Set7_")
        status = statuses.get(record["status"], record["status"])
        ax.set(title=f"{short_id} | {status} | n = {int(record['spikes']):,}",
               xlabel="Time from alignment (ms)", ylabel="Filtered voltage (µV)")
        ax.legend(frameon=False, ncol=len(order) or 1, loc="best")

    fig.supxlabel(
        "Lines show mean templates. Shading shows the 10th–90th percentile "
        "on the strongest contact (blue).",
        fontsize=10,
    )
    return save_panel(fig, dest, "Fig4_array_outcomes", "Array-wide candidates and waveform templates")


def export_figures(run, dest, units, pairs):
    try:
        dest.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FigureWriteError(f"Could not create {dest}\n{exc}") from exc

    print(f"Writing figures to: {dest}", flush=True)
    workflow_figure(dest)
    bandwidth_figure(run, dest)
    nine_channel_figure(run, dest)
    recursive_tree_figure(run, dest, pairs[0][1])
    pair_figure(run, dest, pairs)
    final_figure(run, dest, units)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="Completed Stage 3 result directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Output directory. Defaults to Report_Figures inside the selected run.",
    )
    args = parser.parse_args()

    run = find_run(args.run)
    dest = (
        args.out.expanduser().resolve()
        if args.out is not None
        else run / "Report_Figures"
    )
    dest.mkdir(parents=True, exist_ok=True)

    print(f"Reading Stage 3 results from:\n{run}", flush=True)
    print(f"Overwriting figures in:\n{dest}\n", flush=True)

    records = read_csv(run / "Step4_Input" / "candidate_units.csv")
    units = {row["unit_id"]: row for row in records}
    pairs = choose_pairs(run / "pair_review")

    jobs = (
        (workflow_figure, (dest,)),
        (bandwidth_figure, (run, dest)),
        (nine_channel_figure, (run, dest)),
        (recursive_tree_figure, (run, dest, pairs[0][1])),
        (pair_figure, (run, dest, pairs)),
        (final_figure, (run, dest, units)),
    )

    # Each job returns any PNG/PDF paths that could not be replaced.
    failed = []
    for draw, arguments in jobs:
        failed.extend(draw(*arguments))

    total = len(jobs)
    print(f"\nSaved {total - len(failed)}/{total} PNG files in:\n{dest}", flush=True)

    if failed:
        print("\nThese files could not be replaced:", flush=True)
        for target in failed:
            print(f"  {target}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
