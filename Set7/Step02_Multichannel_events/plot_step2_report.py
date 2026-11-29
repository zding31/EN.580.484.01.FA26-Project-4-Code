"""Create report PNGs from one completed Step 2 run, without rerunning sorting."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from association_qc import REASON_LABELS
from stage2_report import draw_workflow


RESULT = Path(__file__).resolve().parents[1] / "Result"
BLUE, ORANGE = "#216da1", "#a64424"
TARGET_COLOR = "#71578c"
COLORS = ("#527993", "#b45838", "#a083ac", "#e1a651", "#6ca693", "#a5896d", "#696d80")
FOCUS_CHANNELS = (32, 36, 44, 46)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def report_channels(run):
    channels = sorted(records(run/"Channel_Screen"/"channel_screen.csv"), key=lambda r: int(r["channel"]))
    summary = {r["channel"]: r for r in records(run/"array_channel_summary.csv")}
    for r in channels:
        ch = r["channel"]
        if "finite_pca_events" in summary[ch]:
            usable = int(summary[ch]["finite_pca_events"])
        else:
            # Older completed runs store the PC scores only in their own handoff.
            with np.load(run/"Step3_Input"/f"CH{ch}_pooled.npz", allow_pickle=False) as pool:
                scores = pool["scores"]
                if scores.shape != (int(r["exported"]), 3):
                    raise ValueError(f"CH{ch}: inconsistent PCA dimensions in saved handoff")
                usable = int(np.isfinite(scores).all(axis=1).sum())
        if not 0 <= usable <= int(r["exported"]):
            raise ValueError(f"CH{ch}: invalid number of usable PCA events")
        r["finite_pca_events"] = usable
    return channels


def save(fig, path):
    # Match the inward ticks used on Step 1's waveform and detection panels.
    for ax in fig.axes:
        if ax.axison and ax.get_label() != "<colorbar>":
            ax.tick_params(direction="in", top=True, right=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def legend_row(fig, slot, handles, labels, columns):
    ax = fig.add_subplot(slot)
    ax.set_axis_off()
    if handles:
        ax.legend(handles, labels, loc="center", ncol=columns, frameon=False,
                  columnspacing=1.5, handlelength=1.5)


def workflow(out, params):
    steps = [("Stage 1 detections", "NEO times and filtered voltage"),
             ("Local voltage extrema", "Find strong peaks and troughs on neighboring contacts"),
             ("Event reconstruction", "Group triggers by mode, timing and voltage footprint")]
    if "second_ring_applied" in params:
        detail = "Attach links with a continuous voltage path" if params["second_ring_applied"] else "Record supported links for validation"
        steps.append(("Second-ring review", detail))
    steps.extend([("Multichannel waveform", "Save synchronous traces around one event time"),
                  ("Alignment and PCA", f"Selected landmark: {params['selected_method']} | export to Step 3")])
    draw_workflow(steps, out/"Fig1_workflow.png")


def channel_outcomes(out, channels):
    fig = plt.figure(figsize=(13.2, 7.8), constrained_layout=True)
    grid = fig.add_gridspec(4, 2, height_ratios=(3.3, .38, 2.9, .66))
    ax = fig.add_subplot(grid[0, :])
    bx = fig.add_subplot(grid[2, 0])
    cx = fig.add_subplot(grid[2, 1])
    ids = np.array([int(r["channel"]) for r in channels])
    total = np.array([int(r["neo"]) for r in channels])
    base = np.zeros_like(total)
    for key, label, color in (("exported", "Exported representative", BLUE),
                              ("linked", "Linked to another representative", "#91b8cc"),
                              ("not_exported", "Excluded at alignment", "#676767"),
                              ("unresolved", "Unresolved", ORANGE)):
        n = np.array([int(r[key]) for r in channels])
        ax.bar(ids, n, bottom=base, width=.82, label=label, color=color)
        base += n
    if not np.array_equal(base, total):
        raise ValueError("Channel outcomes do not account for all Stage 1 detections")
    ax.set_title("A   Outcome of each channel’s detections", loc="left")
    ax.set(ylabel="NEO detections", xlabel="Recording channel")
    ax.set_xticks(np.unique(np.r_[ids[0], ids[ids % 4 == 0], ids[-1]]))
    ax.set_xlim(ids[0] - .8, ids[-1] + .8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    legend_row(fig, grid[1, :], *ax.get_legend_handles_labels(), columns=4)

    lowest = sorted(channels, key=lambda r: (r["finite_pca_events"], int(r["channel"])))[:6]
    positions = np.arange(len(lowest))
    usable = [r["finite_pca_events"] for r in lowest]
    bars = bx.barh(positions, usable, color=BLUE, height=.65)
    bx.set_yticks(positions, [f"CH{r['channel']}  ({int(r['neo']):,})" for r in lowest])
    bx.invert_yaxis()
    bx.bar_label(bars, padding=4, fontsize=10)
    bx.set(xlim=(0, max(1, max(usable)) * 1.20), xlabel="Events with three finite PC scores",
           ylabel="Channel (NEO detections)")
    bx.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    bx.set_title("B   Smallest channel pools for Step 3", loc="left")

    selected = [r for r in channels if int(r["channel"]) in FOCUS_CHANNELS]
    groups = [channels] + [[r] for r in selected]
    denom = np.array([sum(int(r["neo"]) for r in g) for g in groups])
    unresolved = np.array([sum(int(r["unresolved"]) for r in g) for g in groups])
    counted = np.zeros_like(denom)
    base = np.zeros(len(groups))
    for (key, label), color in zip(REASON_LABELS.items(), COLORS):
        n = np.array([sum(int(r[key]) for r in g) for g in groups])
        share = np.divide(100 * n, denom, out=np.zeros(len(n)), where=denom > 0)
        if n.any():
            cx.bar(np.arange(len(groups)), share, bottom=base, color=color, label=label, width=.63)
        counted += n
        base += share
    if not np.array_equal(counted, unresolved):
        raise ValueError("Reason counts do not match the unresolved detection totals")
    cx.set_xticks(range(len(groups)), ["All contacts"] + [f"CH{r['channel']}" for r in selected])
    cx.set_title("C   Why detections remain unresolved", loc="left")
    cx.set(ylabel="Share of NEO detections (%)", ylim=(0, 108), yticks=range(0, 101, 25))
    for j, pct in enumerate(base):
        cx.annotate(f"{pct:.1f}%" if denom[j] else "n/a", (j, pct), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=10)
    legend_row(fig, grid[3, :], *cx.get_legend_handles_labels(), columns=3)
    fig.suptitle("Set 7  |  Stage 2 detection outcomes")
    save(fig, out/"Fig2_channel_outcomes.png")


def waveform_examples(run, out, params, channels, reviews):
    # Select a median-amplitude trigger within each specified channel/category.
    # The example therefore does not depend on the display order or the largest spike.
    cases = defaultdict(list)
    supported = {(int(r["channel"]), int(r["stage1_event_row"])):r for r in reviews
                 if r["outcome"] == "second_ring_supported"}
    for r in records(run/"event_attribution.csv"):
        c = int(r["channel"])
        e = c, int(r["stage1_event_row"])
        if c == 44 and r["association"] == "owner" and r["owner_status"] == "exported":
            cases["Accepted multichannel event"].append(r)
        if c in (36,46):
            if e in supported:
                label = "Applied second-ring link" if supported[e]["applied"] == "True" else "Proposed second-ring link"
                cases[label].append(r)
            elif r["association"] == "no_proto_with_neighbor":
                cases["No first-ring center"].append(r)
        if c == 32 and r["association"] == "competing_modes":
            cases["Competing modes"].append(r)
    if any(k in cases for k in ("Applied second-ring link","Proposed second-ring link")):
        cases.pop("No first-ring center",None)
    order = ("Accepted multichannel event","Applied second-ring link","Proposed second-ring link",
             "No first-ring center","Competing modes")
    chosen = []
    for label in order:
        if label in cases:
            pool = sorted(cases[label], key=lambda r:float(r["peak_abs_uV"]))
            chosen.append((label,pool[(len(pool)-1)//2]))
    if not chosen:
        return
    xy = {int(r["channel"]):np.array([float(r["x_um"]),float(r["y_um"])]) for r in channels}
    source = Path(params["source"])
    if not source.is_file():
        source = RESULT.parents[1]/"Set7_Stage1"/"Result"/"Step2_Input"/"set7_stage1.npz"
    def target_id(r):
        review = supported.get((int(r["channel"]), int(r["stage1_event_row"])))
        return review["target_event_id"] if review else r["event_id"]

    members = {event_id: set() for _, r in chosen if (event_id := target_id(r))}
    for r in records(run/"event_attribution.csv"):
        if r["event_id"] in members:
            members[r["event_id"]].add(int(r["channel"]))
    fig = plt.figure(figsize=(max(6, 4.6 * len(chosen)), 5.1), constrained_layout=True)
    grid = fig.add_gridspec(2, len(chosen), height_ratios=(1, .12))
    axes = [fig.add_subplot(grid[0, j]) for j in range(len(chosen))]
    with np.load(source,allow_pickle=False) as data:
        if str(data["run_id"].item()) != params["stage1_run_id"]:
            raise ValueError("Stage 1 waveform source and Step 2 run do not match")
        fs = int(params["fs"])
        for panel_index, (ax, (label, r)) in enumerate(zip(axes, chosen)):
            panel = chr(ord("A") + panel_index)
            c,t = int(r["channel"]),int(r["neo_sample"])
            near = sorted((k for k in xy if k!=c and np.linalg.norm(xy[k]-xy[c])<=params["radius_um"]),
                          key=lambda k:(np.linalg.norm(xy[k]-xy[c]),k))
            review = supported.get((c,int(r["stage1_event_row"])))
            outer = []
            if review:
                outer = [int(hit.split("@")[0]) for hit in review["outer_extrema"].split()]
            target = target_id(r)
            target_owner = [int(target.split(":")[0].removeprefix("CH"))] if target else []
            # Keep the target owner visible even when the seven-trace panel is full.
            contacts = list(dict.fromkeys([c, *target_owner, *outer, *sorted(members.get(target, ())), *near]))
            contacts = contacts[:7]
            contacts.sort(key=lambda k:(xy[k][1],xy[k][0]))
            indices = np.arange(max(0,t-round(.0005*fs)),min(int(data["n_samples"].item()),t+round(.0015*fs)+1))
            waves = [data[f"filtered_uV_CH{k}"][indices] for k in contacts]
            step = max(1.,2.1*max(np.max(np.abs(w)) for w in waves))
            for j,(k,w) in enumerate(zip(contacts,waves)):
                y = w-j*step
                color = TARGET_COLOR if review and k in target_owner else BLUE
                ax.plot((indices-t)*1000/fs, y, color=ORANGE if k==c else color, lw=1.3)
                ts = data[f"events_CH{k}"]["neo_sample"]
                marks = ts[ts.searchsorted(indices[0]):ts.searchsorted(indices[-1],side="right")]
                ax.plot((marks-t)*1000/fs,y[marks-indices[0]],"ko",ms=3.5)
                if review:
                    for hit in review["outer_extrema"].split():
                        ch, sample = map(int,hit.split("@"))
                        if ch==k and indices[0]<=sample<=indices[-1]:
                            ax.plot((sample-t)*1000/fs,y[sample-indices[0]],"D",mfc="white",mec=ORANGE,ms=5)
            ax.axvline(0,color=".55",ls="--",lw=.8)
            ax.set(yticks=-step*np.arange(len(contacts)),yticklabels=[f"CH{k}" for k in contacts],
                   xlabel="Time from focal NEO trigger (ms)",
                   ylabel=f"Baseline spacing ({step:.0f} µV)")
            ax.set_title(f"{panel}   CH{c}  |  {label}", loc="left")
    legend = [Line2D([],[],color=ORANGE,label="Focal contact"), Line2D([],[],color=BLUE,label="Other contact"),
              Line2D([],[],ls="",marker="o",color="black",label="NEO trigger")]
    if any("second-ring" in label for label,_ in chosen):
        legend.append(Line2D([], [], color=TARGET_COLOR, label="Second-ring target owner"))
        legend.append(Line2D([],[],ls="",marker="D",mfc="white",mec=ORANGE,label="Outer strong extremum"))
    legend_row(fig, grid[1, :], legend, [item.get_label() for item in legend], columns=min(len(legend), 2*len(chosen)))
    fig.suptitle("Set 7 | Representative multichannel waveforms")
    save(fig,out/"Fig3_event_examples.png")
    with (out/"Fig3_examples.csv").open("w",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["example","channel","stage1_event_row","neo_sample","event_id","segment_id","proposed_or_applied_target"])
        for label,r in chosen:
            review = supported.get((int(r["channel"]),int(r["stage1_event_row"])),{})
            writer.writerow([label,r["channel"],r["stage1_event_row"],r["neo_sample"],r["event_id"],r["segment_id"],review.get("target_event_id","")])


def review_figure(out, reviews, channels, applied):
    labels = {"no_center":"No outer center","multiple_or_unstable":"Multiple or unstable centers",
              "target_unresolved":"Target unresolved","contact_already_present":"Contact already assigned",
              "outside_event_window":"Outside event window","competing_same_contact":"Same-contact competition",
              "joint_span_conflict":"Combined span too wide","no_common_voltage_path":"No common voltage path",
              "second_ring_supported":"Waveform-supported link"}
    counts, supported = Counter(), Counter()
    for r in reviews:
        outcome = r["outcome"]
        counts[outcome] += 1
        if outcome == "second_ring_supported":
            if r["applied"] != str(applied):
                raise ValueError("Second-ring review and run parameters disagree on application")
            supported[int(r["channel"])] += 1
    keys = sorted(counts, key=counts.get)
    fig = plt.figure(figsize=(13, 5.4), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1, .12))
    ax = fig.add_subplot(grid[0, 0])
    bx = fig.add_subplot(grid[0, 1])
    bars = ax.barh([labels[k] for k in keys],[counts[k] for k in keys],
                   color=[BLUE if k=="second_ring_supported" else "#aebdc5" for k in keys])
    ax.bar_label(bars, padding=4, fmt="%d", fontsize=10)
    ax.margins(x=.14)
    ax.set_xlabel("Reviewed NEO detections")
    ax.set_title(f"A   Review outcomes (n = {len(reviews):,})", loc="left")

    groups = [channels] + [[r] for r in channels if int(r["channel"]) in FOCUS_CHANNELS]
    total = np.array([sum(int(r["neo"]) for r in g) for g in groups])
    saved = np.array([sum(int(r["unresolved"]) for r in g) for g in groups])
    links = np.array([sum(supported[int(r["channel"])] for r in g) for g in groups])
    first_ring = saved + links if applied else saved
    after_review = first_ring - links
    if (first_ring > total).any() or (after_review < 0).any():
        raise ValueError("Second-ring links are inconsistent with channel detection totals")
    names = ["All contacts"] + [f"CH{g[0]['channel']}" for g in groups[1:]]
    y = np.arange(len(groups))
    before_label = "Before second-ring links" if applied else "Saved result (first ring)"
    after_label = "Saved result (links applied)" if applied else "If proposed links were applied"
    for values, offset, color, label in ((first_ring, -.20, BLUE, before_label),
                                         (after_review, .20, ORANGE, after_label)):
        pct = np.divide(100. * values, total, out=np.full(len(total), np.nan), where=total > 0)
        bars = bx.barh(y + offset, pct, height=.36, color=color, label=label)
        bx.bar_label(bars, labels=[f"{p:.1f}%" if np.isfinite(p) else "" for p in pct],
                     padding=3, fontsize=10)
    for i in np.flatnonzero(total == 0):
        bx.text(1, y[i], "No NEO detections", va="center", fontsize=10)
    bx.set_yticks(y, names)
    bx.invert_yaxis()
    bx.set(xlabel="Unresolved share of all NEO detections (%)", xlim=(0, 116), xticks=range(0, 101, 25))
    bx.set_title("B   Unresolved detections by channel", loc="left")
    legend_row(fig, grid[1, :], *bx.get_legend_handles_labels(), columns=2)
    fig.suptitle("Set 7  |  Second-ring review")
    save(fig,out/"Fig4_second_ring_review.png")


def alignment_figure(run, out, params):
    ranks = list(records(run/"alignment_selection.csv"))
    pool = run/"Step3_Input"/"CH44_pooled.npz"
    if not pool.is_file():
        return
    with np.load(pool,allow_pickle=False) as data:
        pc = data["scores"][:,:2]
        variance = data["explained_percent"]
    pc = pc[np.isfinite(pc).all(axis=1)]
    if not len(pc) or len(variance)<2:
        return
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4.6),constrained_layout=True)
    names = {"peak":"Positive peak","trough":"Negative trough","curvature_center":"Curvature center",
             "rising_crossing":"Rising crossing"}
    ranks.sort(key=lambda r:float(r["mean_within_channel_rank"]))
    values = [float(r["mean_within_channel_rank"]) for r in ranks]
    bars = ax.barh([names.get(r["method"],r["method"]) for r in ranks],values,
                   color=[ORANGE if r["method"]==params["selected_method"] else BLUE for r in ranks])
    ax.invert_yaxis()
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    ax.set_title("A   Alignment landmark", loc="left")
    ax.set(xlabel="Mean held-out RMS rank (lower is better)",xlim=(0,len(ranks)+.4))
    counts = bx.hexbin(pc[:,0],pc[:,1],gridsize=48,mincnt=1,bins="log",cmap="Blues")
    fig.colorbar(counts,ax=bx,label="Events per bin")
    bx.set_title(f"B   CH44  |  {len(pc):,} aligned events", loc="left")
    bx.set(xlabel=f"PC1 ({variance[0]:.1f}%)", ylabel=f"PC2 ({variance[1]:.1f}%)")
    fig.suptitle("Set 7 | Alignment and features passed to Step 3")
    save(fig,out/"Fig3b_alignment_and_PCA.png")


def validation_figure(out, path, fs):
    rows = [r for r in records(path) if r["rule"] in ("waveform_supported","second_ring_supported")]
    if not any(r["rule"]=="second_ring_supported" for r in rows):
        return
    fig = plt.figure(figsize=(12, 4.7), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1, .12))
    axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    for ax,(metric,title,n_sources) in zip(axes,[("sources_split","A   Single waveform split",1),
            ("groups_mixing_two_sources","B   Two waveforms merged",2),("unresolved_neo","C   Unresolved triggers",2)]):
        subset = [r for r in rows if int(r["planted_waveforms"])==n_sources]
        lags = sorted({int(r["lag_samples"] or 0) for r in subset})
        for j,(rule,label,color) in enumerate([("waveform_supported","First ring",BLUE),
                                               ("second_ring_supported","With second ring",ORANGE)]):
            rates,ns = [],[]
            for lag in lags:
                group = [r for r in subset if r["rule"]==rule and int(r["lag_samples"] or 0)==lag]
                ns.append(len(group))
                rates.append(100*np.mean([int(r[metric])>0 for r in group]) if group else np.nan)
            ax.bar(np.arange(len(lags))+(j-.5)*.36,rates,width=.36,label=label,color=color)
        ax.set_xticks(range(len(lags)),[("Single" if n_sources==1 else f"{1000*lag/fs:.2f}")+f"\n(n={n})" for lag,n in zip(lags,ns)])
        ax.set_title(title, loc="left")
        ax.set(ylabel="Trials (%)",ylim=(0,105),xlabel="Control" if n_sources==1 else "Planted lag (ms)")
    legend_row(fig, grid[1, :], *axes[0].get_legend_handles_labels(), columns=2)
    fig.suptitle("Set 7 | Paired controls with known NEO trigger times")
    save(fig,out/"Fig5_association_controls.png")


def main(run=None):
    if run is None:
        marker = max((m for m in RESULT.glob("*/auto_complete.txt") if (m.parent/"Event_Waveforms").is_dir()),default=None)
        if marker is None:
            raise FileNotFoundError("No completed Step 2 run with event waveforms")
        run = marker.parent
    if not (run/"auto_complete.txt").is_file():
        raise ValueError("Select a completed timestamped Step 2 run")
    params = json.loads((run/"run_parameters.json").read_text("utf8"))
    channels = report_channels(run)
    out = run/"Report_Figures"
    out.mkdir(exist_ok=True)
    reviews = list(records(run/"second_ring_review.csv")) if (run/"second_ring_review.csv").is_file() else []
    workflow(out,params)
    channel_outcomes(out,channels)
    waveform_examples(run,out,params,channels,reviews)
    alignment_figure(run,out,params)
    if reviews:
        review_figure(out, reviews, channels, params["second_ring_applied"])
    controls = run/"association_injection_controls.csv"
    if controls.is_file():
        validation_figure(out,controls,params["fs"])
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,help="Completed run directory (default: latest compatible run)")
    main(parser.parse_args().run)
