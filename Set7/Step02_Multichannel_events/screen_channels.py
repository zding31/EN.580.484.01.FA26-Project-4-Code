"""Screen completed Step 2 results for channels with many unresolved detections."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from association_qc import REASON_LABELS


STAGE = Path(__file__).resolve().parents[1]


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_channel_bars(rows, output, reason_labels):
    rows = sorted(rows, key=lambda row: int(row["channel"]))
    positions = np.arange(len(rows))
    fig, (counts, rates) = plt.subplots(2, 1, figsize=(16, 8), sharex=True,
                                       constrained_layout=True)
    bottom = np.zeros(len(rows))
    for key,label,color in [("exported","Exported representative","#165774"),
                            ("linked","Duplicate assigned to representative","#91b8cc"),
                            ("unresolved","Unresolved","#bf663e"),
                            ("not_exported","Representative excluded at alignment","#888888")]:
        values = np.array([int(r[key]) for r in rows])
        counts.bar(positions, values, bottom=bottom, width=.76, color=color, label=label)
        bottom += values
    counts.set(ylabel="Stage 1 detections", title="Outcome of every detection, by recording channel")
    counts.legend(frameon=False,ncol=2)
    base = np.zeros(len(rows))
    totals = np.array([int(r["neo"]) for r in rows])
    palette = ("#527993", "#b45838", "#a083ac", "#e1a651", "#6ca693", "#a5896d", "#696d80")
    for (key, label), color in zip(reason_labels.items(), palette):
        values = np.array([int(r[key]) for r in rows])*100
        share = np.divide(values, totals, out=np.zeros(len(rows)), where=totals>0)
        rates.bar(positions, share, bottom=base, width=.76, color=color, label=label)
        base += share
    overall = 100*sum(int(r["unresolved"]) for r in rows)/totals.sum()
    rates.axhline(overall, color="#484848", ls="--", lw=1,
                  label=f"All detections: {overall:.1f}% unresolved")
    rates.set(ylabel="Share of channel detections", xlabel="Channel number",
              ylim=(0,105), title="Unresolved detections by reason")
    rates.yaxis.set_major_formatter(PercentFormatter(100))
    rates.legend(loc="upper center", bbox_to_anchor=(.5,-.20), ncol=4, fontsize=9, frameon=False)
    rates.set_xticks(positions, [r["channel"] for r in rows], fontsize=8, rotation=90)
    for ax in (counts,rates):
        ax.spines[["top","right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.18)
        ax.margins(x=.008)
    fig.suptitle("Set 7 | Step 2 channel screening", fontweight="bold")
    fig.savefig(output/"channel_bars.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    marker = max((STAGE/"Result").glob("*/auto_complete.txt"), default=None)
    if marker is None:
        raise FileNotFoundError("找不到已完成的自动 Step 2 结果。")
    screen_run(marker.parent)


def screen_run(run):
    params = json.loads((run/"run_parameters.json").read_text("utf8"))
    reason_labels = REASON_LABELS if params.get("association_audit_version", 1) >= 2 else {
        "competing_modes": "Legacy mixed evidence category",
        "ambiguous_group": "Legacy group conflict"}
    with np.load(params["source"], allow_pickle=False) as source:
        if str(source["run_id"].item()) != params["stage1_run_id"]:
            raise ValueError("探针坐标的来源与 Step 2 结果不一致。")
        mask = source["connected"].ravel().astype(bool)
        xy = np.column_stack((source["xcoords"].ravel(),source["ycoords"].ravel()))[mask]
        coords = dict(zip(map(int, source["chanMap"].ravel()[mask]), xy.astype(float)))

    counts = {ch: Counter() for ch in coords}
    segments = defaultdict(Counter)
    with (run/"event_attribution.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ch = int(row["channel"])
            count = counts[ch]
            count["neo"] += 1
            if row["role"] == "unresolved":
                segment = row["segment_id"]
                if not segment:
                    raise ValueError("待解析检测缺少 segment_id。")
                count["unresolved"] += 1
                if row["association"] not in reason_labels:
                    raise ValueError(f"Unrecognized unresolved reason: {row['association']}")
                count[row["association"]] += 1
                segments[segment][ch] += 1
            elif row["role"] == "owner" and row["owner_status"] == "exported":
                count["exported"] += 1
            elif row["role"] == "linked":
                count["linked"] += 1
            elif row["role"] == "owner":
                count["not_exported"] += 1
            else:
                raise ValueError(f"Unknown detection role: {row['role']}")
            if row.get("decision_evidence") == "weak_voltage_path":
                count["waveform_supported_detections"] += 1
                if row["role"] == "owner":
                    count["waveform_supported_representatives"] += 1
    with (run/"array_channel_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summary = {int(r["channel"]):r for r in csv.DictReader(stream)}
    if set(summary) != set(coords) or any(
        counts[ch]["neo"] != int(r["neo_detections"]) or counts[ch]["exported"] != int(r["exported"])
        for ch,r in summary.items()
    ):
        raise ValueError("通道汇总与逐事件记录不一致。")

    rows = []
    for ch, (x,y) in sorted(coords.items()):
        c = counts[ch]
        rows.append(dict(channel=ch, x_um=x, y_um=y, neo=c["neo"], exported=c["exported"],
                         linked=c["linked"], not_exported=c["not_exported"],
                         unresolved=c["unresolved"], **{key:c[key] for key in reason_labels},
                         unresolved_rate=c["unresolved"]/c["neo"] if c["neo"] else np.nan))
        if params.get("association_audit_version", 1) >= 2:
            rows[-1].update(waveform_supported_detections=c["waveform_supported_detections"],
                            waveform_supported_representatives=c["waveform_supported_representatives"])
    active = [r for r in rows if r["neo"]]
    if not active:
        raise ValueError("当前批次没有 NEO 检测。")
    rate_cut = np.percentile([r["unresolved_rate"] for r in active],75)
    count_cut = np.median([r["unresolved"] for r in active])
    for r in rows:
        r["priority"] = bool(r["unresolved"] and r["unresolved_rate"]>=rate_cut
                             and r["unresolved"]>=count_cut)
    priority = {r["channel"] for r in rows if r["priority"]}
    output = run/"Channel_Screen"
    output.mkdir(exist_ok=True)
    plot_channel_bars(rows, output, reason_labels)
    write_table(output/"channel_screen.csv", list(rows[0]),
                sorted(rows,key=lambda r:(not r["priority"],-r["unresolved"],r["channel"])))
    selected = []
    for segment, members in sorted(segments.items()):
        hits = sorted(priority.intersection(members))
        if hits:
            selected.append(dict(segment_id=segment, priority_channels=" ".join(map(str,hits)),
                                 all_channels=" ".join(map(str,sorted(members))),
                                 detections=sum(members.values())))
    write_table(output/"priority_segments.csv", ["segment_id","priority_channels","all_channels","detections"],selected)
    print(output/"channel_bars.png")


if __name__=="__main__":
    main()
