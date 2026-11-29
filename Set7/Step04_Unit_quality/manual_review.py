"""Apply saved human review decisions without rerunning spike sorting or plots."""
import argparse
import csv
import webbrowser
from collections import defaultdict
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile


PAIR_CHOICES = ("distinct", "uncertain", "possible_duplicate", "request_reassignment", "request_merge")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, fields, rows, mode="w"):
    with path.open(mode, newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(run):
    folder = run / "Manual_Review"
    folder.mkdir(exist_ok=True)
    # Only initialize editable sheets once. Each Stage 4 run owns its own sheets.
    unit_path = folder / "unit_decisions.csv"
    if not unit_path.exists():
        rows = []
        for u in read(run / "unit_quality.csv"):
            flags = u.get("manual_review_reasons", u["review_reasons"])
            if flags:
                uid = u["unit_id"]
                rows.append(dict(unit_id=uid, flags=flags, decision="", notes="",
                                 figure=f"../Report_Figures/Unit_Review/{uid}.png"))
        write(unit_path, ["unit_id","flags","decision","notes","figure"], rows, "x")
    pair_path = folder / "pair_decisions.csv"
    if not pair_path.exists():
        rows = []
        for p in read(run / "pair_quality.csv"):
            if p.get("requires_pair_review", p["unresolved"]).lower() == "true":
                a, b = p["unit_a"], p["unit_b"]
                stem = f"../Report_Figures/Pair_Review/{a}__{b}"
                extra = stem + "_waveforms.png"
                rows.append(dict(unit_a=a, unit_b=b, overlap=p["overlap_index"],
                                 basis=p.get("stage4_basis", p["review_decision"]),
                                 stage3_action=p["review_decision"], decision="",
                                 notes="", figure=stem+".png",
                                 waveforms=extra if (folder/extra).is_file() else ""))
        write(pair_path, ["unit_a","unit_b","overlap","basis","stage3_action","decision","notes","figure","waveforms"], rows, "x")


def decisions(path, keys, allowed, expected):
    result = {}
    for row in read(path):
        key = tuple(row[k] for k in keys)
        value = row["decision"].strip().lower()
        if key in result or value not in allowed:
            raise ValueError(f"{path.name}: invalid or duplicate decision for {key}: {value!r}")
        result[key] = value
    if set(result) != expected:
        raise ValueError(f"{path.name}: IDs differ from this run's review queue")
    return result


def summarize(run):
    folder = run / "Manual_Review"
    units = read(run / "unit_quality.csv")
    expected = {(u["unit_id"],) for u in units if u.get("manual_review_reasons", u["review_reasons"])}
    ud = decisions(folder / "unit_decisions.csv", ["unit_id"],
                   {"", "accept", "exclude", "uncertain"}, expected)
    expected = {(p["unit_a"], p["unit_b"]) for p in read(run / "pair_quality.csv")
                if p.get("requires_pair_review", p["unresolved"]).lower() == "true"}
    pd = decisions(folder / "pair_decisions.csv", ["unit_a","unit_b"],
                   {"", *PAIR_CHOICES}, expected)
    neighbors = defaultdict(list)
    for (a,b), value in pd.items():
        neighbors[a].append(value)
        neighbors[b].append(value)
    rows = []
    for u in units:
        uid = u["unit_id"]
        remaining = sum(v != "distinct" for v in neighbors[uid])
        flags = u.get("manual_review_reasons", u["review_reasons"])
        if not flags and remaining == 0:
            status = "auto_pass"
        else:
            decision = ud[(uid,)]
            if decision in {"exclude", "uncertain"}:
                status = decision
            elif decision == "accept" and remaining == 0:
                status = "manual_pass"
            else:
                status = "pending_review"
        rows.append(dict(unit_id=uid, status=status, unresolved_pairs=remaining,
                         stage4_flags=flags))
    fields = ["unit_id","status","unresolved_pairs","stage4_flags"]
    write(folder / "review_status.csv", fields, rows)
    accepted = [r for r in rows if r["status"] in {"auto_pass","manual_pass"}]
    write(folder / "accepted_units.csv", fields, accepted)
    links = defaultdict(list)
    for p in read(folder / "pair_decisions.csv"):
        for uid, other in ((p["unit_a"], p["unit_b"]), (p["unit_b"], p["unit_a"])):
            link = f'<a href="{escape(p["figure"])}">{escape(other)}</a>'
            if p["waveforms"]:
                link += f' (<a href="{escape(p["waveforms"])}">voltage</a>)'
            links[uid].append(link)
    items = []
    for u in read(folder / "unit_decisions.csv"):
        uid = u["unit_id"]
        items.append(f'<tr><td><a href="{escape(u["figure"])}">{escape(uid)}</a></td>'
                     f'<td>{escape(u["flags"]).replace("|", ", ")}</td>'
                     f'<td>{", ".join(links[uid])}</td></tr>')
    page = ('<!doctype html><meta charset="utf-8"><title>Set 7 manual review</title>'
            '<style>body{font:16px system-ui;margin:2rem}td,th{padding:.55rem;text-align:left;'
            'border-bottom:1px solid #ddd}table{border-collapse:collapse}a{color:#216da1}</style>'
            '<h1>Set 7 manual review</h1><p>Open a unit for waveform, footprint, ISI and amplitude. '
            'Open a neighbor for the pair comparison.</p><table><tr><th>Unit</th>'
            '<th>Automatic flags</th><th>Neighbors for review</th></tr>' + ''.join(items) + '</table>')
    (folder / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(accepted)}/{len(rows)} units accepted in {folder}")


def review_locally(run, queue):
    folder = run / "Manual_Review"
    path = folder / f"{queue}_decisions.csv"
    rows = read(path)
    choices = ("accept", "uncertain", "exclude") if queue == "unit" else PAIR_CHOICES
    print(f"Run: {run}\nReview file: {path}")
    print("输入数字保存判定，s 暂跳，q 保存进度并退出。")
    for idx, row in enumerate(rows):
        if row["decision"].strip():
            continue
        title = row.get("unit_id") or f"{row['unit_a']} / {row['unit_b']}"
        evidence = row.get("flags") or row.get("basis") or row.get("overlap", "")
        print(f"\n[{idx + 1}/{len(rows)}] {title}   {evidence}")
        figures = [folder / row["figure"]]
        if row.get("waveforms"):
            figures.append(folder / row["waveforms"])
        for figure in figures:
            if not figure.is_file():
                raise FileNotFoundError(f"Missing review figure: {figure}. Run plot_stage4.py first.")
            print(figure.resolve())
            webbrowser.open(figure.resolve().as_uri())
        prompt = "  ".join(f"{i}: {value}" for i, value in enumerate(choices, 1))
        while True:
            value = input(f"{prompt}  s: skip  q: quit > ").strip().lower()
            if value == "q":
                return
            if value == "s":
                break
            if value not in {str(i) for i in range(1, len(choices) + 1)}:
                continue
            notes = input("备注（可直接回车）> ").strip()
            # Re-read just before saving so edits to other rows survive.
            current = read(path)
            keys = ("unit_id",) if queue == "unit" else ("unit_a", "unit_b")
            matches = [r for r in current if all(r[k] == row[k] for k in keys)]
            if len(matches) != 1 or matches[0] != row:
                raise ValueError(f"{title}: review row changed. Restart to load current decisions.")
            matches[0]["decision"] = choices[int(value) - 1]
            if notes:
                matches[0]["notes"] = notes
            with NamedTemporaryFile(dir=folder, delete=False, suffix=".tmp") as stream:
                temp = Path(stream.name)
            try:
                write(temp, current[0].keys(), current)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
            print("已保存。")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Stage 4 result folder (default: latest reviewed run)")
    parser.add_argument("--review", choices=("unit", "pair"), help="Review pending items interactively")
    args = parser.parse_args()
    run = args.run
    if run is None:
        folders = sorted((Path(__file__).resolve().parents[1]/"Result").glob("*_Set7_QC/Manual_Review"))
        if not folders:
            parser.error("Generate review figures with plot_stage4.py first")
        run = folders[-1].parent
    if args.review:
        try:
            review_locally(run, args.review)
        except (KeyboardInterrupt, EOFError):
            print("\nReview stopped.")
    summarize(run)
