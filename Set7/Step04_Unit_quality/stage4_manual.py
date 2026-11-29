"""Build the Set 7 handoff from confirmed manual clusters, then run Stage 4 QC and plots."""
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

CODE = Path(__file__).resolve().parent
STAGE3 = CODE.parents[1] / "Set7_Stage3"
sys.path.insert(0, str(STAGE3 / "code"))


def read_manual_pool(folder, data, info, excluded, candidates):
    from pair_review import Candidate
    with (folder / "events.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    settings = json.loads((folder / "settings.json").read_text("utf-8"))
    ids, samples, scores = data["event_id"], data["final_sample"], data["scores"]
    channels, offsets = data["channels"], data["offsets_samples"]
    owner = int(channels[0])
    valid = np.isfinite(scores).all(axis=1)
    indices = np.flatnonzero(valid)
    if (settings["channel"] != f"CH{owner}" or folder.parent.name != settings["channel"]
            or Path(settings["source_run"]).resolve() != folder.parents[2].resolve()
            or [r["event_id"] for r in rows] != ids[valid].tolist()
            or not np.array_equal([float(r["final_sample"]) for r in rows], samples[valid])
            or not np.array_equal([[float(r["PC1"]), float(r["PC2"])] for r in rows], scores[valid, :2])):
        raise ValueError(f"Confirmed events and Stage 2 handoff differ: {folder}")
    labels = np.array([int(r["manual_cluster"]) for r in rows])
    if set(labels) != set(range(1, settings["k"] + 1)):
        raise ValueError(f"Invalid confirmed cluster labels: {folder}")
    if len(set(ids)) != len(ids) or any(ident in info for ident in ids):
        raise ValueError(f"Repeated event IDs: {folder}")
    for ident in ids[~valid]:
        info[ident] = (owner, "")
        excluded[ident] = "nonfinite_pc"
    waves = data["waveforms_uV"]
    core = (offsets * 1000 / float(data["fs"].item()) >= -.4) & (
            offsets * 1000 / float(data["fs"].item()) <= .6)
    for label in np.unique(labels):
        ix = indices[labels == label]
        name = f"CH{owner}_C{label:02d}"
        for ident in ids[ix]:
            info[ident] = (owner, name)
        clips = waves[ix][:, :, core]
        height = np.ptp(clips.mean(axis=0, dtype=float), axis=1)
        peak = int(height.argmax())
        noise = np.sqrt(clips[:, peak].var(axis=0, dtype=float).mean())
        selected = (height >= .2 * height[peak]) & (height > 2 * noise)
        selected[peak] = True
        candidates[name] = Candidate(name, ids[ix], samples[ix], channels[selected],
                                     int(channels[peak]), offsets)


def confirmed_inputs(results):
    source = max((r for r in results.glob("*_Set7_all63") if (r / "Manual_PCA").is_dir()),
                 default=None)
    if source is None:
        raise FileNotFoundError("No Stage 3 result contains Manual_PCA.")
    scope = json.loads((source / "Step4_Input" / "scope.json").read_text("utf-8"))
    channels = scope["compared_pools"]
    if len(set(channels)) != 63 or len(channels) != 63:
        raise ValueError("Expected a full 63-channel Set 7 run.")
    versions = {}
    for ch in channels:
        saved = sorted((source / "Manual_PCA" / f"CH{ch}").glob("*/settings.json"))
        if not saved:
            raise FileNotFoundError(f"No confirmed partition for CH{ch}")
        versions[ch] = saved[-1].parent
    return source, scope, versions


def saved_handoff(results, source, versions):
    expected = {str(ch): str(folder) for ch, folder in versions.items()}
    for run in sorted(results.glob("*_Set7_manual"), reverse=True):
        manifest = run / "manual_inputs.json"
        if not manifest.is_file():
            continue
        record = json.loads(manifest.read_text("utf-8"))
        if record.get("source_run") != str(source) or record.get("confirmed_versions") != expected:
            continue
        handoff = run / "Step4_Input"
        units = handoff / "candidate_units.csv"
        if not all(p.is_file() for p in (units, handoff/"scope.json", run/"pair_review"/"final_pairs.csv")):
            continue
        with units.open(newline="") as stream:
            ids = [r["unit_id"] for r in csv.DictReader(stream)]
        if ids and all((handoff / f"{uid}.npz").is_file() for uid in ids):
            return run
    return None


def build_handoff(results, source, scope, versions):
    from stage3 import INPUT_DIR, MIN_SIZE, refit_node, scan_bandwidths, stage2
    from pair_review import finalize_array
    with np.load(stage2.SOURCE) as raw:
        if (str(raw["run_id"].item()) != scope["stage1_run_id"]
                or float(raw["fs"].item()) != scope["sampling_rate_Hz"]):
            raise ValueError("Stage 1 recording differs from the reviewed run.")
    info, excluded, candidates = {}, {}, {}
    for ch, folder in versions.items():
        with np.load(INPUT_DIR / f"CH{ch}_pooled.npz", allow_pickle=False) as data:
            if (str(data["stage1_run_id"].item()) != scope["stage1_run_id"]
                    or float(data["fs"].item()) != scope["sampling_rate_Hz"]):
                raise ValueError(f"Stage 2 recording differs for CH{ch}")
            read_manual_pool(folder, data, info, excluded, candidates)
    provenance = dict(source_run=str(source), confirmed_clusters=len(candidates),
                      confirmed_versions={ch: str(p) for ch, p in versions.items()})
    target = results / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f_Set7_manual")
    with TemporaryDirectory(dir=results) as temporary:
        out = Path(temporary) / "Set7"
        out.mkdir()
        finalize_array(out, versions, stage2, refit_node, scan_bandwidths, False, MIN_SIZE,
                       manual_inputs=(info, excluded, candidates))
        (out / "manual_inputs.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        out.rename(target)
    return target


def main():
    results = STAGE3 / "Result"
    source, scope, versions = confirmed_inputs(results)
    target = saved_handoff(results, source, versions)
    if target is None:
        target = build_handoff(results, source, scope, versions)
    else:
        print("Reusing saved cross-channel merge.", flush=True)
    print(f"Manual Stage 3 handoff: {target}", flush=True)
    subprocess.run([sys.executable, str(CODE / "stage4.py"), "--stage3-run", str(target),
                    "--plot"], check=True)


if __name__ == "__main__":
    main()
