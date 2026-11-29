"""Read the Set 7 stimulus log and pair its trial order with Open Ephys TTL edges."""

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
import re

import numpy as np


EVENT_DTYPE = np.dtype([
    ("timestamp", "<i8"), ("sample_position", "<i2"), ("event_type", "u1"),
    ("processor", "u1"), ("state", "u1"), ("channel", "u1"), ("recording", "<u2"),
])


@dataclass(frozen=True)
class Tone:
    stimulus_id: int
    frequency_hz: float
    attenuation_db: float
    duration_ms: float
    repetitions: int


@dataclass(frozen=True)
class Trial:
    trial_id: int
    tone: Tone
    repetition: int
    onset: int    # Whole samples relative to the first recorded continuous sample.
    offset: int


def numeric_block(text, name, ncols):
    marker = re.escape(name)
    match = re.search(r"(?ms)^[ \t]*%[ \t]*BEGIN " + marker + r"[ \t]*\n(.*?)^[ \t]*%[ \t]*END " + marker
                      + r"[ \t]*$", text)
    if not match:
        raise ValueError(f"Missing {name} table in stimuli.m")
    rows = [line.split("%", 1)[0].strip().split() for line in match[1].splitlines()]
    values = np.asarray([r for r in rows if r], dtype=float)
    if values.ndim != 2 or values.shape[1] != ncols or not np.isfinite(values).all():
        raise ValueError(f"Invalid {name} table, expected {ncols} finite numeric columns")
    return values


def window_parameter(text, key):
    match = re.search(r"(?m)^\s*x\." + key + r"\s*=\s*([\d.]+)\s*;", text)
    if not match or not np.isfinite(value := float(match[1])):
        raise ValueError(f"Missing or invalid {key} in stimuli.m")
    return value


def stimulus_log(path):
    text = path.read_text(encoding="utf-8-sig")
    conditions = numeric_block(text, "STIMULUS CH 1", 10)
    data = numeric_block(text, "DATA", 4)
    for values in (conditions[:, [0, 3]], data[:, :3]):
        if np.any(values != np.rint(values)) or np.any(values < 1):
            raise ValueError("Stimulus IDs, repetitions and log-channel numbers must be positive integers")
    tones = {int(r[0]): Tone(int(r[0]), float(r[7]), float(r[2]), float(r[9]), int(r[3]))
             for r in conditions}
    if len(tones) != len(conditions) or any(t.frequency_hz <= 0 or t.duration_ms <= 0 for t in tones.values()):
        raise ValueError("Duplicate stimulus ID or invalid tone frequency/duration")
    # Each contiguous group contains six log-channel entries for ONE presentation.
    order = []
    for key, group in groupby(data, key=lambda r: (int(r[0]), int(r[1]))):
        if {int(r[2]) for r in group} != set(range(1, 7)):
            raise ValueError(f"Incomplete Set 7 stimulus log for stimulus/repetition {key}")
        order.append(key)
    expected = {(t.stimulus_id, rep) for t in tones.values() for rep in range(1, t.repetitions + 1)}
    if len(order) != len(expected) or set(order) != expected:
        raise ValueError("Chronological presentation log disagrees with the stimulus repetition counts")
    return (tones, order, window_parameter(text, "pre_stimulus_record_time"),
            window_parameter(text, "post_stimulus_record_time"))


def read_trials(raw: Path, fs, first_sample, n_samples):
    tones, order, pre_ms, post_ms = stimulus_log(raw / "stimuli.m")
    path = raw / "Spike Data" / "all_channels.events"
    if path.stat().st_size < 1024 or (path.stat().st_size - 1024) % EVENT_DTYPE.itemsize:
        raise ValueError(f"Truncated Open Ephys event file: {path}")
    with path.open("rb") as stream:
        header = stream.read(1024).decode("ascii")
        fields = dict(re.findall(r"header\.(\w+)\s*=\s*([^;]+);", header))
        if float(fields["version"]) != 0.4 or float(fields["sampleRate"]) != fs:
            raise ValueError("Expected Open Ephys v0.4 TTLs on the Step 1 sample clock")
        events = np.fromfile(stream, dtype=EVENT_DTYPE)
    ttl = events[(events["event_type"] == 3) & (events["processor"] == 100) & (events["channel"] == 0)]
    if (len(ttl) != 2 * len(order) or len(np.unique(ttl["recording"])) != 1
            or not np.array_equal(ttl["state"], np.tile([1, 0], len(order)))
            or np.any(np.diff(ttl["timestamp"]) <= 0)):
        raise ValueError(f"Expected {len(order)} ordered rising/falling pairs from one recording on TTL 0")
    edges = ttl["timestamp"] - first_sample
    if edges[0] < 0 or edges[-1] >= n_samples:
        raise ValueError("TTL edges fall outside the Step 1 recording")
    trials = []
    for i, ((stim, rep), (onset, offset)) in enumerate(zip(order, edges.reshape(-1, 2)), start=1):
        tone = tones[stim]
        if abs(int(offset - onset) - tone.duration_ms * fs / 1000) > 3:
            raise ValueError(f"Trial {i}: TTL width differs from the logged tone duration by >3 samples")
        trials.append(Trial(i, tone, rep, int(onset), int(offset)))
    return trials, pre_ms, post_ms
