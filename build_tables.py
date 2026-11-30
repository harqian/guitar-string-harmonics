"""turn out/results/*.json into the per-set tables (plucks, relative amplitudes long, means, noise log)"""
import glob, json, os, re
OUT = os.environ.get("OUT_DIR", "out")
import numpy as np
import pluck_lib as P

SET_ORDER = ["ej10", "ej11", "ej12", "ej13", "ej16", "nb"]
WEAK_RING_DB = 20.0
F0_OFF_CENTS = 40.0


def load_records():
    records = []
    for path in sorted(glob.glob(f"{OUT}/results/*.json")):
        data = json.load(open(path))
        records += data["records"]
    return records


def enrich(records):
    by_track = {}
    for record in records:
        if "f0" in record:
            by_track.setdefault((record["project"], record["track"]), []).append(record)
    track_median = {key: float(np.median([r["f0"] for r in group])) for key, group in by_track.items()}
    open_median = {}
    for (project, track), median in track_median.items():
        if track == "Audio 1":
            open_median[project] = median
    for record in records:
        if "f0" not in record:
            record["usable"] = False
            continue
        key = (record["project"], record["track"])
        median = track_median[key]
        note, cents = P.nearest_note(median)
        record["track_note"] = note
        record["f0_off_cents"] = float(1200 * np.log2(record["f0"] / median))
        record["f0_consistent"] = abs(record["f0_off_cents"]) <= F0_OFF_CENTS
        record["cents_from_note"] = float(cents)
        open_f0 = open_median.get(record["project"])
        record["semitones_above_open"] = float(12 * np.log2(median / open_f0)) if open_f0 else None
        record["noise_burst_count"] = len(record["bursts"])
        record["noisy"] = bool(record["bursts"] or record["other_events_in_window"])
        record["weak_ring"] = record["ring_snr_db"] < WEAK_RING_DB
        reasons = []
        for burst in record["bursts"]:
            reasons.append(f"burst {burst['time']:.2f}s into window ({burst['median_rise_db']:+.0f} dB, {burst['bin_fraction'] * 100:.0f}% of bins)")
        for event in record["other_events_in_window"]:
            reasons.append(f"another pluck/tap at project time {event:.2f}s")
        record["noise_reason"] = "; ".join(reasons)
        record["usable"] = True
    return records


def string_number(project):
    return int(re.search(r"_(\d+)", project).group(1))


def mark_retriggers(records):
    by_track = {}
    for record in records:
        by_track.setdefault((record["project"], record["track"]), []).append(record)
    for group in by_track.values():
        group.sort(key=lambda r: r["onset"])
        for previous, current in zip(group, group[1:]):
            current["retrigger"] = current["onset"] <= previous["window_end"]
        group[0]["retrigger"] = False
    for record in records:
        record.setdefault("retrigger", False)
        if record.get("usable") and record["retrigger"]:
            record["noisy"] = True
            record["noise_reason"] = ("overlaps the previous pluck's window (onset within 3.1 s of it); " + record["noise_reason"]).strip("; ")


def clean(record):
    """in the means: usable, no noise, not a retrigger, fundamental agrees with the track"""
    return record.get("usable") and not record["noisy"] and record["f0_consistent"]


PLUCK_HEADER = ["project file", "string", "track", "pluck", "onset (s)", "window start (s)", "window end (s)", "note", "f0 (Hz)",
                "cents off note", "semitones above open string", "ring SNR (dB)", "tonality (dB)", "NOISE", "noise detail",
                "bursts in window", "weakest-to-strongest burst: strongest rise (dB)", "weak ring (<20 dB)", "f0 off track median (>40 cents)",
                "added by tonality rule", "spectrum file"] + [f"rel amp n={n}" for n in range(1, 11)]
LONG_HEADER = ["project file", "string", "track", "pluck", "NOISE", "f0 (Hz)", "n", "expected (Hz)", "measured (Hz)", "deviation (Hz)",
               "level (dB)", "dB below fundamental", "relative amplitude", "B"]
NOISE_HEADER = ["project file", "string", "track", "pluck", "kind", "time into window (s)", "project time (s)", "median bin rise (dB)",
                "bins risen (%)", "frames"]


def pluck_rows(records):
    rows = []
    for r in sorted(records, key=lambda r: (string_number(r["project"]), r["project"], r["track"], r["pluck"])):
        if not r.get("usable"):
            rows.append([r["project_file"], string_number(r["project"]), r["track"], r["pluck"], round(r["onset"], 3), round(r["window_start"], 3),
                         round(r["window_end"], 3), "", "", "", "", round(r["ring_snr_db"], 1), "", "", "window runs past the end of the recording; not analysed"])
            continue
        rows.append([r["project_file"], string_number(r["project"]), r["track"], r["pluck"], round(r["onset"], 3), round(r["window_start"], 3),
                     round(r["window_end"], 3), r["track_note"], round(r["f0"], 2), round(r["cents_from_note"]), 
                     None if r["semitones_above_open"] is None else round(r["semitones_above_open"], 2), round(r["ring_snr_db"], 1),
                     round(r["tonality_db"]), "NOISY" if r["noisy"] else "clean", r["noise_reason"], r["noise_burst_count"],
                     round(max([b["median_rise_db"] for b in r["bursts"]], default=0), 1) if r["bursts"] else "",
                     "yes" if r["weak_ring"] else "", "yes" if not r["f0_consistent"] else "", "yes" if r["recovered"] else "", r["spectrum_file"]]
                    + [round(h["relative_amplitude"], 4) for h in r["harmonics"]])
    return rows


def long_rows(records):
    rows = []
    for r in sorted(records, key=lambda r: (string_number(r["project"]), r["project"], r["track"], r["pluck"])):
        if not r.get("usable"):
            continue
        for h in r["harmonics"]:
            rows.append([r["project_file"], string_number(r["project"]), r["track"], r["pluck"], "NOISY" if r["noisy"] else "clean", round(r["f0"], 2),
                         h["n"], round(h["expected_hz"], 2), round(h["measured_hz"], 2), round(h["deviation_hz"], 2), round(h["level_db"], 2),
                         round(h["db_below_fundamental"], 2), round(h["relative_amplitude"], 4), float(f"{h['inharmonicity_b']:.4g}")])
    return rows


def noise_rows(records):
    rows = []
    for r in sorted(records, key=lambda r: (string_number(r["project"]), r["project"], r["track"], r["pluck"])):
        if not r.get("usable"):
            continue
        for b in r["bursts"]:
            rows.append([r["project_file"], string_number(r["project"]), r["track"], r["pluck"], "broadband burst", round(b["time"], 2),
                         round(r["window_start"] + b["time"], 2), round(b["median_rise_db"], 1), round(b["bin_fraction"] * 100), b["frames"]])
        for event in r["other_events_in_window"]:
            rows.append([r["project_file"], string_number(r["project"]), r["track"], r["pluck"], "another pluck/tap (envelope detector)",
                         round(event - r["window_start"], 2), event, "", "", ""])
        if r["retrigger"]:
            rows.append([r["project_file"], string_number(r["project"]), r["track"], r["pluck"], "this pluck starts inside the previous pluck's window",
                         "", round(r["onset"], 2), "", "", ""])
    return rows


def mean_rows(records):
    groups = {}
    for r in records:
        if clean(r):
            groups.setdefault((string_number(r["project"]), r["project"], r["track"]), []).append(r)
    header = ["string", "project file", "track", "note", "clean plucks", "of plucks"] + [f"mean rel amp n={n}" for n in range(2, 11)] + [f"sd n={n}" for n in range(2, 11)]
    rows = []
    totals = {}
    for r in records:
        if r.get("usable"):
            totals[(string_number(r["project"]), r["project"], r["track"])] = totals.get((string_number(r["project"]), r["project"], r["track"]), 0) + 1
    for key in sorted(groups):
        group = groups[key]
        matrix = np.array([[h["relative_amplitude"] for h in r["harmonics"]] for r in group])
        means = matrix[:, 1:].mean(0)
        sds = matrix[:, 1:].std(0, ddof=1) if len(group) > 1 else np.full(9, np.nan)
        rows.append([key[0], group[0]["project_file"], key[2], group[0]["track_note"], len(group), totals[key]] +
                    [round(float(x), 4) for x in means] + ["" if np.isnan(x) else round(float(x), 4) for x in sds])
    return header, rows
