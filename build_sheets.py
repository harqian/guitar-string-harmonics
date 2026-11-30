"""create one google sheet per string set and fill its tabs from out/results"""
import json, subprocess, sys, os, csv
import numpy as np
import build_tables as T

ACCOUNT = os.environ["GOG_ACCOUNT"]  # google account the gog command line tool writes the sheets as
METHOD = [
    ["how this sheet was made (11/27)"],
    [""],
    ["spectrum", "Audacity 3.7.3 Plot Spectrum, algorithm Spectrum, Hann window, size 131072, recomputed in python with Audacity's own algorithm (source SpectrumAnalyst.cpp). checked against 138 real Audacity exports from 11/9: within 0.004 dB below 60 dB under the peak, same as the old claude.ai check."],
    ["window", "one spectrum per pluck, from onset + 0.1 s to onset + 3.1 s (3 s = one 131072-sample block, weighted to the middle, about 1.6 s after onset)."],
    ["pluck onset", "5 ms max-abs envelope. a pluck starts when the envelope rises above 25% of the track's loudest sample after having been below 8% of it. onset = first sample at or above 10% of that pluck's local peak (search from 50 ms before to 100 ms after the crossing)."],
    ["ring check", "an onset counts as a pluck when the string is still ringing: rms from 0.3 to 1.3 s after the onset must be 15 dB or more above the quietest tenth of the track (0.5 s rms blocks). added 11/27: a loud onset (50% of track peak) that rings 12 dB or more above the floor and has a strong spectral line (65 dB above the median bin) is also kept, marked 'added by tonality rule'."],
    ["relative amplitude", "your sheet's method: fundamental = loudest bin within 6% of the estimated f0 (estimate = harmonic sum over 70-700 Hz). harmonic n = loudest bin within 6% of n*f0, never wider than f0/2 so it cannot grab the next harmonic. dB below fundamental = level(n) - level(1). relative amplitude = 10^(dB/20). B = ((measured/(n*f0))^2 - 1)/n^2."],
    ["NOISE", "a pluck is NOISY when its analysis window contains (a) a broadband burst: in a 2048-sample Hann spectrogram (hop 512) at least 30% of the bins in 300-5000 Hz or 300-16000 Hz rise 6 dB or more above that bin's median over the 81 ms that ended 35 ms earlier; (b) another detected pluck or tap inside the window; or (c) it starts inside the previous pluck's window. the first ~0.1 s of the window is not checked for bursts."],
    ["means tab", "mean and sd of relative amplitude over plucks that are clean (no noise flag) and whose f0 is within 40 cents of the track median."],
    ["tracks", "Audio 1 = open string, Audio 2 = about 1 fret up, Audio 3 = octave (see 'semitones above open string' column; measured, not assumed)."],
]


def run(*arguments):
    completed = subprocess.run(arguments, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr[-500:] or completed.stdout[-500:])
    return completed.stdout


def write_tab(spreadsheet, tab, rows, work_directory):
    path = f"{work_directory}/{tab}.json"
    json.dump(rows, open(path, "w"))
    columns = max(len(r) for r in rows)
    letter = lambda n: (chr(64 + (n - 1) // 26) if n > 26 else "") + chr(65 + (n - 1) % 26)
    # google caps one request; send in chunks of 400 rows
    for start in range(0, len(rows), 400):
        chunk = rows[start:start + 400]
        chunk_path = f"{work_directory}/{tab}.{start}.json"
        json.dump(chunk, open(chunk_path, "w"))
        run("gog", "sheets", "update", spreadsheet, f"'{tab}'!A{start + 1}:{letter(columns)}{start + len(chunk)}", "--values-json", f"@{chunk_path}",
            "--input", "RAW", "-a", ACCOUNT)


def build(set_name, records, work_directory):
    subset = [r for r in records if r["set"] == set_name]
    title = f"strings {set_name} relative amplitudes (11-27)"
    created = json.loads(run("gog", "sheets", "create", title, "--sheets", "plucks,relative amplitudes,means,noise log,method", "-j", "-a", ACCOUNT))
    spreadsheet = created.get("spreadsheetId") or created["spreadsheet"]["spreadsheetId"]
    header_means, rows_means = T.mean_rows(subset)
    tabs = {"plucks": [T.PLUCK_HEADER] + T.pluck_rows(subset), "relative amplitudes": [T.LONG_HEADER] + T.long_rows(subset),
            "means": [header_means] + rows_means, "noise log": [T.NOISE_HEADER] + T.noise_rows(subset), "method": METHOD}
    for tab, rows in tabs.items():
        write_tab(spreadsheet, tab, rows, work_directory)
        print(set_name, tab, len(rows), flush=True)
    return spreadsheet, tabs


if __name__ == "__main__":
    records = T.load_records()
    T.enrich(records)
    T.mark_retriggers(records)
    work_directory = "out/sheet_payloads"
    os.makedirs(work_directory, exist_ok=True)
    only = sys.argv[1:]
    links = json.load(open("out/sheet_links.json")) if os.path.exists("out/sheet_links.json") else {}
    for set_name in T.SET_ORDER:
        if only and set_name not in only:
            continue
        spreadsheet, tabs = build(set_name, records, work_directory)
        links[set_name] = f"https://docs.google.com/spreadsheets/d/{spreadsheet}/edit"
        json.dump(links, open("out/sheet_links.json", "w"), indent=1)
        for tab, rows in tabs.items():
            with open(f"out/{set_name}_{tab.replace(' ', '_')}.csv", "w", newline="") as handle:
                csv.writer(handle).writerows(rows)
    print(json.dumps(links, indent=1))
