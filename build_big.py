"""one big google sheet: every pluck of every set, relative amplitudes for each window length, plus model-fit summary"""
import json, os, sys, subprocess, csv
import numpy as np
os.environ.setdefault("OUT_DIR", "out")
import build_tables as T
import build_sheets as S

WINDOWS = [("3 s", "out", 3.0), ("0.5 s", "out_w0.5", 0.5), ("6 s", "out_w6", 6.0)]


def load(out_dir):
    T.OUT = out_dir
    records = T.load_records()
    T.enrich(records)
    T.mark_retriggers(records)
    return records


def tab_rows(records):
    header = ["set"] + T.PLUCK_HEADER
    rows = [header]
    for r_set in T.SET_ORDER:
        subset = [r for r in records if r["set"] == r_set]
        for row in T.pluck_rows(subset):
            rows.append([r_set] + row)
    return rows


def model_summary(window_label, out_dir):
    fits = json.load(open(f"{out_dir}/model_fits.json"))
    rows = []
    for set_name in T.SET_ORDER + ["ALL"]:
        sub = [f for f in fits if set_name == "ALL" or f["set"] == set_name]
        rows.append([window_label, set_name, len(sub), round(float(np.median([f["e_p2"] for f in sub])), 1), round(float(np.median([f["e_p1"] for f in sub])), 1),
                     round(float(np.median([f["e_fit"] for f in sub])), 1), round(float(np.median([f["p_fit"] for f in sub])), 2),
                     round(100 * float(np.mean([f["e_p1"] < f["e_p2"] for f in sub]))), round(100 * float(np.mean([f["e_fit"] < 5 for f in sub])))])
    return rows


if __name__ == "__main__":
    created = json.loads(S.run("gog", "sheets", "create", "strings ALL sets relative amplitudes, windows 0.5 s / 3 s / 6 s (11-27)", "--sheets",
                               "3 s,0.5 s,6 s,model fit,method", "-j", "-a", S.ACCOUNT))
    spreadsheet = created.get("spreadsheetId") or created["spreadsheet"]["spreadsheetId"]
    work = "out/sheet_payloads_big"
    os.makedirs(work, exist_ok=True)
    model_rows = [["window", "set", "clean plucks", "median error p=2 (original, dB)", "median error p=1 (bridge force, dB)", "median error p fitted per pluck (dB)",
                   "median fitted p", "% plucks where p=1 beats p=2", "% plucks fitted within 5 dB"]]
    for label, out_dir, seconds in WINDOWS:
        records = load(out_dir)
        rows = tab_rows(records)
        S.write_tab(spreadsheet, label, rows, work)
        model_rows += model_summary(label, out_dir)
        print(label, len(rows), flush=True)
    S.write_tab(spreadsheet, "model fit", model_rows, work)
    method = S.METHOD + [[""], ["windows", "0.5 s uses FFT size 16384 (one block, 2.7 Hz bins); 3 s and 6 s use 131072 (3 s = 1 block, 6 s = 3 half-overlapped blocks averaged, 0.34 Hz bins). all start at onset + 0.1 s."],
                         ["model fit", "A_n ~ |sin(n pi d/L)| / n^p, d/L fitted per pluck in 0.15-0.35 (x 2^(fret/12) for fretted/octave tracks), error = rms over n=2..10 of dB difference, clean plucks only"]]
    S.write_tab(spreadsheet, "method", method, work)
    print(f"https://docs.google.com/spreadsheets/d/{spreadsheet}/edit")
