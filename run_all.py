"""run the pluck pipeline over every project in the 6 folders: onsets, per-pluck audacity-format spectrum, harmonic table, noise flags"""
import glob, os, json, sys, hashlib
import numpy as np
from multiprocessing import Pool
import aup3, pluck_lib as P

SETS = {1: "ej10", 2: "ej11", 3: "ej12", 4: "ej13", 5: "ej16", 6: "nb"}
WINDOW_SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
FFT_SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 131072
OUT = sys.argv[3] if len(sys.argv) > 3 else "out"


def process(path):
    folder = int(path.split("/")[1].replace("folder", ""))
    set_name = SETS[folder]
    project_file = os.path.basename(path)[:-5]
    project = project_file.replace(" ", "_")
    result_path = f"{OUT}/results/{project}.json"
    if os.path.exists(result_path):
        return result_path
    source, tracks = aup3.load_tracks(path)
    os.makedirs(f"{OUT}/spectra/{set_name}", exist_ok=True)
    records = []
    for track in tracks:
        track_name = track["attrs"]["name"]
        rate, signal = aup3.track_signal(track)
        kept, rejected, track_peak = P.find_plucks(signal, rate)
        events = [k["onset"] for k in kept] + [r["onset"] for r in rejected]
        for index, pluck in enumerate(kept, 1):
            start, end = P.window_samples(pluck["onset"], rate, WINDOW_SECONDS)
            record = dict(set=set_name, project=project, project_file=project_file, track=track_name, pluck=index,
                          onset=pluck["onset"], window_start=start / rate, window_end=end / rate, window_seconds=WINDOW_SECONDS, fft_size=FFT_SIZE, onset_peak=pluck["peak"],
                          ring_snr_db=pluck["ring_snr_db"], tonality_db=pluck["tonality_db"], recovered=pluck["recovered"], past_end=end > len(signal), track_duration=len(signal) / rate,
                          track_peak=track_peak, plucks_in_track=len(kept), rejected_in_track=len(rejected))
            if end > len(signal):
                records.append(record)
                continue
            window = signal[start:end]
            level = P.padded_spectrum(window, FFT_SIZE) if os.environ.get("PADDED_SHORT_WINDOW") else P.audacity_spectrum(window, FFT_SIZE)
            frequency = P.frequencies(rate, FFT_SIZE)
            file_name = f"{project} - {track_name} - pluck{index} ({start / rate:.3f}-{end / rate:.3f}s).txt"
            with open(f"{OUT}/spectra/{set_name}/{file_name}", "w") as handle:
                handle.write("Frequency (Hz)\tLevel (dB)\n")
                handle.write("".join(f"{f:.6f}\t{v:.6f}\n" for f, v in zip(frequency, level)))
            guess = P.estimate_fundamental(frequency, level)
            f0, f0_level, rows = P.analyse_harmonics(frequency, level, guess)
            if os.environ.get("NO_NOISE_CHECK"):  # windows under ~0.3 s are shorter than the burst detector's reference span
                burst_events, widest, strongest = [], np.zeros(1), np.zeros(1)
            else:
                burst_events, widest, strongest = P.noise_bursts(window, rate)
            candidates = [[(frame * P.NOISE_HOP + P.NOISE_FRAME / 2) / rate, float(widest[frame]), float(strongest[frame])]
                          for frame in np.nonzero(widest >= 0.18)[0]]
            other_events = [e for e in events if pluck["onset"] < e <= end / rate and abs(e - pluck["onset"]) > 1e-6]
            record.update(spectrum_file=file_name, f0_estimate=float(guess), f0=f0, f0_level_db=f0_level, harmonics=rows,
                          window_peak=float(np.abs(window).max()), bursts=burst_events, burst_candidates=candidates,
                          burst_fraction_max=float(widest.max()),
                          other_events_in_window=[round(e, 3) for e in other_events])
            records.append(record)
    os.makedirs(f"{OUT}/results", exist_ok=True)
    json.dump(dict(source=source, md5=hashlib.md5(open(path, "rb").read()).hexdigest(), records=records), open(result_path, "w"))
    return result_path


if __name__ == "__main__":
    paths = []
    for folder in SETS:
        paths += sorted(glob.glob(f"raw/folder{folder}/*.aup3"))
    with Pool(4) as pool:
        for done in pool.imap_unordered(process, paths):
            print("done", done, flush=True)
    print("ALL DONE", flush=True)
