"""write wav files for one pluck: full ring (onset-0.3 s to onset+3.1 s) and the analysed window (onset+0.25 s to onset+1.0 s)"""
import sys, json, glob, numpy as np
from scipy.io import wavfile
import aup3
project, track, pluck = sys.argv[1], sys.argv[2], int(sys.argv[3])
record = [r for r in json.load(open(f"out_w0.25-1/results/{project}.json"))["records"] if r["track"] == track and r["pluck"] == pluck][0]
path = glob.glob(f"raw/folder*/{project.replace('_', ' ', 1)}.aup3")[0]
source, tracks = aup3.load_tracks(path); rate, signal = aup3.track_signal([t for t in tracks if t["attrs"]["name"] == track][0])
onset = record["onset"]; print("rate", rate, "onset s", onset, "f0", record["f0"], "peak", float(np.abs(signal).max()))
for suffix, start, end in (("full", onset - 0.3, onset + 3.1), ("window_0.25-1s", onset + 0.25, onset + 1.0)):
    clip = signal[int(start * rate): int(end * rate)].astype(np.float32)
    out = f"out/audio/{project}_{track.replace(' ', '')}_pluck{pluck}_{suffix}.wav"; wavfile.write(out, rate, clip); print(out, len(clip) / rate, "s")
