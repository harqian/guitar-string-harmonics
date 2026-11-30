"""every detected pluck: onset-0.3 s to onset+8 s as wav, grouped by set; _NOISY when the 3 s analysis found bursts or another event in its window"""
import json, glob, os, numpy as np
from scipy.io import wavfile
import aup3
OUT = "out/audio_all"
noisy = {}
for f in glob.glob("out/results/*.json"):
    for r in json.load(open(f))["records"]:
        noisy[(r["project"], r["track"], r["pluck"])] = bool(r.get("bursts") or r.get("other_events_in_window"))
count = 0
for f in sorted(glob.glob("out_w0.25-1/results/*.json")):
    result = json.load(open(f)); records = result["records"]; project = records[0]["project"]; set_name = records[0]["set"]
    path = glob.glob(f"raw/folder*/{records[0]['project_file']}.aup3")[0]
    source, tracks = aup3.load_tracks(path); by_name = {t["attrs"]["name"]: t for t in tracks}
    cache = {}
    os.makedirs(f"{OUT}/{set_name}", exist_ok=True)
    for r in records:
        if r["track"] not in cache: cache[r["track"]] = aup3.track_signal(by_name[r["track"]])
        rate, signal = cache[r["track"]]; onset = r["onset"]
        clip = signal[max(int((onset - 0.3) * rate), 0): int(min(onset + 8.0, len(signal) / rate) * rate)].astype(np.float32)
        flag = "_NOISY" if noisy.get((r["project"], r["track"], r["pluck"])) else ""
        wavfile.write(f"{OUT}/{set_name}/{project}_{r['track'].replace(' ', '')}_pluck{r['pluck']}{flag}.wav", rate, clip); count += 1
print("wrote", count)
