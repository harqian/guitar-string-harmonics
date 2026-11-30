"""is there non-harmonic (click / scrape) energy in the first 0.3 s of each pluck? fraction of 300-5000 Hz power outside +-35 Hz of harmonics 1-12, frames of 1024 samples (23 ms) hop 256, reported as the max over 0.01-0.15 s and the median over 0.4-1.0 s (the ringing reference)"""
import json, glob, numpy as np
from scipy.signal import stft
import aup3
rows = []
for f in sorted(glob.glob("out/results/*.json")):
    records = [r for r in json.load(open(f))["records"] if "harmonics" in r]
    if not records: continue
    source, tracks = aup3.load_tracks(glob.glob(f"raw/folder*/{records[0]['project_file']}.aup3")[0]); signals = {t["attrs"]["name"]: aup3.track_signal(t) for t in tracks}
    for r in records:
        rate, sig = signals[r["track"]]; onset = r["onset"]
        seg = sig[int((onset - 0.05) * rate): int((onset + 1.1) * rate)]
        fr, t, Z = stft(seg, rate, window="hann", nperseg=1024, noverlap=1024 - 256); P = np.abs(Z) ** 2; t = t - 0.05 + 512 / rate
        band = (fr > 300) & (fr < 5000)
        harmonic = np.zeros_like(fr, bool)
        f0 = r["harmonics"][0]["measured_hz"]
        for n in range(1, 13): harmonic |= np.abs(fr - n * f0) < 35
        off = P[band & ~harmonic].sum(axis=0); total = P[band].sum(axis=0) + 1e-20
        frac = off / total
        early = frac[(t > 0.01) & (t < 0.15)]; late = frac[(t > 0.4) & (t < 1.0)]
        rows.append((r["project"], r["track"], r["pluck"], float(early.max()), float(np.median(late))))
a = np.array([[x[3], x[4]] for x in rows])
print("plucks", len(rows), "| early max fraction: median %.2f, 90th pct %.2f, max %.2f | late median %.2f" % (np.median(a[:, 0]), np.percentile(a[:, 0], 90), a[:, 0].max(), np.median(a[:, 1])))
for k in (("ej12_2", "Audio 2", 2), ("ej13_6", "Audio 1", 4)):
    x = [r for r in rows if r[:3] == k][0]
    print(k, "early max %.2f (percentile %.0f of all plucks) | late median %.2f" % (x[3], 100 * np.mean(a[:, 0] < x[3]), x[4]))
