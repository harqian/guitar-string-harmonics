"""per-harmonic PEAK amplitude in the first 0.35 s (Hann 2048, hop 128; band +-max(3%, 22 Hz) around the 3 s window's measured harmonic frequency), relative to the fundamental's own peak. fit p with d/L fixed 0.215*2^(fret/12)"""
import json, glob, numpy as np
from scipy.signal import stft
import aup3
fits = {(r["project"], r["track"], r["pluck"]): r for r in json.load(open("out_w0.5/model_fits.json"))}
N = np.arange(1, 11); PS = np.arange(0, 3.001, .05)
def curve(scale, p):
    a = np.abs(np.sin(N*np.pi*min(.215*scale, .5)))/N**p; return a/a[0]
def err(scale, measured, p): return float(np.sqrt(np.mean((20*np.log10(measured[1:]/np.maximum(curve(scale, p)[1:], .01)))**2)))
rows = []
for f in sorted(glob.glob("out/results/*.json")):
    records = [r for r in json.load(open(f))["records"] if "harmonics" in r and (r["project"], r["track"], r["pluck"]) in fits]
    if not records: continue
    source, tracks = aup3.load_tracks(glob.glob(f"raw/folder*/{records[0]['project_file']}.aup3")[0]); signals = {t["attrs"]["name"]: aup3.track_signal(t) for t in tracks}
    for r in records:
        rate, sig = signals[r["track"]]; onset = r["onset"]
        seg = sig[int((onset - 0.05) * rate): int((onset + 0.5) * rate)]
        if len(seg) < 2048: continue
        fr, t, Z = stft(seg, rate, window="hann", nperseg=2048, noverlap=2048 - 128); A = np.abs(Z); t = t - 0.05 + 1024 / rate
        use = (t > 0.0) & (t < 0.35)
        peaks = np.array([A[np.abs(fr - h["measured_hz"]) < max(0.03 * h["measured_hz"], 22)][:, use].max() for h in r["harmonics"]])
        measured = peaks / peaks[0]; scale = fits[(r["project"], r["track"], r["pluck"])]["scale"]
        if scale > 1.1: continue
        e = [err(scale, measured, p) for p in PS]; i = int(np.argmin(e))
        rows.append(dict(key=(r["project"], r["track"], r["pluck"]), p_fit=float(PS[i]), e_fit=e[i], e_p1=err(scale, measured, 1), e_p2=err(scale, measured, 2), h2=float(measured[1]), h3=float(measured[2])))
print("plucks (open + 1st fret, clean at 0.5 s)", len(rows))
print("peak-envelope: median rms dB p2 %.1f p1 %.1f fit %.1f | median p %.2f | n=2 above fundamental %.0f%% | n=3 above %.0f%%" % (np.median([r["e_p2"] for r in rows]), np.median([r["e_p1"] for r in rows]), np.median([r["e_fit"] for r in rows]), np.median([r["p_fit"] for r in rows]), 100*np.mean([r["h2"] > 1 for r in rows]), 100*np.mean([r["h3"] > 1 for r in rows])))
# same plucks, 0.5 s window with the same fixed-d/L fit
rows05 = []
for key in [r["key"] for r in rows]:
    r = fits[key]; m = np.array(r["measured"]); e = [err(r["scale"], m, p) for p in PS]; rows05.append((min(e), err(r["scale"], m, 1), err(r["scale"], m, 2), float(PS[int(np.argmin(e))]), m[1] > 1, m[2] > 1))
a = np.array(rows05, dtype=float); print("same plucks, 0.5 s window: median rms dB p2 %.1f p1 %.1f fit %.1f | median p %.2f | n=2 above %.0f%% | n=3 above %.0f%%" % (np.median(a[:, 2]), np.median(a[:, 1]), np.median(a[:, 0]), np.median(a[:, 3]), 100*a[:, 4].mean(), 100*a[:, 5].mean()))
