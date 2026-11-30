"""per-harmonic level vs time after onset (short-time fft, hann 16384, hop 2048) for a few strings; spectrogram of two plucks"""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft
import aup3
PROJECTS = [("ej16_2", "ej16 2"), ("ej10_4", "ej10 4"), ("nb_5", "nb 5"), ("ej13_4", "ej13 4")]
def folder_of(name): return glob.glob(f"raw/folder*/{name}.aup3")[0]
fig, axes = plt.subplots(2, 4, figsize=(20, 8))
for col, (project, fname) in enumerate(PROJECTS):
    rec = [r for r in json.load(open(f"out/results/{project}.json"))["records"] if "harmonics" in r and "f0" in r and not r["bursts"]]
    r = rec[0] if rec else None
    if r is None: print(project, "no clean pluck"); continue
    source, tracks = aup3.load_tracks(folder_of(fname)); track = [t for t in tracks if t["attrs"]["name"] == r["track"]][0]
    rate, sig = aup3.track_signal(track); t0 = r["onset"]; f0 = r["f0"]
    seg = sig[int(t0 * rate): int((t0 + 6.1) * rate)]
    f, t, Z = stft(seg, rate, window="hann", nperseg=16384, noverlap=16384 - 2048)
    S = 20 * np.log10(np.abs(Z) + 1e-12)
    ax = axes[0, col]; m = f < 12 * f0
    ax.pcolormesh(t, f[m], S[m] - S.max(), vmin=-90, vmax=0, cmap="magma", shading="auto", rasterized=True)
    ax.set_title("%s %s pluck %d f0=%.0f Hz" % (project, r["track"], r["pluck"], f0), fontsize=9); ax.set_xlabel("s after onset"); ax.set_ylabel("Hz")
    ax = axes[1, col]
    for n in (1, 2, 3, 4, 6, 8):
        idx = np.argmin(abs(f - n * f0)); band = slice(max(idx - 2, 0), idx + 3)
        level = 20 * np.log10(np.abs(Z[band]).max(axis=0) + 1e-12)
        ax.plot(t, level - 20 * np.log10(np.abs(Z[np.argmin(abs(f - f0)) - 2: np.argmin(abs(f - f0)) + 3]).max(axis=0)[0] + 1e-12), label="n=%d" % n)
    ax.set_ylim(-90, 10); ax.set_xlabel("s after onset"); ax.set_ylabel("dB re fundamental at first frame"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig("out/harmonic_decay.png", dpi=90)
