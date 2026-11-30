"""amplitude of harmonics 1-5 over the first 0.6 s after onset for the 12 representative plucks (Hann 2048 = 46 ms, hop 128), shaded = the windows we analysed"""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft
import aup3
PICKS = [("ej11_1","Audio 2",4),("ej16_1","Audio 2",1),("nb_2","Audio 1",4),("ej12_2","Audio 2",2),("nb_3","Audio 1",3),("ej11_3","Audio 3",1),
         ("ej11_4","Audio 1",2),("ej11_4","Audio 1",4),("ej16_5","Audio 3",4),("ej10_5","Audio 3",3),("ej13_6","Audio 1",4),("ej16_6_part_2","Audio 3",3)]
colors = ["#000000", "#e41a1c", "#ff7f00", "#4daf4a", "#377eb8"]
fig, axes = plt.subplots(4, 3, figsize=(16, 14), sharex=True)
cache = {}
for ax, (project, track, pluck) in zip(axes.flat, PICKS):
    rec = [r for r in json.load(open(f"out/results/{project}.json"))["records"] if r["track"] == track and r["pluck"] == pluck][0]
    if project not in cache:
        source, tracks = aup3.load_tracks(glob.glob(f"raw/folder*/{rec['project_file']}.aup3")[0]); cache[project] = {t["attrs"]["name"]: aup3.track_signal(t) for t in tracks}
    rate, sig = cache[project][track]; onset = rec["onset"]
    seg = sig[int((onset - 0.1) * rate): int((onset + 0.7) * rate)]
    f, t, Z = stft(seg, rate, window="hann", nperseg=2048, noverlap=2048 - 128); A = np.abs(Z) * 2 / (0.5 * 2048); t = t - 0.1 + 1024 / rate
    hz = [h["measured_hz"] for h in rec["harmonics"]]
    levels = [A[np.abs(f - h) < max(0.03 * h, 22)].max(axis=0) for h in hz[:5]]
    ref = levels[0][(t > 0) & (t < 0.6)].max()
    for n in range(5):
        ax.plot(t, levels[n] / ref, color=colors[n], lw=3 if n < 3 else 1.5, ls="-" if n < 3 else "--", label="n=%d" % (n + 1))
    for lo, hi, c in ((0.1, 0.25, "#6baed6"), (0.25, 0.35, "#fd8d3c")): ax.axvspan(lo, hi, color=c, alpha=.22)
    ax.axvline(0, color="k", lw=.6); ax.set_xlim(-0.05, 0.6); ax.set_title("%s %s #%d  f0 %.0f Hz" % (project, track, pluck, hz[0]), fontsize=10); ax.grid(alpha=.25)
    ax.legend(fontsize=7, ncol=5, loc="upper right")
for ax in axes[-1]: ax.set_xlabel("s after onset")
for ax in axes[:, 0]: ax.set_ylabel("amplitude / max fundamental")
fig.suptitle("harmonics 1-5 over the first 0.6 s (thick = n=1,2,3). blue band = +0.1 to +0.25 s, orange = +0.25 to +0.35 s", fontsize=12)
fig.tight_layout(); fig.savefig("out/attack_time_twelve.png", dpi=95)
