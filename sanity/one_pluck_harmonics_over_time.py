"""ej11_4 Audio 1 pluck 4: level of each harmonic over time (short-time spectrum, Hann 16384, hop 1024) + zoom spectrograms around n=1,2,3"""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft
import aup3
project, track, pluck = "ej11_4", "Audio 1", 4
record = [r for r in json.load(open(f"out_w0.25-1/results/{project}.json"))["records"] if r["track"] == track and r["pluck"] == pluck][0]
source, tracks = aup3.load_tracks(glob.glob("raw/folder*/ej11 4.aup3")[0]); rate, sig = aup3.track_signal([t for t in tracks if t["attrs"]["name"] == track][0])
onset = record["onset"]; seg = sig[int((onset - 0.3) * rate): int((onset + 8.0) * rate)]
hz = [h["measured_hz"] for h in record["harmonics"]]
def trace(nperseg, hop):
    f, t, Z = stft(seg, rate, window="hann", nperseg=nperseg, noverlap=nperseg - hop); A = np.abs(Z) * 2 / (0.5 * nperseg)
    levels = []
    for fr in hz:
        band = (f > fr * .985) & (f < fr * 1.015); levels.append(A[band].max(axis=0))
    return t - 0.3 + nperseg / 2 / rate, np.array(levels), f, A
t, L, f, A = trace(16384, 1024)
colors = ["#000000", "#e41a1c", "#ff7f00", "#4daf4a", "#377eb8", "#984ea3", "#a65628", "#f781bf", "#999900", "#00bcd4"]
reference = L[0][np.argmin(abs(t - 0.25))]
fig, ax = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
for n in range(10):
    lw = 3.5 if n in (0, 1, 2) else 1.4
    ax[0].plot(t, 20 * np.log10(L[n] / reference), color=colors[n], lw=lw, ls="-" if n < 5 else "--", label="n=%d (%.0f Hz)" % (n + 1, hz[n]))
    ax[1].plot(t, L[n] / L[0], color=colors[n], lw=lw, ls="-" if n < 5 else "--")
    ax[0].text(t[-1] + .05, 20 * np.log10(L[n][-1] / reference), str(n + 1), color=colors[n], fontsize=11, fontweight="bold", va="center")
ax[0].set_ylim(-70, 5); ax[0].set_ylabel("level (dB re the fundamental at t = 0.25 s)"); ax[0].legend(ncol=5, fontsize=9, loc="upper right"); ax[0].set_title("ej11_4 Audio 1 pluck 4 (D3, 146.7 Hz): each harmonic over time, thick = n=1, 2, 3")
ax[1].set_ylim(0, 2.5); ax[1].axhline(1, color="k", lw=.8, ls=":"); ax[1].set_ylabel("amplitude relative to the fundamental at the same time (n=1 is the dotted line)")
for a in ax[:2]:
    a.axvspan(.25, 1.0, color="gold", alpha=.15); a.grid(alpha=.25)
ax[1].text(.27, 2.35, "analysed window\n0.25-1.0 s", fontsize=9)
fz, tz, Zz = stft(seg, rate, window="hann", nperseg=32768, noverlap=32768 - 4096); Az = 20 * np.log10(np.abs(Zz) + 1e-12); tz = tz - 0.3 + 32768 / 2 / rate
ax[1].set_xlabel("s after onset"); ax[0].set_xlim(0, 8.6)
fig.tight_layout(); fig.savefig("out/ej11_4_pluck4_harmonics_over_time.png", dpi=95)
# zoom spectrograms
fig2, axes = plt.subplots(1, 4, figsize=(18, 4.8))
for a, n in zip(axes, (1, 2, 3, 4)):
    m = (fz > hz[n-1] - 12) & (fz < hz[n-1] + 12)
    a.pcolormesh(tz, fz[m], Az[m] - Az[(fz > hz[0]-12) & (fz < hz[0]+12)].max(), vmin=-70, vmax=0, cmap="magma", shading="auto")
    a.set_title("n=%d around %.1f Hz" % (n, hz[n-1])); a.set_xlabel("s after onset"); a.set_ylabel("Hz"); a.set_xlim(0, 4)
fig2.suptitle("zoom: is the line at each harmonic one clean peak? (window 32768 = 0.74 s, 1.35 Hz bins)"); fig2.tight_layout(); fig2.savefig("out/ej11_4_pluck4_zoom.png", dpi=95)
print("ratio h_n/h_1 at t=0.25,0.5,1,2,4 s:")
for n in (1, 2, 3):
    print(" n=%d" % (n+1), [round(float(L[n][np.argmin(abs(t - x))] / L[0][np.argmin(abs(t - x))]), 2) for x in (.25, .5, 1, 2, 4)])
