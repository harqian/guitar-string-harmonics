"""measured amplitude relative to fundamental vs absolute harmonic frequency, per string (open-string plucks only, 0.5 s window)"""
import json, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
f0 = {}
for f in glob.glob("out_w0.5/results/*.json"):
    for r in json.load(open(f))["records"]:
        if "f0" in r: f0[(r["project"], r["track"], r["pluck"])] = r["f0"]
R = [r for r in json.load(open("out_w0.5/model_fits.json")) if r["scale"] == 1.0]
fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
colors = plt.cm.tab10(np.arange(6))
for s in range(1, 7):
    rs = [r for r in R if int(r["project"].split("_")[1]) == s]
    m = np.array([r["measured"] for r in rs]); f = np.median([f0[(r["project"], r["track"], r["pluck"])] for r in rs])
    med = np.median(20*np.log10(m), axis=0)
    ax[0].plot(f*np.arange(1, 11), med, "o-", color=colors[s-1], label="string %d (f0 %.0f Hz, n=%d)" % (s, f, len(rs)))
    ax[1].plot(np.arange(1, 11), med, "o-", color=colors[s-1], label="string %d" % s)
ax[0].set_xscale("log"); ax[0].set_xlabel("harmonic frequency (Hz)"); ax[0].set_ylabel("median level re fundamental (dB)"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
ax[1].set_xlabel("harmonic number n"); ax[1].grid(alpha=.3)
ax[0].axhline(0, color="k", lw=.5); ax[1].axhline(0, color="k", lw=.5)
fig.suptitle("open-string plucks, 0.5 s, median over plucks. A string alone can't give n=2 above n=1 (force ratio cos(pi d/L) < 1)")
fig.tight_layout(); fig.savefig("out/ratio_vs_frequency.png", dpi=100)
