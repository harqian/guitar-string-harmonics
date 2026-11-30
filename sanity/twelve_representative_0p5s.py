"""12 representative 0.5 s plucks: per string, the plucks at the 35th and 65th percentile of fitted-p error (fixed d/L = 0.215 * 2^(fret/12), only p fitted)"""
import json, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = np.arange(1, 11); PS = np.arange(0, 3.001, .05)
def curve(r, p):
    a = np.abs(np.sin(N*np.pi*min(.215*r["scale"], .5)))/N**p; return a/a[0]
def err(r, p):
    m = np.array(r["measured"]); return float(np.sqrt(np.mean((20*np.log10(m[1:]/np.maximum(curve(r, p)[1:], .01)))**2)))
R = json.load(open("out_w0.5/model_fits.json"))
for r in R:
    e = [err(r, p) for p in PS]; i = int(np.argmin(e)); r["f_p"], r["f_fit"], r["f_p1"], r["f_p2"] = float(PS[i]), e[i], err(r, 1), err(r, 2)
    r["string"] = int(r["project"].split("_")[1]); r["fret"] = round(12*np.log2(r["scale"]))
picks = []
for s in range(1, 7):
    rs = sorted([r for r in R if r["string"] == s], key=lambda r: r["f_fit"])
    for q in (.35, .65): picks.append(rs[int(q*len(rs))])
fig, axes = plt.subplots(4, 3, figsize=(15, 14), sharey=True)
for ax, r in zip(axes.flat, picks):
    ax.bar(N, r["measured"], color="#bbbbbb", label="measured")
    for p, c, nm in ((2, "#d62728", "p=2"), (1, "#1f77b4", "p=1"), (r["f_p"], "#2ca02c", "fit p=%.2f" % r["f_p"])):
        ax.plot(N, curve(r, p), "o-", color=c, ms=3, lw=1.3, label=nm)
    ax.set_ylim(0, 1.6); ax.set_xticks(N); ax.legend(fontsize=7, loc="upper right")
    ax.set_title("string %d | %s %s #%d | fret %d | d/L %.3f\nrms dB: p=2 %.1f, p=1 %.1f, fit %.1f" % (r["string"], r["project"], r["track"], r["pluck"], r["fret"], .215*r["scale"], r["f_p2"], r["f_p1"], r["f_fit"]), fontsize=9)
for ax in axes[:, 0]: ax.set_ylabel("amplitude re fundamental")
fig.suptitle("0.5 s window, 12 plucks (2 per string at the 35th and 65th percentile of fit error), d/L fixed", fontsize=11)
fig.tight_layout(); fig.savefig("out/twelve_representative_0p5s.png", dpi=100)
for r in picks: print(r["string"], r["project"], r["track"], r["pluck"], "fret", r["fret"], "p %.2f errs %.1f/%.1f/%.1f" % (r["f_p"], r["f_p2"], r["f_p1"], r["f_fit"]))
print("sample medians: p2 %.1f p1 %.1f fit %.1f" % tuple(np.median([r[k] for r in R]) for k in ("f_p2", "f_p1", "f_fit")), "picked medians: %.1f %.1f %.1f" % tuple(np.median([r[k] for r in picks]) for k in ("f_p2", "f_p1", "f_fit")))
