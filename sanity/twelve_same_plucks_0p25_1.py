"""the same 12 plucks as twelve_representative_0p5s.py, shown for the onset+0.25..1.0 s window (d/L fixed 0.215*2^(fret/12), only p fitted)"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = np.arange(1, 11); PS = np.arange(0, 3.001, .05)
def curve(r, p):
    a = np.abs(np.sin(N*np.pi*min(.215*r["scale"], .5)))/N**p; return a/a[0]
def err(r, p):
    m = np.array(r["measured"]); return float(np.sqrt(np.mean((20*np.log10(m[1:]/np.maximum(curve(r, p)[1:], .01)))**2)))
def load(d):
    out = {}
    for r in json.load(open(f"{d}/model_fits.json")):
        e = [err(r, p) for p in PS]; i = int(np.argmin(e)); r["f_p"], r["f_fit"], r["f_p1"], r["f_p2"] = float(PS[i]), e[i], err(r, 1), err(r, 2)
        r["string"] = int(r["project"].split("_")[1]); r["fret"] = round(12*np.log2(r["scale"])); out[(r["project"], r["track"], r["pluck"])] = r
    return out
old, new = load("out_w0.5"), load("out_w0.25-1")
picks = []
for s in range(1, 7):
    rs = sorted([r for r in old.values() if r["string"] == s], key=lambda r: r["f_fit"])
    for q in (.35, .65): picks.append((rs[int(q*len(rs))]["project"], rs[int(q*len(rs))]["track"], rs[int(q*len(rs))]["pluck"]))
fig, axes = plt.subplots(4, 3, figsize=(15, 14), sharey=True)
for ax, k in zip(axes.flat, picks):
    if k not in new: ax.set_title("%s %s #%d not clean at 0.25-1 s" % k); continue
    r = new[k]
    ax.bar(N, r["measured"], color="#bbbbbb", label="measured")
    for p, c, nm in ((2, "#d62728", "p=2"), (1, "#1f77b4", "p=1"), (r["f_p"], "#2ca02c", "fit p=%.2f" % r["f_p"])):
        ax.plot(N, curve(r, p), "o-", color=c, ms=3, lw=1.3, label=nm)
    ax.set_ylim(0, 1.6); ax.set_xticks(N); ax.legend(fontsize=7, loc="upper right")
    ax.set_title("string %d | %s %s #%d | fret %d | d/L %.3f\nrms dB: p=2 %.1f, p=1 %.1f, fit %.1f (0.5 s fit: %.1f)" % (r["string"], *k, r["fret"], .215*r["scale"], r["f_p2"], r["f_p1"], r["f_fit"], old[k]["f_fit"]), fontsize=9)
for ax in axes[:, 0]: ax.set_ylabel("amplitude re fundamental")
fig.suptitle("onset+0.25 s to onset+1.0 s (same 12 plucks as the 0.5 s figure), d/L fixed", fontsize=11)
fig.tight_layout(); fig.savefig("out/twelve_0p25_1s.png", dpi=100)
