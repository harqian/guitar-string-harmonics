"""d/L fixed at 0.215 (the 11/19 sheet value) times 2^(fret/12); only p is fitted (0-3, step 0.05); error as in model_fit.py"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
W = {"0.5 s": "out_w0.5", "3 s": "out", "6 s": "out_w6"}
data = {w: {(r["project"], r["track"], r["pluck"]): r for r in json.load(open(f"{d}/model_fits.json"))} for w, d in W.items()}
N = np.arange(1, 11); DL = 0.215; PS = np.arange(0, 3.001, 0.05)
def curve(r, p):
    a = np.abs(np.sin(N*np.pi*min(DL*r["scale"], .5)))/N**p
    return a/a[0]
def err(r, p):
    m = np.array(r["measured"]); return float(np.sqrt(np.mean((20*np.log10(m[1:]/np.maximum(curve(r, p)[1:], .01)))**2)))
for d in data.values():
    for r in d.values():
        e = [err(r, p) for p in PS]; i = int(np.argmin(e))
        r["f_p"], r["f_fit"], r["f_p1"], r["f_p2"] = float(PS[i]), e[i], err(r, 1), err(r, 2)
common = set.intersection(*[set(d) for d in data.values()])
print("all clean plucks per window / common", {w: len(d) for w, d in data.items()}, len(common))
for w, d in data.items():
    for label, ks in (("all", list(d)), ("common", list(common))):
        rs = [d[k] for k in ks]
        print(w, label, "n=%d median rms dB p2 %.1f p1 %.1f fit %.1f | median p %.2f | p at grid edge(0 or 3): %d" % (len(rs),
          *[np.median([r[k] for r in rs]) for k in ("f_p2", "f_p1", "f_fit")], np.median([r["f_p"] for r in rs]), sum(r["f_p"] in (0.0, 3.0) for r in rs)))
for m in ("f_p1", "f_fit", "f_p2"):
    wins = {w: 0 for w in W}
    for k in common: wins[min(W, key=lambda w: data[w][k][m])] += 1
    print("lowest", m, wins)
picks = [('ej16_6','Audio 2',2), ('nb_5','Audio 1',4), ('ej13_3','Audio 3',2), ('ej13_4','Audio 2',3)]
fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharey=True)
for i, k in enumerate(picks):
    for j, w in enumerate(W):
        r = data[w][k]; ax = axes[i, j]
        ax.bar(N, r["measured"], color="#bbbbbb", label="measured")
        for p, c, nm in ((2, "#d62728", "p=2"), (1, "#1f77b4", "p=1"), (r["f_p"], "#2ca02c", "fit p=%.2f" % r["f_p"])):
            ax.plot(N, curve(r, p), "o-", color=c, ms=3, lw=1.3, label=nm)
        ax.set_ylim(0, 1.5); ax.set_xticks(N); ax.legend(fontsize=6, loc="upper right")
        ax.set_title("%s %s #%d | %s | d/L=%.3f fixed\nrms dB: p=2 %.1f, p=1 %.1f, fit %.1f" % (*k, w, DL*r["scale"], r["f_p2"], r["f_p1"], r["f_fit"]), fontsize=9)
        if j == 0: ax.set_ylabel("amplitude re fundamental")
fig.tight_layout(); fig.savefig("out/examples_fixed_dl.png", dpi=110)
