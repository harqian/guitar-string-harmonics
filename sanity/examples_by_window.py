import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
W = {"0.5 s": "out_w0.5", "3 s": "out", "6 s": "out_w6"}
data = {w: {(r["project"], r["track"], r["pluck"]): r for r in json.load(open(f"{d}/model_fits.json"))} for w, d in W.items()}
common = set.intersection(*[set(d) for d in data.values()])
print("clean in all three windows:", len(common))
for w, d in data.items():
    rs = [d[k] for k in common]
    print(w, "median rms dB p2 %.1f p1 %.1f fit %.1f | median p %.2f | p1<p2 %.0f%% | fit<=p1 by %.1f dB" % (
        np.median([r["e_p2"] for r in rs]), np.median([r["e_p1"] for r in rs]), np.median([r["e_fit"] for r in rs]),
        np.median([r["p_fit"] for r in rs]), 100*np.mean([r["e_p1"] < r["e_p2"] for r in rs]),
        np.median([r["e_p1"]-r["e_fit"] for r in rs])))
    print("   mean:", "p2 %.1f p1 %.1f fit %.1f" % tuple(np.mean([r[k] for r in rs]) for k in ("e_p2","e_p1","e_fit")))
# per-pluck winner by window on the common set (fit error lowest, p=1 error lowest)
for m in ("e_p1", "e_fit", "e_p2"):
    wins = {w: 0 for w in W}
    for k in common:
        wins[min(W, key=lambda w: data[w][k][m])] += 1
    print("lowest", m, "window counts:", wins)
# examples: sorted by 3s p1 error; pick low, median, high, plus one with p2 best
keys = sorted(common, key=lambda k: data["3 s"][k]["e_p1"])
picks = [keys[len(keys)//10], keys[len(keys)//2], keys[9*len(keys)//10]]
p2best = sorted(common, key=lambda k: data["3 s"][k]["e_p1"]-data["3 s"][k]["e_p2"])[-1]
picks.append(p2best)
labels = ["good pluck", "typical pluck", "poor pluck", "pluck where p=2 beats p=1"]
N = np.arange(1, 11)
def curve(beta, p):
    a = np.abs(np.sin(N*np.pi*beta))/N**p
    return np.maximum(a/a[0], 1e-3)
fig, axes = plt.subplots(len(picks), 3, figsize=(15, 3.4*len(picks)), sharey=True)
for i, (k, lab) in enumerate(zip(picks, labels)):
    for j, w in enumerate(W):
        r = data[w][k]; ax = axes[i, j]
        m = np.array(r["measured"])
        ax.bar(N, 20*np.log10(m), color="#bbbbbb", label="measured")
        for p, b, c, nm in ((2, r["beta_p2"], "#d62728", "p=2"), (1, r["beta_p1"], "#1f77b4", "p=1"), (r["p_fit"], None, "#2ca02c", "fit p=%.2f" % r["p_fit"])):
            if b is None:
                es = [(np.sqrt(np.mean((20*np.log10(m[1:]/np.maximum(curve(bb, p)[1:], .01)))**2)), bb) for bb in np.arange(.15, .3501, .0025)*r["scale"]]
                b = min(es)[1]
            ax.plot(N, 20*np.log10(curve(b, p)), "o-", color=c, ms=3, lw=1.3, label=nm)
        ax.set_ylim(-60, 8); ax.set_xticks(N)
        ax.set_title("%s | %s %s #%d | %s\nrms dB: p=2 %.1f, p=1 %.1f, fit %.1f" % (lab if j == 0 else "", k[0], k[1], k[2], w, r["e_p2"], r["e_p1"], r["e_fit"]), fontsize=9)
        if j == 0: ax.set_ylabel("dB re fundamental")
        if i == 0 and j == 0: ax.legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig("out/examples_by_window.png", dpi=110)
print(picks)
