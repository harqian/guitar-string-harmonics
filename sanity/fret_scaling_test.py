"""does scaling d/L by 2^(fret/12) fit better than a constant d/L=0.215? p fitted per pluck, d/L fixed in both cases"""
import json, numpy as np
N = np.arange(1, 11); PS = np.arange(0, 3.001, 0.05)
def err(m, dl, p):
    a = np.abs(np.sin(N*np.pi*dl))/N**p; a = a/a[0]
    return np.sqrt(np.mean((20*np.log10(m[1:]/np.maximum(a[1:], .01)))**2))
for d in ("out_w0.5", "out", "out_w6"):
    R = json.load(open(f"{d}/model_fits.json")); print(d)
    for fret in range(0, 13):
        rs = [r for r in R if round(12*np.log2(r["scale"])) == fret]
        if len(rs) < 4: continue
        res = {}
        for name, f in (("scaled", lambda r: min(.215*r["scale"], .5)), ("constant .215", lambda r: .215)):
            e = [min(err(np.array(r["measured"]), f(r), p) for p in PS) for r in rs]
            e1 = [err(np.array(r["measured"]), f(r), 1) for r in rs]
            res[name] = (np.median(e), np.median(e1))
        print("  fret %2d n=%3d | fit p err: scaled %.1f vs constant %.1f | p=1 err: scaled %.1f vs constant %.1f" % (fret, len(rs), res["scaled"][0], res["constant .215"][0], res["scaled"][1], res["constant .215"][1]))
