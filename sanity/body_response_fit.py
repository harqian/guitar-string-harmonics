"""is h2/h3 'too high' a fixed frequency response (microphone + guitar body)? fit  level_dB[pluck,n] = c[pluck] + 20log10(|sin(n pi beta)|/n^p) + H(f_n)
H = piecewise linear in log2(frequency), 1/3-octave nodes. beta fixed 0.215*2^(fret/12); open and 1st fret plucks only; harmonics near a model null dropped.
compare the residual with and without H, leave-one-string-out"""
import json, glob, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
WINDOW = sys.argv[1] if len(sys.argv) > 1 else "out_w0.25-1"
fits = {(r["project"], r["track"], r["pluck"]): r for r in json.load(open(f"{WINDOW}/model_fits.json"))}
plucks = []
for f in glob.glob(f"{WINDOW}/results/*.json"):
    for r in json.load(open(f))["records"]:
        k = (r["project"], r["track"], r["pluck"])
        if k in fits and fits[k]["scale"] < 1.1 and "harmonics" in r:
            plucks.append(dict(key=k, string=int(r["project"].split("_")[1]), beta=.215*fits[k]["scale"], f0=r["f0"], level=np.array([h["level_db"] for h in r["harmonics"]])))
print(WINDOW, "plucks", len(plucks))
N = np.arange(1, 11)
NODES = np.log2(70) + np.arange(0, 17)/3   # 70 Hz .. ~2900 Hz in 1/3 octaves
def basis(freq):
    x = np.log2(freq); out = np.zeros((len(x), len(NODES)))
    for i, v in enumerate(x):
        j = int(np.clip(np.searchsorted(NODES, v) - 1, 0, len(NODES)-2)); t = np.clip((v - NODES[j])/(NODES[j+1]-NODES[j]), 0, 1)
        out[i, j] = 1-t; out[i, j+1] = t
    return out
def build(ps, p):
    rows = []
    for idx, q in enumerate(ps):
        model = 20*np.log10(np.abs(np.sin(N*np.pi*q["beta"]))/N**p)
        keep = np.abs(np.sin(N*np.pi*q["beta"])) > .25
        for n in N[keep]:
            rows.append((idx, n, q["level"][n-1] - model[n-1], q["f0"]*n))
    return rows
def fit(rows, n_plucks, use_h):
    idx = np.array([r[0] for r in rows]); y = np.array([r[2] for r in rows]); f = np.array([r[3] for r in rows])
    C = np.zeros((len(rows), n_plucks)); C[np.arange(len(rows)), idx] = 1
    A = np.hstack([C, basis(f)]) if use_h else C
    # tiny ridge on H curvature so unobserved nodes stay finite
    lam = 1.0
    if use_h:
        D = np.zeros((len(NODES)-2, A.shape[1])); 
        for i in range(len(NODES)-2): D[i, n_plucks+i:n_plucks+i+3] = lam*np.array([1, -2, 1])
        A2 = np.vstack([A, D]); y2 = np.concatenate([y, np.zeros(len(D))])
    else: A2, y2 = A, y
    coef = np.linalg.lstsq(A2, y2, rcond=None)[0]
    return coef, A, y
res = {}
for p in np.arange(0, 3.01, .25):
    rows = build(plucks, p)
    for use_h in (False, True):
        coef, A, y = fit(rows, len(plucks), use_h); res[(p, use_h)] = np.sqrt(np.mean((A@coef - y)**2))
print("in-sample rms dB residual (c per pluck free):")
for p in np.arange(0, 3.01, .25): print("  p=%.2f  without H %.2f   with H %.2f" % (p, res[(p, False)], res[(p, True)]))
best_p_noH = min(np.arange(0, 3.01, .25), key=lambda p: res[(p, False)]); best_p = 1.0  # H absorbs any power law, so p is not identifiable with H: fix 1.0 (bridge force)
print("best p without H:", best_p_noH)
# leave-one-string-out: fit H on 5 strings, predict held-out string harmonics relative to its own fundamental
print("leave-one-string-out: rms error (dB) of predicted level re fundamental, n=2..10:")
for held in range(1, 7):
    train = [q for q in plucks if q["string"] != held]; test = [q for q in plucks if q["string"] == held]
    out = {}
    for use_h in (False, True):
        rows = build(train, best_p_noH if not use_h else best_p); coef, A, y = fit(rows, len(train), use_h)
        H = coef[len(train):] if use_h else np.zeros(len(NODES))
        errs = []
        for q in test:
            ok = np.abs(np.sin(N*np.pi*q["beta"])) > .25
            pred = 20*np.log10(np.abs(np.sin(N*np.pi*q["beta"]))/N**(best_p if use_h else best_p_noH)) + basis(q["f0"]*N)@H
            obs = q["level"]
            if ok[0]: errs += list(((pred - pred[0]) - (obs - obs[0]))[ok][1:])
        out[use_h] = np.sqrt(np.mean(np.square(errs)))
    print("  held-out string %d (n=%d): without H %.1f   with H %.1f" % (held, len(test), out[False], out[True]))
rows = build(plucks, 1.0); coef, A, y = fit(rows, len(plucks), True); H = coef[len(plucks):]
covered = np.zeros(len(NODES), bool)
for r in rows:
    b = basis(np.array([r[3]]))[0]; covered |= b > 0
fig, ax = plt.subplots(figsize=(9, 5)); fr = 2**NODES
ax.plot(fr[covered], (H - np.nanmax(H[covered]))[covered], "o-"); ax.set_xscale("log"); ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("fitted response H(f), dB"); ax.grid(alpha=.3)
ax.set_title("microphone + body response needed to fit all strings (p=%.2f, %s)" % (best_p, WINDOW)); fig.tight_layout(); fig.savefig("out/body_response_%s.png" % WINDOW, dpi=100)
print("H(f) nodes (Hz: dB re max):", {int(round(f)): round(float(h - np.nanmax(H[covered])), 1) for f, h, c in zip(fr, H, covered) if c})
