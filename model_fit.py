"""how well do the measured relative amplitudes follow A_n ~ |sin(n pi d/L)| / n^p ?
d/L fitted per pluck in 0.15-0.35 (times 2^(fret/12) for fretted/octave tracks, same assumption as the 11/19 fits);
error = rms over harmonics 2-10 of 20log10(measured/predicted), prediction floored at 0.01 (-40 dB)"""
import os, sys, json
import numpy as np
os.environ["OUT_DIR"] = sys.argv[1]
import build_tables as T

N = np.arange(1, 11)
BETAS = np.arange(0.15, 0.3501, 0.0025)
EXPONENTS = np.arange(0, 3.001, 0.05)


def predicted(beta, p):
    a = np.abs(np.sin(N * np.pi * beta)) / N ** p
    return a / a[0]


def error(measured, beta, p):
    prediction = np.maximum(predicted(beta, p)[1:], 0.01)
    return float(np.sqrt(np.mean((20 * np.log10(measured[1:] / prediction)) ** 2)))


def best_beta(measured, p, fret_scale):
    errors = [error(measured, min(b * fret_scale, 0.5), p) for b in BETAS]
    index = int(np.argmin(errors))
    return errors[index], BETAS[index]


records = T.load_records()
T.enrich(records)
T.mark_retriggers(records)
clean = [r for r in records if T.clean(r)]
rows = []
for r in clean:
    measured = np.array([h["relative_amplitude"] for h in r["harmonics"]])
    fret = round(r["semitones_above_open"] or 0)
    scale = 2 ** (fret / 12)
    e2, b2 = best_beta(measured, 2, scale)
    e1, b1 = best_beta(measured, 1, scale)
    fits = [(best_beta(measured, p, scale), p) for p in EXPONENTS]
    (ef, bf), pf = min(fits, key=lambda x: x[0][0])
    rows.append(dict(set=r["set"], project=r["project"], track=r["track"], pluck=r["pluck"], e_p2=e2, e_p1=e1, e_fit=ef, p_fit=float(pf), beta_p2=float(b2), beta_p1=float(b1), measured=measured.tolist(), scale=scale))
json.dump(rows, open(f"{sys.argv[1]}/model_fits.json", "w"))
print(f"window dir {sys.argv[1]}: {len(rows)} clean plucks")
print("median rms dB error: p=2 (original) %.1f | p=1 (bridge force) %.1f | p fitted per pluck %.1f | median fitted p %.2f" % (
    np.median([r["e_p2"] for r in rows]), np.median([r["e_p1"] for r in rows]), np.median([r["e_fit"] for r in rows]), np.median([r["p_fit"] for r in rows])))
# one global p
best = None
for p in EXPONENTS:
    median = np.median([np.mean([best_beta(np.array(r["measured"]), p, r["scale"])[0]]) for r in rows])
    if best is None or median < best[0]:
        best = (median, p)
print("best single p for all plucks: %.2f (median error %.1f dB)" % (best[1], best[0]))
print("p=1 beats p=2 on %.0f%% of plucks" % (100 * np.mean([r["e_p1"] < r["e_p2"] for r in rows])))
for set_name in T.SET_ORDER:
    sub = [r for r in rows if r["set"] == set_name]
    print(f"  {set_name}: n={len(sub)} p2 {np.median([r['e_p2'] for r in sub]):.1f}  p1 {np.median([r['e_p1'] for r in sub]):.1f}  fit {np.median([r['e_fit'] for r in sub]):.1f}  median p {np.median([r['p_fit'] for r in sub]):.2f}")
