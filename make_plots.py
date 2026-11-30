"""bar plots of relative amplitude per track (one bar per pluck, noisy plucks hatched)"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import build_tables as T

records = T.load_records()
T.enrich(records)
T.mark_retriggers(records)
os.makedirs("out/plots", exist_ok=True)
for set_name in T.SET_ORDER:
    subset = [r for r in records if r["set"] == set_name and r.get("usable")]
    groups = {}
    for r in subset:
        groups.setdefault((T.string_number(r["project"]), r["project"], r["track"]), []).append(r)
    keys = sorted(groups)
    with PdfPages(f"out/plots/{set_name}_relative_amplitudes_by_pluck.pdf") as pdf:
        for page_start in range(0, len(keys), 6):
            page = keys[page_start:page_start + 6]
            figure, axes = plt.subplots(3, 2, figsize=(14, 11))
            for axis, key in zip(axes.ravel(), page):
                group = sorted(groups[key], key=lambda r: r["pluck"])
                width = 0.8 / len(group)
                for position, r in enumerate(group):
                    amplitudes = [h["relative_amplitude"] for h in r["harmonics"]]
                    noisy = r["noisy"]
                    axis.bar(np.arange(1, 11) + (position - (len(group) - 1) / 2) * width, amplitudes, width,
                             label=f"pluck {r['pluck']}" + (" NOISY" if noisy else ""), hatch="//" if noisy else None,
                             edgecolor="k" if noisy else None, linewidth=0.4)
                axis.set_title(f"{group[0]['project_file']} {key[2]} - {group[0]['track_note']} ({group[0]['f0']:.0f} Hz)", fontsize=9)
                axis.set_xticks(range(1, 11))
                axis.set_xlabel("harmonic n")
                axis.set_ylabel("relative amplitude (fundamental = 1)")
                axis.legend(fontsize=6)
            for axis in axes.ravel()[len(page):]:
                axis.axis("off")
            figure.suptitle(f"{set_name}: relative amplitude of harmonics 1-10 per pluck (hatched = noisy window)", fontsize=11)
            figure.tight_layout(rect=[0, 0, 1, 0.97])
            pdf.savefig(figure)
            plt.close(figure)
    print(set_name, len(keys), "tracks")
