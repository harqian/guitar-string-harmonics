"""one pdf per project: every detected pluck gets a row with (1) spectrogram, (2) each harmonic's level over 8 s in dB re the fundamental's peak,
(3) the first 1 s of each harmonic's amplitude relative to the fundamental's peak (the attack). 3 plucks per page. harmonics = n x f0 from the 3 s analysis"""
import json, glob, os, sys, csv, collections
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import stft
from multiprocessing import Pool
import aup3

OUT = "out/harmonics_over_time_v2"
HARMONIC_COUNT = 8
COLORS = ["#e6194b", "#f58231", "#e0b800", "#3cb44b", "#1fb5b5", "#4363d8", "#8a2be2", "#d02fb0"]  # rainbow order, n=1 red to n=8 violet
SPECTROGRAM_FLOOR_DB, SPECTROGRAM_CEILING_DB = -110, -10  # absolute level, 0 dBFS = full scale of the recording
PER_PAGE = 3
STANDARD_TUNING_HZ = {1: 329.6276, 2: 246.9417, 3: 195.9977, 4: 146.8324, 5: 110.0, 6: 82.4069}  # E4 B3 G3 D3 A2 E2
STANDARD_TUNING_NAME = {1: "E4", 2: "B3", 3: "G3", 4: "D3", 5: "A2", 6: "E2"}
PACIFIC = ZoneInfo("America/Los_Angeles")


def load_pluck_table():
    table = {}
    for path in glob.glob("out/*_plucks.csv"):
        for row in csv.DictReader(open(path)):
            table[(row["project file"], row["track"], int(row["pluck"]))] = row
    return table


def collection_batch(saved_at):
    """two recording sessions: project files saved Nov 8-11 (batch 1) and Nov 21-22 (batch 2); the audacity files hold no recording clock"""
    return "batch 1" if saved_at < datetime(2026, 11, 15, tzinfo=PACIFIC) else "batch 2"


def load_saved_times():
    """drive modifiedTime of each .aup3 (utc) keyed by (folder, file name); the project files hold no recording clock"""
    saved, set_folder = {}, {}
    counts = collections.defaultdict(collections.Counter)
    for listing in glob.glob("raw/folder*/ls.json"):
        folder = os.path.dirname(listing)
        for entry in json.load(open(listing))["files"]:
            if entry["name"].endswith(".aup3"):
                saved[(folder, entry["name"])] = datetime.fromisoformat(entry["modifiedTime"].replace("Z", "+00:00"))
                counts[entry["name"].split()[0]][folder] += 1
    for set_name, folders in counts.items():
        if set_name.startswith(("ej", "nb")): set_folder[set_name] = folders.most_common(1)[0][0]
    return saved, set_folder


def band_levels(freqs, magnitude, harmonic_hz):
    return np.array([magnitude[np.abs(freqs - hz) < max(0.03 * hz, 22)].max(axis=0) for hz in harmonic_hz])


def draw(axes, record, signal, rate, is_noisy, pluck_row, saved_at):
    onset = record["onset"]; harmonic_hz = [h["measured_hz"] for h in record["harmonics"]]
    segment = signal[max(int((onset - 0.3) * rate), 0): int(min(onset + 8.0, len(signal) / rate) * rate)]
    start_offset = min(onset, 0.3)
    spec_f, spec_t, spec_z = stft(segment, rate, window="hann", nperseg=4096, noverlap=4096 - 1024)
    spec_t = spec_t - start_offset + 2048 / rate
    spec_db = 20 * np.log10(np.abs(spec_z) + 1e-12)  # absolute: scipy spectrum scaling keeps amplitude units
    top_hz = harmonic_hz[HARMONIC_COUNT - 1] * 1.08
    mask = spec_f < top_hz
    reference_peak = None
    ax = axes[0]
    mesh = ax.pcolormesh(spec_t, spec_f[mask], spec_db[mask], vmin=SPECTROGRAM_FLOOR_DB, vmax=SPECTROGRAM_CEILING_DB, cmap="magma", shading="auto", rasterized=True)
    colorbar_axes = ax.inset_axes([1.045, 0.0, 0.014, 1.0])
    colorbar = plt.colorbar(mesh, cax=colorbar_axes); colorbar.set_label("dBFS", fontsize=8); colorbar.ax.tick_params(labelsize=8)
    for n, hz in enumerate(harmonic_hz[:HARMONIC_COUNT], 1):
        ax.text(spec_t[-1] + 0.05, hz, str(n), color=COLORS[n - 1], fontsize=8, fontweight="bold", va="center", clip_on=False)
    ax.set_ylabel("Hz"); ax.set_xlim(-0.3, 8); ax.set_xlabel("s after onset")
    fine_f, fine_t, fine_z = stft(segment, rate, window="hann", nperseg=2048, noverlap=2048 - 256)
    fine_t = fine_t - start_offset + 1024 / rate
    levels = band_levels(fine_f, np.abs(fine_z), harmonic_hz[:HARMONIC_COUNT])
    attack = (fine_t > 0) & (fine_t < 1.0)
    reference_peak = levels[0][attack].max()
    for n in range(HARMONIC_COUNT):
        width = 2.6
        style = "-"
        axes[1].plot(fine_t, 20 * np.log10(np.maximum(levels[n], 1e-12) / reference_peak), color=COLORS[n], lw=width, ls=style, label=f"n={n + 1}")
        axes[2].plot(fine_t[fine_t < 1.05], (levels[n] / reference_peak)[fine_t < 1.05], color=COLORS[n], lw=width, ls=style)
        axes[1].text(fine_t[-1] + 0.05, max(20 * np.log10(max(levels[n][-1], 1e-12) / reference_peak), -78), str(n + 1), color=COLORS[n], fontsize=8, fontweight="bold", va="center", clip_on=False)
    axes[1].set_ylim(-80, 8); axes[1].set_xlim(-0.3, 8); axes[1].set_ylabel("dB re fundamental peak"); axes[1].set_xlabel("s after onset"); axes[1].grid(alpha=.25)
    top_value = min(max(levels[:, attack].max() / reference_peak * 1.05, 1.1), 8)
    axes[2].set_ylim(0, top_value); axes[2].set_xlim(-0.05, 1.0); axes[2].axhline(1, color="k", lw=.6, ls=":"); axes[2].grid(alpha=.25)
    axes[2].set_ylabel("amplitude / fundamental peak"); axes[2].set_xlabel("s after onset (attack zoom)")
    axes[1].legend(ncol=4, fontsize=8, loc="upper right")
    string_number = int(pluck_row["string"]); fret = round(float(pluck_row["semitones above open string"]))
    theoretical_hz = STANDARD_TUNING_HZ[string_number] * 2 ** (fret / 12)
    cents = 1200 * np.log2(harmonic_hz[0] / theoretical_hz)
    title = (f"{record['project']}  {record['track']}  pluck {record['pluck']}  |  string {string_number} ({STANDARD_TUNING_NAME[string_number]}), fret {fret}"
             f"  |  measured f0 {harmonic_hz[0]:.2f} Hz    theoretical f0 {theoretical_hz:.2f} Hz ({cents:+.0f} cents)    onset {onset:.2f} s"
             f"  |  collected: {collection_batch(saved_at)}")
    axes[0].set_title(title + ("   NOISY" if is_noisy else ""), loc="left", fontsize=11, color="#c00000" if is_noisy else "black", fontweight="bold")


def process(project_path, pluck_table, saved_times, set_folder):
    result = json.load(open(project_path)); records = result["records"]
    project = records[0]["project"]; set_name = records[0]["set"]
    os.makedirs(f"{OUT}/by_project/{set_name}", exist_ok=True)
    pdf_path = f"{OUT}/by_project/{set_name}/{project}.pdf"
    if os.path.exists(pdf_path): return pdf_path
    aup3_path = f"{set_folder[set_name]}/{records[0]['project_file']}.aup3"
    if not os.path.exists(aup3_path): aup3_path = glob.glob(f"raw/folder*/{records[0]['project_file']}.aup3")[0]
    saved_at = saved_times[(os.path.dirname(aup3_path), os.path.basename(aup3_path))]
    source, tracks = aup3.load_tracks(aup3_path)
    signals = {t["attrs"]["name"]: aup3.track_signal(t) for t in tracks}
    usable = [r for r in records if "harmonics" in r]
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(pdf_path) as pdf:
        for page_start in range(0, len(usable), PER_PAGE):
            batch = usable[page_start: page_start + PER_PAGE]
            fig, axes = plt.subplots(PER_PAGE, 3, figsize=(22, 4.8 * PER_PAGE), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1.0], left=0.04, right=0.992, top=0.955, bottom=0.045, hspace=0.5, wspace=0.36))
            for row in range(PER_PAGE):
                if row >= len(batch):
                    for a in axes[row]: a.axis("off")
                    continue
                record = batch[row]; rate, signal = signals[record["track"]]
                noisy = bool(record.get("bursts") or record.get("other_events_in_window"))
                draw(axes[row], record, signal, rate, noisy, pluck_table[(record["project_file"], record["track"], record["pluck"])], saved_at)
            group_of = lambda record: (record["project"], record["track"])
            def draw_group_line(line_y): fig.add_artist(plt.Line2D([0.005, 0.995], [line_y, line_y], transform=fig.transFigure, color="black", lw=3))
            for row in range(1, len(batch)):
                if group_of(batch[row]) != group_of(batch[row - 1]):
                    draw_group_line((axes[row - 1][0].get_position().y0 + axes[row][0].get_position().y1) / 2)
            # lines at the page edges so a group change at a page (or pdf) junction still shows
            if page_start == 0 or group_of(usable[page_start - 1]) != group_of(batch[0]): draw_group_line(0.996)
            if page_start + PER_PAGE >= len(usable) or group_of(usable[page_start + PER_PAGE]) != group_of(batch[-1]): draw_group_line(0.004)
            pdf.savefig(fig, dpi=80); plt.close(fig)
    return pdf_path


if __name__ == "__main__":
    paths = sorted(glob.glob("out/results/*.json"))
    pluck_table = load_pluck_table(); saved_times, set_folder = load_saved_times()
    with Pool(3) as pool:
        for done in pool.starmap(process, [(p, pluck_table, saved_times, set_folder) for p in paths]): print("done", done, flush=True)
    from pypdf import PdfWriter
    for set_name in sorted(os.listdir(f"{OUT}/by_project")):
        writer = PdfWriter()
        for pdf in sorted(glob.glob(f"{OUT}/by_project/{set_name}/*.pdf")): writer.append(pdf)
        writer.write(f"{OUT}/{set_name}_harmonics_over_time_all_plucks.pdf")
    print("ALL DONE", flush=True)
