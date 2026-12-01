import sys, glob, os
sys.path.insert(0, os.getcwd())
import matplotlib; matplotlib.use("Agg")
import matplotlib.figure
import harmonics_over_time_pdf as module

class Stop(Exception): pass
def dump(fig, *args, **kwargs):
    renderer = fig.canvas.get_renderer()
    width = fig.bbox.width
    for axis_index, ax in enumerate(fig.axes[:3]):
        position = ax.get_position()
        tight = ax.get_tightbbox(renderer)
        print(f"axes {axis_index}: position x0={position.x0:.3f} x1={position.x1:.3f}  tight x0={tight.x0/width:.3f} x1={tight.x1/width:.3f}")
        for child in ax.get_children():
            try:
                extent = child.get_window_extent(renderer)
            except Exception:
                continue
            if extent.x1 / width > position.x1 + 0.01 or extent.x0 / width < position.x0 - 0.05:
                print("   ", type(child).__name__, getattr(child, "get_text", lambda: "")()[:30], f"{extent.x0/width:.3f}-{extent.x1/width:.3f}")
    raise Stop
matplotlib.figure.Figure.savefig = dump
from matplotlib.backends import backend_pdf
backend_pdf.PdfPages.savefig = lambda self, fig, **kw: dump(fig)
module.OUT = "sanity/out"
path = sorted(glob.glob("out/results/*.json"))[0]
table = module.load_pluck_table(); saved, folders = module.load_saved_times()
try: module.process(path, table, saved, folders)
except Stop: pass
