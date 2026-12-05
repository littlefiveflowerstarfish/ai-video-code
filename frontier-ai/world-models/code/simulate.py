"""Local dry run: execute every notebook cell (except pip install) in one namespace, timing each."""
import sys, time, os
os.environ.setdefault("MPLBACKEND", "Agg")
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/sim"); sys.path.insert(0, "../../tools")
from cells import C
import matplotlib.pyplot as plt
n = [0]
def show(*a, **k):
    n[0] += 1; plt.savefig(f"fig{n[0]}.png", dpi=80); plt.close("all")
plt.show = show
only = sys.argv[1:] or [k for k in C if k != "install"]
ns = {}
for k in only:
    t = time.time(); print(f"===== {k}", flush=True); exec(C[k], ns); print(f"[{time.time()-t:.1f}s]", flush=True)
