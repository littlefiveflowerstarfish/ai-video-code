"""Local dry run: execute every notebook cell (except pip install) in one namespace, timing each."""
import sys, time, os
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); from cells import C
only = sys.argv[1:] or [k for k in C if k != "install"]
ns = {}
for k in only:
    t = time.time(); print(f"===== {k}", flush=True); exec(C[k], ns); import resource, psutil; print(f"[{time.time()-t:.1f}s]  RSS now {psutil.Process().memory_info().rss/2**30:.1f} GiB  peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.1f} GiB", flush=True)
