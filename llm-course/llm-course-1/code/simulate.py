import sys, time; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); from cells import C
ns = {}
for k, v in C.items():
    t = time.time(); print(f"===== {k}"); exec(v, ns); print(f"[{time.time()-t:.1f}s]")
