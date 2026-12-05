"""Local dry run: execute notebook cells in one namespace, timing each (numbers are for checking only, never shown).
usage: python simulate.py [cell ...]   (default: the HF part; the vLLM part runs in its own process: simulate.py vllm prefix kvq)"""
import sys, time, os, subprocess
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); from cells import C
def main():
    only = sys.argv[1:] or ["gpu", "setup", "kvsize", "nocache", "prefill", "batch", "lookup", "static"]
    ns = {}
    for k in only:
        t = time.time(); print(f"===== {k}", flush=True)
        code = C[k]
        shell = [l[1:] for l in code.splitlines() if l.startswith("!")]
        for cmd in shell:
            if k == "gpu": cmd = "nvidia-smi --query-gpu=memory.total --format=csv,noheader"   # never print the local GPU name
            if "pip install" in cmd: continue
            subprocess.run(cmd, shell=True)
        exec("\n".join(l for l in code.splitlines() if not l.startswith("!")), ns)
        import torch
        print(f"[{time.time()-t:.1f}s]  GPU peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
