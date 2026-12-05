"""Local dry run of tools/cells.py, notebook-style (one IPython kernel, ! magics work).
T4 mimic: torch capped at a T4's 14.74 GiB; every vLLM memory share scaled to the same budget. fp16 as on the T4.
usage: python run_local.py cell1 cell2 ...   (prints '### <cell> <seconds>' after each cell)
Logs may contain local device names: never shown."""
import os, re, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# os.environ.setdefault("CC", "<path to your C/C++ compiler>")  # only if torch.compile cannot find one
sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0] + "/tools")
from cells import C
from IPython.core.interactiveshell import InteractiveShell
import torch

TOTAL = torch.cuda.get_device_properties(0).total_memory / 2**30
SCALE = 14.74 / TOTAL


def local(code):
    code = re.sub(r"(gpu_memory_utilization=)([\d.]+)", lambda m: f"{m.group(1)}{float(m.group(2)) * SCALE:.4f}", code)
    return code


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(SCALE)
    sh = InteractiveShell.instance(colors="nocolor")
    import subprocess
    sh.system = lambda cmd: (sys.stdout.flush(), subprocess.run(cmd, shell=True, executable="/bin/bash"), None)[-1]
    for key in sys.argv[1:]:
        code = local(C[key])
        print(f"\n### RUN {key}\n" + code + "\n### OUT", flush=True)
        t = time.time(); r = sh.run_cell(code)
        print(f"\n### {key} {time.time()-t:.1f}s ok={r.success}", flush=True)
