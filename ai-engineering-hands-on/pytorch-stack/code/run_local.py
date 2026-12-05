"""Local dry run of tools/cells.py, notebook-style (one IPython kernel, ! and % magics work).
Colab mimic: torch 2.14.1+cu130 / triton 3.8.0 venv, torch memory capped at a T4's 14.74 GiB, 2 CPUs (sched_setaffinity), fp16.
usage: python run_local.py cell1 cell2 ...   (prints '### <cell> <seconds>' after each cell)
Logs may contain local device names: never shown."""
import os, sys, time
os.sched_setaffinity(0, {0, 1})
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
# os.environ.setdefault("CC", "<path to your C/C++ compiler>")  # only if torch.compile cannot find one
os.environ.setdefault("CUDA_HOME", __file__.rsplit("/", 1)[0] + "/cudahome")
# os.environ.setdefault("CXX", "<path to your C/C++ compiler>")  # only if torch.compile cannot find one
sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0] + "/tools")
from cells import C
from IPython.core.interactiveshell import InteractiveShell
import torch

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(14.74 / (torch.cuda.get_device_properties(0).total_memory / 2**30))
    sh = InteractiveShell.instance(colors="nocolor")
    import subprocess
    sh.system = lambda cmd: (sys.stdout.flush(), subprocess.run(cmd, shell=True, executable="/bin/bash"), None)[-1]
    for key in sys.argv[1:]:
        code = C[key]
        print(f"\n### RUN {key}\n" + code + "\n### OUT", flush=True)
        t = time.time(); r = sh.run_cell(code)
        print(f"\n### {key} {time.time()-t:.1f}s ok={r.success}", flush=True)
