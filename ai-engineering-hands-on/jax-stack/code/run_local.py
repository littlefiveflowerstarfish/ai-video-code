"""Local dry run of tools/cells.py, notebook-style (one IPython kernel; ! and % magics work), on CPU in jaxenv
(jax/jaxlib 0.11.2, flax 0.12.12 after the install cell, optax 0.2.9, orbax-checkpoint 0.12.13, grain 0.2.19: the Colab TPU image).
usage: jaxenv/bin/python run_local.py [cell ...]     (no cells = tools/cells.py ORDER)
prints '### RUN <cell>' + code + '### OUT', then '### <cell> <seconds>s ok=<bool>' after each cell.
env:
  JAXDRY_DIR=<dir>        working directory (input.txt, ckpt/, jax-trace/, shard8.py ... land here)
  JAXDRY_CPU=1            (default) CPU-only bypasses, applied ONLY here, never in the cells:
                          the TPU assert becomes a print, Pallas runs with interpret=True, the Pallas sweep uses N=1024 only
  JAXDRY_STEPS=<n>        shrink the 2,500 training steps (and the speed-card step counts) for a quick pass
  JAXDRY_STOP=<n>         convergence check only: keep the 2,500-step schedule but stop the train loop at step n
  JAXDRY_EVERY=<n>        convergence check only: val loss every n steps instead of 500
  JAXDRY_DT=float32       convergence check only: compute in float32 (bf16 matmuls are very slow on a CPU)
  JAXDRY_LOG_COMPILES=1   log every XLA compile (to check that eval/train toggling does not recompile train_step)
Logs contain local paths/device details: never shown. Local timings are for checking only."""
import os, sys, time, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]   # !python / !pip = jaxenv
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
from cells import C, ORDER

CPU = os.environ.get("JAXDRY_CPU", "1") == "1"
STEPS = os.environ.get("JAXDRY_STEPS")
PATCH = {}
if CPU:
    PATCH["versions"] = [('assert d.platform == "tpu", "no TPU here: Runtime > Change runtime type > v5e-1 TPU"',
                          'print("[dry-run: TPU assert bypassed]")')]
    PATCH["pallas_sweep"] = [("for N in (1024, 4096, 8192):", "for N in (1024,):"), ("n=10", "n=1")]
if STEPS:
    s = int(STEPS)
    PATCH["optimizer"] = [("STEPS = 2500", f"STEPS = {s}")]
    PATCH["train"] = [("step % 500 == 0", f"step % {max(s // 5, 1)} == 0")]
    PATCH["speed"] = [("range(30)", "range(12)"), ("range(50)", "range(10)"), ("/ 50", "/ 10")]

if os.environ.get("JAXDRY_STOP") or os.environ.get("JAXDRY_EVERY"):
    PATCH["train"] = [("for step in range(STEPS + 1):", f"for step in range({os.environ.get('JAXDRY_STOP', 'STEPS')} + 1):"),
                      ("step % 500 == 0", f"step % {os.environ.get('JAXDRY_EVERY', '500')} == 0")]
if os.environ.get("JAXDRY_DT"):
    PATCH["model"] = [("DT = jnp.bfloat16", f"DT = jnp.{os.environ['JAXDRY_DT']}")]

PRE = """
import matplotlib.pyplot as _plt
_n = [0]
def _show(*a, **k):
    _n[0] += 1; _plt.gcf().savefig(f"chart_{_n[0]}.png", dpi=110, bbox_inches="tight"); print(f"[saved chart_{_n[0]}.png]")
_plt.show = _show
"""
PRE_PALLAS = """
import jax.experimental.pallas as _pl
_orig_pallas_call = _pl.pallas_call
def _pallas_call_interpret(*a, **k):
    k.setdefault("interpret", True)          # CPU has no Mosaic compiler: run the kernel in the Pallas interpreter
    return _orig_pallas_call(*a, **k)
_pl.pallas_call = _pallas_call_interpret
"""


def kill_children():
    me = str(os.getpid())
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/stat") as fh:
                ppid = fh.read().rsplit(")", 1)[1].split()[1]
        except OSError:
            continue
        if ppid == me:
            try:
                os.kill(int(pid), 15)
            except OSError:
                pass


if __name__ == "__main__":
    wd = os.environ.get("JAXDRY_DIR", os.path.join(HERE, "dry"))
    os.makedirs(wd, exist_ok=True); os.chdir(wd)
    from IPython.core.interactiveshell import InteractiveShell
    sh = InteractiveShell.instance(colors="nocolor")
    sh.system = lambda cmd: (sys.stdout.flush(), subprocess.run(cmd, shell=True, executable="/bin/bash"), None)[-1]
    sh.run_cell(PRE, silent=True)
    if os.environ.get("JAXDRY_LOG_COMPILES") == "1":
        sh.run_cell("import jax; jax.config.update('jax_log_compiles', True)", silent=True)
    keys = sys.argv[1:] or ORDER
    try:
        for key in keys:
            code = C[key]
            for old, new in PATCH.get(key, []):
                assert old in code, f"patch target missing in {key}: {old}"
                code = code.replace(old, new)
            if CPU and key == "pallas_add":
                sh.run_cell(PRE_PALLAS, silent=True)
            print(f"\n### RUN {key}\n" + code + "\n### OUT", flush=True)
            t = time.time(); r = sh.run_cell(code)
            sys.stdout.flush(); sys.stderr.flush()
            print(f"\n### {key} {time.time() - t:.1f}s ok={r.success}", flush=True)
    finally:
        kill_children()
