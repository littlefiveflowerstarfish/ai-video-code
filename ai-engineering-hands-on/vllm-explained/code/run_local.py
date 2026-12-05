"""Local dry run of tools/cells.py, notebook-style (one IPython kernel, ! and %% magics work).
T4 mimic: every LLM(...) / `vllm serve` gets attention_backend TRITON_ATTN (what vLLM picks on sm75) and a
gpu_memory_utilization scaled so the budget equals 0.9 x a 15 GB T4. Cells themselves stay Colab-exact.
usage: python run_local.py cell1 cell2 ...   (prints '### <cell> <seconds>' after each cell)
Logs may contain local device names: never shown."""
import os, re, sys, time
sys.path.insert(0, __file__.rsplit("/experiments/", 1)[0] + "/tools")
from cells import C
from IPython.core.interactiveshell import InteractiveShell

SCALE = 14.74 / float(os.environ.get("LOCAL_GPU_GIB", "14.74"))   # T4 total (GiB, as torch reports it) / your GPU's total
DEFAULT_UTIL = round(0.9 * SCALE, 4)


def patch_llm_calls(code):
    out, i = "", 0
    for m in re.finditer(r"(?<![\w.])LLM\(", code):
        if m.start() < i: continue
        j, depth = m.end(), 1                       # find the matching ")"
        while depth:
            depth += {"(": 1, ")": -1}.get(code[j], 0); j += 1
        args = code[m.end():j - 1]
        if "gpu_memory_utilization" in args:
            args = args.replace("gpu_memory_utilization=", f"gpu_memory_utilization={SCALE:.4f}*")
        else:
            args += f", gpu_memory_utilization={DEFAULT_UTIL}"
        args += ', attention_backend="TRITON_ATTN"'
        out += code[i:m.end()] + args + ")"; i = j
    return out + code[i:]


def local(code):
    code = patch_llm_calls(code)
    code = re.sub(r"(vllm serve \S+)", rf"\1 --attention-backend TRITON_ATTN --gpu-memory-utilization {DEFAULT_UTIL}", code)
    # SGLang: our local env stands in for Colab's /content/sgl venv; same T4-sized memory share
    code = code.replace("/content/sgl/bin/python -m sglang.launch_server",
                        f"env CUDA_HOME={SGL} \"PATH={SGL}/bin:$PATH\" {SGL}/bin/python -m sglang.launch_server --mem-fraction-static {DEFAULT_UTIL}")
    code = code.replace("/content/sgl/bin/python", f"{SGL}/bin/python")
    return code


SGL = os.environ.get("SGLANG_ENV", os.path.expanduser("~/miniforge3/envs/sglang"))  # a separate env with SGLang

if __name__ == "__main__":
    sh = InteractiveShell.instance(colors="nocolor")
    import subprocess                   # like Colab: `!cmd &` background jobs must survive the cell
    sh.system = lambda cmd: (sys.stdout.flush(), subprocess.run(cmd, shell=True, executable="/bin/bash"), None)[-1]
    for key in sys.argv[1:]:
        code = local(C[key])
        print(f"\n### RUN {key}\n" + code + "\n### OUT", flush=True)
        t = time.time(); r = sh.run_cell(code)
        print(f"\n### {key} {time.time()-t:.1f}s ok={r.success}", flush=True)
        sys.stdout.flush()
