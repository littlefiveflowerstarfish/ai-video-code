"""Resume the dry run from a given cell: rebuild cheap state, reload saved models, then run the rest."""
import sys, time, os
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); from cells import C
ns = {}
for k in ["setup", "basechat", "data", "mask", "lp", "ex1", "train"]:
    exec(C[k], ns)
exec('data = [encode(m) for m in train["messages"]]\nQS = ["What should I cook tonight?", "Explain why the sky is blue in two sentences.", "Give me three tips for a job interview.", "What is a black hole?", "How do plants make food?", "Plan a 3-day trip to Rome.", "Why do cats purr?", "What\'s a good way to learn to code?", "Tell me a fun fact about octopuses.", "Can you recommend a good book?"]\nfrom peft import LoraConfig', ns)
start = sys.argv[1]; keys = list(C); keys = keys[keys.index(start):]
for k in keys:
    t = time.time(); print(f"===== {k}", flush=True); exec(C[k], ns); print(f"[{time.time()-t:.1f}s]", flush=True)
