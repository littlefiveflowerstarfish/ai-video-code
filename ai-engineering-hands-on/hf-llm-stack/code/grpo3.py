import time, re, sys, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import GRPOTrainer, GRPOConfig
M = "Qwen/Qwen2.5-1.5B-Instruct"
torch.cuda.set_per_process_memory_fraction(10.5/torch.cuda.get_device_properties(0).total_memory*2**30)
SYS = "Solve the math problem step by step. At the end, write the final number inside <answer> </answer>."
def fmt(x):
    return {"prompt": [{"role": "system", "content": SYS}, {"role": "user", "content": x["question"]}],
            "answer": x["answer"].split("####")[-1].strip().replace(",", "")}
gsm = load_dataset("openai/gsm8k", "main")
train = gsm["train"].map(fmt, remove_columns=gsm["train"].column_names)
test = gsm["test"].select(range(100)).map(fmt, remove_columns=gsm["test"].column_names)
NUM = re.compile(r"<answer>\s*\$?(-?[\d,]*\.?\d+)\s*</answer>")
def extract(t):
    m = NUM.findall(t); return m[-1].replace(",", "").rstrip(".") if m else None
def correct(completions, answer, **kw):
    out = []
    for c, a in zip(completions, answer):
        g = extract(c[0]["content"])
        try: out.append(1.0 if g is not None and float(g) == float(a) else 0.0)
        except ValueError: out.append(0.0)
    return out
FMT = re.compile(r"^<think>.*?</think>\s*<answer>.*?</answer>\s*$", re.S)
def format_ok(completions, **kw):
    return [0.5 if FMT.match(c[0]["content"].strip()) else 0.0 for c in completions]
tok = AutoTokenizer.from_pretrained(M); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16, device_map="cuda")
def evaluate(m, n=100):
    m.eval(); ok = fm = 0
    for i in range(0, n, 25):
        b = test.select(range(i, min(n, i + 25)))
        enc = tok.apply_chat_template(list(b["prompt"]), add_generation_prompt=True, return_tensors="pt", return_dict=True, padding=True).to("cuda")
        with torch.no_grad(): o = m.generate(**enc, max_new_tokens=400, do_sample=False)
        for j, a in enumerate(b["answer"]):
            t = tok.decode(o[j, enc["input_ids"].shape[1]:], skip_special_tokens=True); g = extract(t)
            fm += g is not None
            try: ok += g is not None and float(g) == float(a)
            except ValueError: pass
    return ok / n, fm / n, t
t = time.time(); print("BEFORE acc, format:", evaluate(model)[:2], "eval s", time.time() - t)
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
cfg = GRPOConfig(output_dir="outputs/grpo1", per_device_train_batch_size=16, gradient_accumulation_steps=2, num_generations=8, max_completion_length=320,
                 learning_rate=1e-5 * 0 + 5e-5, max_steps=STEPS, logging_steps=1, fp16=True, bf16=False, report_to="none", save_strategy="no",
                 temperature=1.0, use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=float(sys.argv[2]) if len(sys.argv) > 2 else 0.1)
tr = GRPOTrainer(model=model, args=cfg, train_dataset=train, reward_funcs=[correct], processing_class=tok,
                 peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
t = time.time(); tr.train(); print("train s", time.time() - t, "peak GB", torch.cuda.max_memory_allocated() / 2**30)
for h in tr.state.log_history:
    if "reward" in h: print(h.get("step"), round(h["reward"], 3), {k: round(v, 3) for k, v in h.items() if "rewards/" in k and "mean" in k})
a = evaluate(tr.model); print("AFTER acc, format:", a[:2]); print(a[2][-400:])
