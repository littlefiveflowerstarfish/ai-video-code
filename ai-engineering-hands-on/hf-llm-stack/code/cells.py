"""HF LLM stack walkthrough notebook (free Colab T4), cell by cell: exactly what viewers see typed in Colab.
Dry-run locally with experiments/run_local.py (T4-like memory; Colab-exact code otherwise).
Story: Hub -> safetensors -> tokenizer + chat template -> pipeline -> AutoModel -> datasets -> PEFT/LoRA -> TRL SFT
(base SmolLM2-360M learns to chat) -> bitsandbytes 4-bit -> TRL GRPO (Qwen2.5-1.5B-Instruct, GSM8K, reward = answer in
<answer> tags is correct) -> merge -> vLLM."""
C = {}

# ---------------------------------------------------------------- setup
C["gpu"] = '''!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader'''

C["install"] = '''%time !uv pip install -q --system -U "trl[vllm]" peft datasets bitsandbytes'''
# -> then Runtime > Restart session (the install replaces torch)

C["versions"] = '''import importlib, warnings
warnings.filterwarnings("ignore")                  # hide noisy library warnings in the outputs
for lib in ["transformers", "trl", "peft", "datasets", "accelerate", "tokenizers", "safetensors",
            "huggingface_hub", "bitsandbytes", "vllm", "torch"]:
    print(f"{lib:16}", importlib.import_module(lib).__version__)'''

# ---------------------------------------------------------------- 1. the Hub and safetensors
C["hub"] = '''from huggingface_hub import snapshot_download
import os

BASE = "HuggingFaceTB/SmolLM2-360M"                # a small BASE model: pretrained, never taught to chat
path = snapshot_download(BASE)                     # downloads the repo into the local cache
for f in sorted(os.listdir(path)):
    print(f"{f:28} {os.path.getsize(os.path.join(path, f)) / 1e6:8.1f} MB")'''

C["safetensors"] = '''from safetensors import safe_open
import math

with safe_open(f"{path}/model.safetensors", framework="pt") as f:   # reads only the header, not the weights
    names = list(f.keys())
    shapes = {n: f.get_slice(n).get_shape() for n in names}
for n in names[:6]:
    print(f"{n:52} {shapes[n]}")
print(f"... {len(names)} tensors, {sum(math.prod(s) for s in shapes.values()) / 1e6:.0f} M numbers in total")'''

# ---------------------------------------------------------------- 2. tokenizer + chat template
C["tokens"] = '''from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(BASE + "-Instruct")     # same vocabulary, plus a chat template
ids = tok("Hugging Face makes LLMs easy")["input_ids"]
print(ids)
print(tok.convert_ids_to_tokens(ids))

chat = [{"role": "user", "content": "Hi! Can you suggest a quick, healthy breakfast?"}]
print(tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))'''

# ---------------------------------------------------------------- 3. transformers: pipeline, then the real objects
C["pipeline"] = '''import torch
from transformers import pipeline

chatbot = pipeline("text-generation", model=BASE + "-Instruct", dtype=torch.float16, device=0)
out = chatbot(chat, max_new_tokens=60, do_sample=False)
print(out[0]["generated_text"][-1]["content"])
del chatbot'''

C["model"] = '''import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map="cuda")   # T4: fp16, no bf16
print(model)
print(f"{model.num_parameters() / 1e6:.0f} M parameters")'''

C["before"] = '''def ask(m, question, max_new_tokens=80):
    msgs = [{"role": "user", "content": question}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(m.device)
    out = m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

questions = ["Hi! Can you suggest a quick, healthy breakfast?", "What's a good way to fall asleep faster?"]
for q in questions:
    print(">>> BASE MODEL:", ask(model, q)[:300], "\\n")'''

# ---------------------------------------------------------------- 4. datasets
C["data"] = '''from datasets import load_dataset

ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
print(ds)
for msg in ds["train_sft"][0]["messages"][:4]:
    print(f'{msg["role"]:>9}: {msg["content"]}')
train_ds = ds["train_sft"].select_columns(["messages"])      # Arrow table, memory-mapped from disk'''

# ---------------------------------------------------------------- 5. PEFT / LoRA
C["lora"] = '''from peft import LoraConfig, get_peft_model

lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lora)          # wraps every linear layer with two small trainable matrices
model.print_trainable_parameters()
print(model.base_model.model.model.layers[0].self_attn.q_proj)'''

# ---------------------------------------------------------------- 6. TRL SFT
C["sft"] = '''from trl import SFTTrainer, SFTConfig

args = SFTConfig(output_dir="smollm2-chat", num_train_epochs=1, per_device_train_batch_size=8,
                 learning_rate=2e-4, max_length=512, fp16=True, logging_steps=25, report_to="none")
trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, processing_class=tok)
print(trainer.accelerator.state)             # Trainer runs on Accelerate
trainer.train()'''

C["after"] = '''model.eval()                                     # back to inference mode (training turned the KV cache off)
for q in questions:
    print(">>> AFTER SFT:", ask(model, q), "\\n")
model.save_pretrained("smollm2-chat-lora")       # saves only the adapter
!ls -lh smollm2-chat-lora'''

# ---------------------------------------------------------------- 7. bitsandbytes
C["quant"] = '''import gc
from transformers import BitsAndBytesConfig
del model, trainer; gc.collect(); torch.cuda.empty_cache()

QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
m16 = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float16, device_map="cuda")
print(f"fp16 : {m16.get_memory_footprint() / 1e9:.2f} GB")
del m16; gc.collect(); torch.cuda.empty_cache()
q4 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
m4 = AutoModelForCausalLM.from_pretrained(QWEN, quantization_config=q4, device_map="cuda")
print(f"4-bit: {m4.get_memory_footprint() / 1e9:.2f} GB")
del m4; gc.collect(); torch.cuda.empty_cache()'''

# ---------------------------------------------------------------- 8. TRL GRPO
C["grpo_data"] = '''import re
SYSTEM = "Solve the math problem step by step. At the end, write the final number inside <answer> </answer>."

def to_prompt(x):
    return {"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": x["question"]}],
            "answer": x["answer"].split("####")[-1].strip().replace(",", "")}

gsm = load_dataset("openai/gsm8k", "main")
train = gsm["train"].map(to_prompt, remove_columns=["question"])
test = gsm["test"].select(range(50)).map(to_prompt, remove_columns=["question"])

def extract(text):
    found = re.findall(r"<answer>\\s*\\$?(-?[\\d,]*\\.?\\d+)\\s*</answer>", text)
    return float(found[-1].replace(",", "")) if found else None

def correct(completions, answer, **kwargs):        # the reward: 1 if the tagged answer is right, else 0
    return [1.0 if extract(c[0]["content"]) == float(a) else 0.0 for c, a in zip(completions, answer)]

print(train[0]["prompt"][1]["content"][:200], "...")
print("answer:", train[0]["answer"])'''

C["grpo_before"] = '''tok = AutoTokenizer.from_pretrained(QWEN, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float16, device_map="cuda")

def score(m):                                       # greedy answers to 50 test problems we never train on
    m.eval(); right = tagged = 0
    for i in range(0, 50, 25):
        batch = test.select(range(i, i + 25))
        enc = tok.apply_chat_template(list(batch["prompt"]), add_generation_prompt=True, padding=True,
                                      return_tensors="pt", return_dict=True).to("cuda")
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=400, do_sample=False)
        for j, a in enumerate(batch["answer"]):
            got = extract(tok.decode(out[j, enc["input_ids"].shape[1]:], skip_special_tokens=True))
            tagged += got is not None; right += got == float(a)
    return right / 50, tagged / 50

acc, tagged = score(model)
print(f">>> BEFORE: {acc:.0%} correct, {tagged:.0%} used the <answer> tag")'''

C["grpo"] = '''from trl import GRPOTrainer, GRPOConfig

args = GRPOConfig(output_dir="qwen-gsm8k-grpo", max_steps=30, learning_rate=5e-5,
                  per_device_train_batch_size=16, num_generations=8,   # 2 problems x 8 answers per step
                  max_completion_length=320, fp16=True, gradient_checkpointing=True, logging_steps=1,
                  use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3,
                  vllm_max_model_length=1024, report_to="none")
trainer = GRPOTrainer(model=model, args=args, train_dataset=train, reward_funcs=correct,
                      processing_class=tok, peft_config=LoraConfig(r=16, lora_alpha=32,
                      target_modules="all-linear", task_type="CAUSAL_LM"))
trainer.train()'''

C["grpo_plot"] = '''import matplotlib.pyplot as plt
plt.style.use("dark_background")
r = [h["reward"] for h in trainer.state.log_history if "reward" in h]
smooth = [sum(r[max(0, i - 4):i + 1]) / len(r[max(0, i - 4):i + 1]) for i in range(len(r))]
plt.figure(figsize=(8, 3.5)); plt.plot(r, alpha=0.35, label="reward per step"); plt.plot(smooth, lw=3, label="5-step average")
plt.xlabel("training step"); plt.ylabel("mean reward"); plt.ylim(0, 1.05); plt.legend(); plt.show()'''

C["grpo_after"] = '''model = trainer.model
acc, tagged = score(model)
print(f">>> AFTER:  {acc:.0%} correct, {tagged:.0%} used the <answer> tag")'''

# ---------------------------------------------------------------- 9. merge and serve with vLLM
C["merge"] = '''merged = model.merge_and_unload()                # fold the LoRA matrices into the weights
merged.save_pretrained("qwen-gsm8k-grpo-merged"); tok.save_pretrained("qwen-gsm8k-grpo-merged")
# merged.push_to_hub("your-name/qwen-gsm8k-grpo", private=True)   # needs a Hugging Face write token
!du -sh qwen-gsm8k-grpo-merged
del trainer, model, merged; gc.collect(); torch.cuda.empty_cache()'''

C["serve"] = '''from vllm import LLM, SamplingParams

llm = LLM("qwen-gsm8k-grpo-merged", dtype="half", max_model_len=2048, gpu_memory_utilization=0.5)
q = "A baker makes 48 muffins and sells them in boxes of 6. Each box costs $4. How much money does she make?"
out = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
               SamplingParams(temperature=0, max_tokens=300))
print(out[0].outputs[0].text)'''

ORDER = ["gpu", "install",                                    # -> Runtime > Restart session
         "versions",
         "hub", "safetensors", "tokens", "pipeline", "model", "before",
         "data", "lora", "sft", "after",
         "quant",
         "grpo_data", "grpo_before", "grpo", "grpo_plot", "grpo_after",
         "merge", "serve"]
