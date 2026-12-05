# Code typed into the Kaggle notebook "Hugging Face from zero — pirate fine-tune" (exec'd by h2.py into CODES)
CODES["setup"] = '''import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"   # one T4 is plenty for a 3B model
!pip install -q -U transformers trl peft datasets huggingface_hub accelerate
import torch, transformers, trl, peft, datasets, huggingface_hub
for lib in (torch, transformers, trl, peft, datasets, huggingface_hub):
    print(f"{lib.__name__:16}{lib.__version__}")'''

CODES["login"] = '''from kaggle_secrets import UserSecretsClient
from huggingface_hub import login, whoami
login(token=UserSecretsClient().get_secret("HF_TOKEN"))   # the token never appears on screen
print("Logged in as:", whoami()["name"])'''

CODES["gpu"] = '''!nvidia-smi'''

CODES["load"] = '''import time
from transformers import pipeline
t0 = time.time()
chat = pipeline("text-generation", model="HuggingFaceTB/SmolLM3-3B",
                dtype=torch.float16, device_map="auto")   # T4: no bf16, so fp16
print(f"Loaded in {time.time() - t0:.0f} s")'''

CODES["ask"] = '''def ask(question):
    msgs = [{"role": "system", "content": "/no_think"},   # /no_think = answer directly, no <think> rambling
            {"role": "user", "content": question}]
    out = chat(msgs, max_new_tokens=200, do_sample=False, return_full_text=False)
    return out[0]["generated_text"].strip()

print(ask("Explain what Hugging Face is in two sentences."))'''

CODES["before"] = '''# BEFORE fine-tuning
print(ask("How do I boil an egg?"))'''

CODES["make_data"] = '''from datasets import load_dataset, Dataset
src = load_dataset("yahma/alpaca-cleaned", split="train")
src = src.filter(lambda r: r["input"] == "" and len(r["instruction"]) < 160)
src = src.shuffle(seed=0).select(range(400))

PIRATE = "Speak like a pirate. Keep answers under 120 words. /no_think"
chat.tokenizer.padding_side = "left"
rows, t0 = [], time.time()
for i in range(0, 400, 16):
    qs = src[i:i + 16]["instruction"]
    outs = chat([[{"role": "system", "content": PIRATE}, {"role": "user", "content": q}] for q in qs],
                batch_size=16, max_new_tokens=200, do_sample=False, return_full_text=False)
    for q, o in zip(qs, outs):
        rows.append({"messages": [{"role": "user", "content": q},
                                  {"role": "assistant", "content": o[0]["generated_text"].strip()}]})
    print(f"{len(rows):3d}/400 answers   {time.time() - t0:4.0f} s")
pirate_ds = Dataset.from_list(rows)
print(pirate_ds[0]["messages"])'''

CODES["push_data"] = '''REPO_DS = "your-hf-username/pirate-instructions-400"
pirate_ds.push_to_hub(REPO_DS)'''

CODES["card_data"] = '''from huggingface_hub import DatasetCard
card = DatasetCard.load(REPO_DS)
card.data.license = "cc-by-4.0"
card.data.language = ["en"]
card.data.task_categories = ["text-generation"]
card.data.tags = ["pirate", "sft", "synthetic"]
card.text = """
# Pirate instructions (400)

400 chats for teaching a model to always answer like a pirate (from the "Hugging Face from zero" video).

- **Prompts:** 400 instructions from [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned)
  (CC-BY-4.0): rows with an empty `input` and under 160 characters, shuffled with seed 0.
- **Answers:** written by [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) (Apache-2.0)
  with the system prompt "Speak like a pirate. Keep answers under 120 words." That prompt is not stored,
  so a model trained on this data learns the style without being asked.
- **Format:** `messages` = [user, assistant]. **Licence:** CC-BY-4.0; please credit yahma/alpaca-cleaned and Stanford Alpaca.
"""
card.push_to_hub(REPO_DS)'''

CODES["train"] = '''from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
train_ds = load_dataset(REPO_DS, split="train").map(   # straight back from the Hub
    lambda r: {"messages": [{"role": "system", "content": "/no_think"}] + r["messages"]})
args = SFTConfig(
    output_dir="smollm3-pirate-lora",
    num_train_epochs=2, per_device_train_batch_size=4, gradient_accumulation_steps=4,
    learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=10,
    max_length=512, assistant_only_loss=True,      # learn the answers, not the questions
    fp16=True, gradient_checkpointing=True, logging_steps=5, report_to="none",
    push_to_hub=True, hub_model_id="your-hf-username/smollm3-pirate-lora",
)
chat.tokenizer.padding_side = "right"
trainer = SFTTrainer(model=chat.model, args=args, train_dataset=train_ds, processing_class=chat.tokenizer,
                     peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                            target_modules="all-linear", task_type="CAUSAL_LM"))
t0 = time.time()
trainer.train()
print(f"Trained in {(time.time() - t0) / 60:.1f} min")'''

CODES["push_lora"] = '''trainer.push_to_hub(dataset_name=REPO_DS)   # the small LoRA adapter + an auto-written model card'''

CODES["merge"] = '''merged = trainer.model.merge_and_unload()   # fold the adapter into the base weights
merged.config.use_cache = True
merged.push_to_hub("your-hf-username/smollm3-pirate")
chat.tokenizer.push_to_hub("your-hf-username/smollm3-pirate")'''

CODES["after"] = '''# AFTER fine-tuning: same question, same settings, still no pirate prompt
chat.model = merged.eval()
chat.tokenizer.padding_side = "left"
print(ask("How do I boil an egg?"))'''

# ---- files typed into the Space's browser editor (your-hf-username/pirate-smollm, Gradio 6 on ZeroGPU) ----
CODES["space_app"] = '''import spaces   # first: ZeroGPU's helper
import gradio as gr, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "your-hf-username/smollm3-pirate"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")

def text(c):   # Gradio 6 history: content is a str or a list of {"type": "text", "text": ...}
    if isinstance(c, list):
        return "".join(text(x) for x in c)
    return c.get("text", "") if isinstance(c, dict) else str(c)

@spaces.GPU(duration=30)   # borrow a GPU only while answering
def reply(message, history):
    msgs = [{"role": m["role"], "content": text(m["content"])} for m in history]
    msgs.append({"role": "user", "content": message})
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                                     return_tensors="pt", return_dict=True).to("cuda")
    out = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7)
    return tok.decode(out[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)

demo = gr.ChatInterface(reply, title="Pirate SmolLM 🏴‍☠️",
                        description="SmolLM3-3B fine-tuned on 400 pirate answers. No system prompt!",
                        examples=["How do I boil an egg?", "What is Hugging Face?"])
demo.launch()
'''

CODES["space_req"] = '''transformers
torch
accelerate
'''

CODES["fix_torchao"] = '''# Kaggle's image ships an old torchao that the new peft refuses to import → remove it (we don't use it)
!pip uninstall -y -q torchao'''

CODES["after2"] = '''print(ask("Explain what Hugging Face is in two sentences."))'''

# model card for your-hf-username/smollm3-pirate (edited in the browser)
CODES["card_yaml"] = '''license: apache-2.0
base_model: HuggingFaceTB/SmolLM3-3B
datasets:
- your-hf-username/pirate-instructions-400
language:
- en
pipeline_tag: text-generation
'''
CODES["card_body"] = '''
# Pirate SmolLM 🏴‍☠️

[HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) fine-tuned with LoRA (TRL `SFTTrainer`, 2 epochs, r=16)
on [your-hf-username/pirate-instructions-400](https://huggingface.co/datasets/your-hf-username/pirate-instructions-400),
then merged. It answers like a pirate **without any system prompt**. Made for the "Hugging Face from zero" video
on a free Kaggle T4. Adapter only: [your-hf-username/smollm3-pirate-lora](https://huggingface.co/your-hf-username/smollm3-pirate-lora).
Try it: [Pirate SmolLM Space](https://huggingface.co/spaces/your-hf-username/pirate-smollm).

```python
from transformers import pipeline
chat = pipeline("text-generation", model="your-hf-username/smollm3-pirate")
msgs = [{"role": "system", "content": "/no_think"}, {"role": "user", "content": "How do I boil an egg?"}]
print(chat(msgs, max_new_tokens=200)[0]["generated_text"][-1]["content"])
```

It only learned a *style*: facts are as (un)reliable as the 3B base model.
'''
