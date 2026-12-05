import time, torch, sys
torch.cuda.set_per_process_memory_fraction(15/torch.cuda.get_device_properties(0).total_memory*2**30)
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig
M = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-0.5B"
ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
print(ds)
print(ds["train_sft"][0]["messages"][:2])
tok = AutoTokenizer.from_pretrained(M + "-Instruct")
model = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16, device_map="cuda")
q = [{"role": "user", "content": "Hi! Can you suggest a quick, healthy breakfast?"}]
def ask(m, msgs):
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
    out = m.generate(**ids, max_new_tokens=80, do_sample=False)
    return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=False)
print("BEFORE:", repr(ask(model, q)))
cfg = SFTConfig(output_dir="outputs/sft1", per_device_train_batch_size=8, gradient_accumulation_steps=1, num_train_epochs=1,
                learning_rate=2e-4, max_length=512, logging_steps=10, fp16=True, bf16=False, report_to="none", save_strategy="no",
                assistant_only_loss=False)
tr = SFTTrainer(model=model, args=cfg, train_dataset=ds["train_sft"].select_columns(["messages"]), processing_class=tok,
                peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
tr.model.print_trainable_parameters()
t = time.time(); tr.train(); print("train s", time.time() - t, "peak GB", torch.cuda.max_memory_allocated()/2**30)
print("AFTER:", repr(ask(tr.model, q)))
