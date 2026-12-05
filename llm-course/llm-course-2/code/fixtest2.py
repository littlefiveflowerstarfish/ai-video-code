import sys, os, time; os.environ["MPLBACKEND"]="Agg"
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); from cells import C
ns = {}
for k in ["setup", "basechat", "data", "mask", "lp", "ex1", "train"]: exec(C[k], ns)
ns["inst"] = ns["base"]
mode = sys.argv[1]
if mode == "rows":
    exec(C["lora"], ns)
    exec('''
E = lora.get_input_embeddings().weight; E.requires_grad_(True)
keep = torch.zeros(E.shape[0], 1, device=E.device); keep[[IM_START, IM_END]] = 1
E.register_hook(lambda g: g * keep)
data = [encode(m) for m in train["messages"]]
base.to("cpu"); torch.cuda.empty_cache()
train_sft(lora, data, lr=2e-4, log_every=1000)
for q in ["What should I cook tonight?", "What is a black hole?", "Give me three tips for a job interview."]:
    print("rows:", chat(lora, q, stop=(EOT,), max_new_tokens=80).replace("\\n"," ")[:200])
print("rows: norms", E.norm(dim=1)[[IM_START, IM_END]].tolist())
''', ns)
else:
    exec('''
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
cfg = SFTConfig(output_dir="sft-trl-test", num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=2,
    learning_rate=2e-4, lr_scheduler_type="linear", warmup_steps=20, max_grad_norm=1.0, assistant_only_loss=True,
    eos_token="<|im_end|>", max_length=512, fp16=True, logging_steps=100, report_to="none", seed=0)
trainer = SFTTrainer(model=MODEL, args=cfg, train_dataset=train.select_columns(["messages"]), processing_class=AutoTokenizer.from_pretrained(MODEL),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM", modules_to_save=["embed_tokens"]))
trainer.model.print_trainable_parameters()
trainer.train()
m = trainer.model.merge_and_unload().eval()
for q in ["What should I cook tonight?", "What is a black hole?", "Give me three tips for a job interview."]:
    print("trl:", chat(m, q, stop=(EOT,), max_new_tokens=80).replace("\\n"," ")[:200])
''', ns)
