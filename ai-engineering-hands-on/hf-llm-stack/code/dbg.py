import sys, os
os.environ["CUDA_VISIBLE_DEVICES"]="0"; os.environ.setdefault("CC", "gcc")
sys.path.insert(0, "../tools"); from cells import C
from IPython.core.interactiveshell import InteractiveShell
sh = InteractiveShell.instance()
for k in ["hub","tokens","model","before","data","lora"]: sh.run_cell(C[k])
sh.run_cell(C["sft"].replace("num_train_epochs=1", "max_steps=60"))
sh.run_cell('''
for n,p in model.named_parameters():
    if "lora_A" in n: print(n, p.dtype, p.requires_grad); break
print("training mode:", model.training, "gc:", getattr(model, "is_gradient_checkpointing", None))
print(">>> as is:", repr(ask(model, questions[0])[:120]))
model.eval(); print(">>> eval:", repr(ask(model, questions[0])[:120]))
print("gen cfg:", model.generation_config.eos_token_id, model.generation_config.pad_token_id, model.generation_config.bos_token_id, tok.eos_token_id, tok.pad_token_id)
''')
