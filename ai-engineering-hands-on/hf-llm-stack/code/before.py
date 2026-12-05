import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
M="HuggingFaceTB/SmolLM2-360M"; tok=AutoTokenizer.from_pretrained(M+"-Instruct")
m=AutoModelForCausalLM.from_pretrained(M, dtype=torch.float16, device_map="cuda")
for q in ["Hi! Can you suggest a quick, healthy breakfast?", "What's a good way to fall asleep faster?"]:
    ids=tok.apply_chat_template([{"role":"user","content":q}],add_generation_prompt=True,return_tensors="pt",return_dict=True).to("cuda")
    o=m.generate(**ids,max_new_tokens=80,do_sample=False); print(repr(tok.decode(o[0,ids["input_ids"].shape[1]:])))
