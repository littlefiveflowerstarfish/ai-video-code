import sys, os; os.environ["MPLBACKEND"]="Agg"
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__))); from cells import C
ns = {}
for k in ["setup", "basechat", "data", "mask", "lp", "ex1", "train"]: exec(C[k], ns)
ns["inst"] = ns["base"]; exec(C["lora"], ns)
mode = sys.argv[1]
exec(f'''
import torch
E = lora.get_input_embeddings().weight
with torch.no_grad():
    if "{mode}" == "mean": E[[IM_START, IM_END]] = E[:151643].mean(0)
    else: E[IM_END] = E[EOT]
data = [encode(m) for m in train["messages"]]
base.to("cpu"); torch.cuda.empty_cache()
train_sft(lora, data, lr=2e-4, log_every=1000)
lora.generation_config.eos_token_id = [IM_END, EOT]
for q in ["What should I cook tonight?", "What is a black hole?", "Give me three tips for a job interview."]:
    print("{mode}:", chat(lora, q, stop=(EOT,), max_new_tokens=80).replace("\\n"," ")[:200])
''', ns)
