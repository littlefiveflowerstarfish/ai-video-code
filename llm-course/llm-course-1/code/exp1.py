"""Local dry run of the lesson notebook (parts 1-3): tokens, model shapes, next-token distribution, sampling."""
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.manual_seed(0)
dev = "cuda"
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(dev).eval()
print("params", sum(p.numel() for p in model.parameters()))
c = model.config
print("layers", c.num_hidden_layers, "hidden", c.hidden_size, "heads", c.num_attention_heads, c.num_key_value_heads, "vocab", c.vocab_size, "len(tok)", len(tok))

# 1. tokens
for s in ["Hello world", "Hello, world!", "unbelievable", " strawberry", "strawberry", "1234567", "我喜欢学习", "def add(a, b):"]:
    ids = tok(s)["input_ids"]
    print(repr(s), len(ids), ids, [tok.decode([i]) for i in ids])

msgs = [{"role": "user", "content": "What is the capital of France?"}]
chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(repr(chat)); print("chat tokens", len(tok(chat)["input_ids"]))

# 2. shapes
ids = tok("The capital of France is", return_tensors="pt").input_ids.to(dev)
with torch.no_grad():
    out = model(ids)
print("input", ids.shape, "logits", out.logits.shape)
logits = out.logits[0, -1]
probs = F.softmax(logits, -1)
top = probs.topk(10)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode([i])!r:>12} {p:.3f} logit {logits[i]:.2f}")

def show_temp(logits, T):
    p = F.softmax(logits / T, -1); t = p.topk(5)
    print("T", T, [(tok.decode([i]), round(v.item(), 3)) for v, i in zip(t.values, t.indices)])
for T in [0.5, 1.0, 2.0]:
    show_temp(logits, T)

def top_p_keep(logits, p_th=0.9, T=1.0):
    p = F.softmax(logits / T, -1)
    sp, si = p.sort(descending=True)
    cum = sp.cumsum(0)
    n = int((cum < p_th).sum()) + 1
    return n, [(tok.decode([i]), round(v.item(), 3)) for v, i in zip(sp[:n], si[:n])]
for prompt in ["The capital of France is", "My favorite food is"]:
    ii = tok(prompt, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        lg = model(ii).logits[0, -1]
    p = F.softmax(lg, -1)
    H = -(p * torch.log(p.clamp_min(1e-30))).sum()
    n, kept = top_p_keep(lg)
    print(prompt, "entropy nats", round(H.item(), 3), "top-p 0.9 keeps", n, kept[:8])
    for T in [0.7, 1.0, 1.5]:
        print("   T", T, "keeps", top_p_keep(lg, 0.9, T)[0])

# sampling demo: 5 continuations at T=0.7 and 1.5
for T in [0.0, 0.7, 1.5]:
    torch.manual_seed(1)
    for k in range(3):
        g = model.generate(ids, max_new_tokens=12, do_sample=T > 0, temperature=T if T > 0 else None, top_p=1.0, top_k=0)
        print("T", T, repr(tok.decode(g[0, ids.shape[1]:])))
