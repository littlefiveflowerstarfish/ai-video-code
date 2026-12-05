"""The lesson notebook, cell by cell (what viewers see typed in Colab)."""
C = {}
C["setup"] = '''import math, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to("cuda")
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")'''

C["tokens"] = '''for text in ["Hello world", "unbelievable", "strawberry", " strawberry", "1234567"]:
    ids = tok(text).input_ids
    print(f"{text!r:15} {ids}  {[tok.decode(i) for i in ids]}")'''

C["chat"] = '''msgs = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
print(prompt)
print(len(tok(prompt).input_ids), "tokens")'''

C["config"] = '''cfg = model.config
print("layers:", cfg.num_hidden_layers, " width:", cfg.hidden_size,
      " heads:", cfg.num_attention_heads, " vocab:", cfg.vocab_size)'''

C["forward"] = '''ids = tok("The capital of France is", return_tensors="pt").input_ids.to("cuda")
with torch.no_grad():
    logits = model(ids).logits
print(ids.shape, "->", logits.shape)'''

C["top10"] = '''probs = F.softmax(logits[0, -1], dim=-1)
top = probs.topk(10)
for p, i in zip(top.values, top.indices):
    print(f"{tok.decode(i)!r:12} {p:.3f}")'''

C["temp"] = '''for T in [0.5, 1.0, 2.0]:
    p = F.softmax(logits[0, -1] / T, dim=-1)
    top = p.topk(3)
    print(f"T={T}:", [(tok.decode(i), round(v.item(), 3)) for v, i in zip(top.values, top.indices)])'''

C["topp"] = '''def next_logits(text):
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        return model(ids).logits[0, -1]

def top_p_count(logits, p=0.9):
    probs = F.softmax(logits, dim=-1).sort(descending=True).values
    return int((probs.cumsum(0) < p).sum()) + 1

for text in ["The capital of France is", "My favorite food is"]:
    print(f"{text!r:28} top-p 0.9 keeps {top_p_count(next_logits(text))} tokens")'''

C["sample"] = '''print("defaults:", model.generation_config)
for T in [0.0, 0.7, 1.5]:
    torch.manual_seed(1)
    out = model.generate(ids, max_new_tokens=12, do_sample=T > 0, temperature=T or None, top_p=1.0, top_k=None)
    print(f"T={T}:", repr(tok.decode(out[0, ids.shape[1]:])))'''

C["logprob"] = '''def response_logprob(model, prompt, response):
    p_ids = tok(prompt, return_tensors="pt").input_ids
    r_ids = tok(response, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([p_ids, r_ids], dim=1).to("cuda")
    with torch.no_grad():
        logits = model(ids).logits[0, :-1]          # position t predicts token t+1
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_logp = logp.gather(-1, ids[0, 1:, None])[:, 0]
    return tok_logp[p_ids.shape[1] - 1:].sum().item()   # keep only the response tokens'''

C["lptest"] = '''for r in ["The capital of France is Paris.", "The capital of France is London.", "Paris.", "paris"]:
    lp = response_logprob(model, prompt, r + "<|im_end|>")
    print(f"{r!r:36} log-prob {lp:8.3f}   probability {math.exp(lp):.2g}")'''

C["check"] = '''p_ids = tok(prompt, return_tensors="pt").input_ids.to("cuda")
g = model.generate(p_ids, max_new_tokens=20, do_sample=False, output_logits=True, return_dict_in_generate=True)
new = g.sequences[0, p_ids.shape[1]:]
lp_gen = sum(F.log_softmax(l[0].float(), -1)[t].item() for l, t in zip(g.logits, new))
print(repr(tok.decode(new)))
print("from generate:", round(lp_gen, 4), "  ours:", round(response_logprob(model, prompt, tok.decode(new)), 4))'''

C["entropy"] = '''def entropy(logits):
    logp = F.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum().item()

for text in ["The capital of France is", "My favorite food is"]:
    print(f"{text!r:28} entropy {entropy(next_logits(text)):.2f} nats")'''

C["kl"] = '''base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).to("cuda")

def next_logp(m, text):
    ids = tok(text, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        return F.log_softmax(m(ids).logits[0, -1].float(), dim=-1)

def kl(logp, logq):                    # KL(p || q) = sum p * (log p - log q)
    return (logp.exp() * (logp - logq)).sum().item()

for text in ["The capital of France is", prompt]:
    p, q = next_logp(model, text), next_logp(base, text)
    print(f"{text[-28:]!r:32} KL(instruct||base) {kl(p, q):.3f}   KL(base||instruct) {kl(q, p):.3f}")'''

C["klmc"] = '''p, q = next_logp(model, prompt), next_logp(base, prompt)
torch.manual_seed(0)
x = torch.multinomial(p.exp(), 1000, replacement=True)   # sample tokens from p
est = p[x] - q[x]                                         # one KL "guess" per sample
for n in [10, 100, 1000]:
    print(f"{n:5d} samples: KL ~ {est[:n].mean():.3f}  (exact {kl(p, q):.3f})")'''

C["rl_a"] = '''import re, copy
from transformers import GenerationConfig
q = tok.apply_chat_template([{"role": "user", "content": "What is 23 * 47? Answer with just the number."}],
                            tokenize=False, add_generation_prompt=True)
q_ids = tok(q, return_tensors="pt").input_ids.to("cuda"); L = q_ids.shape[1]
ref = copy.deepcopy(model).eval()                       # frozen copy, to measure drift
plain = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=None, repetition_penalty=1.0,
                         max_new_tokens=10, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)

def seq_logprob(m, seqs):                               # exercise 1, for a batch, with gradients
    logp = F.log_softmax(m(seqs).logits[:, :-1].float(), dim=-1).gather(-1, seqs[:, 1:, None])[..., 0]
    mask = (seqs[:, 1:] != tok.pad_token_id).float(); mask[:, :L - 1] = 0
    return (logp * mask).sum(1)

def p_correct(m):
    s = torch.cat([q_ids, tok("1081<|im_end|>", return_tensors="pt").input_ids.to("cuda")], 1)
    with torch.no_grad():
        return seq_logprob(m, s).exp().item()'''

C["rl_b"] = '''opt = torch.optim.SGD(model.parameters(), lr=2e-7)
torch.manual_seed(0)
print(f"step  0   P(1081) = {p_correct(model):.2f}")
for step in range(1, 13):
    with torch.no_grad():
        seqs = model.generate(q_ids.repeat(8, 1), generation_config=plain, attention_mask=torch.ones_like(q_ids.repeat(8, 1)))
    answers = [tok.decode(s[L:], skip_special_tokens=True).strip() for s in seqs]
    reward = torch.tensor([1.0 if re.fullmatch(r"1081\\.?", a) else 0.0 for a in answers], device="cuda")
    adv = (reward - reward.mean()) / (reward.std() + 1e-6)   # better or worse than the group?
    logp = seq_logprob(model, seqs)
    loss = -(adv * logp).mean()                             # push up good answers, down bad ones
    opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        drift = (logp.detach() - seq_logprob(ref, seqs)).mean().item()
    print(f"step {step:2d}   reward {reward.mean():.2f}   P(1081) = {p_correct(model):.2f}   KL~{drift:5.2f}   {answers[:4]}")'''

C["general"] = '''for a, b in [(17, 38), (43, 21), (19, 27)]:
    s = tok.apply_chat_template([{"role": "user", "content": f"What is {a} * {b}? Answer with just the number."}],
                                tokenize=False, add_generation_prompt=True)
    print(f"{a} * {b} = {a*b}:  before {response_logprob(ref, s, f'{a*b}<|im_end|>'):6.2f}   after {response_logprob(model, s, f'{a*b}<|im_end|>'):6.2f}  (log-prob)")'''
