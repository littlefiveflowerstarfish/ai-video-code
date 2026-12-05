"""Local dry run, parts 4-6: response log-prob (exercise 1), KL between two models (exercise 2), an RL taste (group advantages)."""
import torch, torch.nn.functional as F, math, re
from transformers import AutoTokenizer, AutoModelForCausalLM
dev = "cuda"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
inst = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).to(dev).eval()
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.float32).to(dev).eval()
tokb = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
print("same vocab", tok.get_vocab() == tokb.get_vocab())


def chat_prompt(q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)


# ── Exercise 1 solution ──
def response_logprob(model, prompt, response):
    p_ids = tok(prompt, return_tensors="pt").input_ids
    r_ids = tok(response, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([p_ids, r_ids], 1).to(dev)
    with torch.no_grad():
        logits = model(ids).logits                    # [1, L, V]
    logp = F.log_softmax(logits[0, :-1].float(), -1)  # position t predicts token t+1
    targets = ids[0, 1:]
    tok_lp = logp.gather(-1, targets[:, None])[:, 0]  # log p of each actual next token
    mask = torch.zeros_like(tok_lp); mask[p_ids.shape[1] - 1:] = 1   # only response tokens
    return (tok_lp * mask).sum().item(), tok_lp[p_ids.shape[1] - 1:].tolist()


P = chat_prompt("What is the capital of France?")
for r in ["The capital of France is Paris.", "The capital of France is London.", "Paris.", "Paris", "paris"]:
    s, per = response_logprob(inst, P, r + "<|im_end|>")
    print(f"{r!r:40} sum {s:8.3f}  prob {math.exp(s):.3g}  n={len(per)}  mean {s/len(per):.3f}")
s, per = response_logprob(inst, P, "The capital of France is Paris.<|im_end|>")
r_ids = tok("The capital of France is Paris.<|im_end|>", add_special_tokens=False).input_ids
print([(tok.decode([i]), round(lp, 3)) for i, lp in zip(r_ids, per)])

# wrong versions (common bugs)
def buggy_noshift(model, prompt, response):
    p_ids = tok(prompt, return_tensors="pt").input_ids; r_ids = tok(response, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([p_ids, r_ids], 1).to(dev)
    with torch.no_grad(): logp = F.log_softmax(model(ids).logits[0], -1)
    lp = logp.gather(-1, ids[0][:, None])[:, 0]
    return lp[p_ids.shape[1]:].sum().item()
print("no-shift bug:", buggy_noshift(inst, P, "The capital of France is Paris.<|im_end|>"))
s_all, _ = response_logprob(inst, "", "x")  # dummy
# unmasked (includes prompt)
def unmasked(model, text):
    ids = tok(text, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad(): logp = F.log_softmax(model(ids).logits[0, :-1], -1)
    return logp.gather(-1, ids[0, 1:, None]).sum().item()
print("no-mask (prompt included):", unmasked(inst, P + "The capital of France is Paris.<|im_end|>"))

# sanity check against generate's scores
ids = tok(P, return_tensors="pt").input_ids.to(dev)
g = inst.generate(ids, max_new_tokens=20, do_sample=False, output_scores=True, return_dict_in_generate=True)
gen = g.sequences[0, ids.shape[1]:]
lp_gen = sum(F.log_softmax(sc[0].float(), -1)[t].item() for sc, t in zip(g.scores, gen))
txt = tok.decode(gen)
print("greedy:", repr(txt), "generate-scores logprob", round(lp_gen, 4), "ours", round(response_logprob(inst, P, txt)[0], 4))

# ── Exercise 2: KL between instruct and base next-token distributions ──
def next_dist(model, prompt):
    ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        return F.log_softmax(model(ids).logits[0, -1].float(), -1)

def kl(logp, logq):  # KL(p || q) = sum p (log p - log q)
    return (logp.exp() * (logp - logq)).sum().item()

def H(logp): return -(logp.exp() * logp).sum().item()

for prompt in ["The capital of France is", "My favorite food is", P, chat_prompt("Write a haiku about rain.")]:
    lp_i, lp_b = next_dist(inst, prompt), next_dist(base, prompt)
    ti = lp_i.exp().topk(3); tb = lp_b.exp().topk(3)
    print(repr(prompt[-40:]), "KL(inst||base)", round(kl(lp_i, lp_b), 3), "KL(base||inst)", round(kl(lp_b, lp_i), 3),
          "H inst", round(H(lp_i), 3), "H base", round(H(lp_b), 3))
    print("   inst top", [(tok.decode([i]), round(v.item(), 3)) for v, i in zip(ti.values, ti.indices)])
    print("   base top", [(tok.decode([i]), round(v.item(), 3)) for v, i in zip(tb.values, tb.indices)])

# Monte Carlo KL estimate (k1, k3) from samples of p
lp_i, lp_b = next_dist(inst, P), next_dist(base, P)
torch.manual_seed(0)
x = torch.multinomial(lp_i.exp(), 1000, replacement=True)
lr = lp_b[x] - lp_i[x]  # log q/p
k1 = (-lr); k3 = (lr.exp() - 1) - lr
print("exact", round(kl(lp_i, lp_b), 4), "k1", round(k1.mean().item(), 4), "+-", round(k1.std().item(), 3), "k3", round(k3.mean().item(), 4), "+-", round(k3.std().item(), 3))
for n in [10, 100, 1000]:
    print(n, "k1", round(k1[:n].mean().item(), 3), "k3", round(k3[:n].mean().item(), 3))

# ── RL taste: sample a group, reward, advantages ──
Q = chat_prompt("What is 17 * 24? Answer with just the number.")
ids = tok(Q, return_tensors="pt").input_ids.to(dev)
torch.manual_seed(3)
outs = inst.generate(ids, max_new_tokens=12, do_sample=True, temperature=1.0, top_p=1.0, num_return_sequences=8)
resp = [tok.decode(o[ids.shape[1]:], skip_special_tokens=True).strip() for o in outs]
rew = [1.0 if re.search(r"\b408\b", r) else 0.0 for r in resp]
m = sum(rew) / len(rew); sd = (sum((r - m) ** 2 for r in rew) / len(rew)) ** .5
for r, R in zip(resp, rew):
    print(f"{r!r:30} reward {R}  advantage {(R - m) / (sd + 1e-6):+.2f}  logp {response_logprob(inst, Q, r + '<|im_end|>')[0]:.2f}")
print("mean reward", m)
