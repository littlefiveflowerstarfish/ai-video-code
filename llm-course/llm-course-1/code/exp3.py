"""Local dry run, part 6: sanity check vs generate(raw logits) + a tiny RL loop (group-relative advantages, REINFORCE-style)."""
import torch, torch.nn.functional as F, re, time, copy
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
dev = "cuda"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).to(dev)
ref = copy.deepcopy(model).eval()
for p in ref.parameters(): p.requires_grad_(False)
plain = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=None, repetition_penalty=1.0,
                         max_new_tokens=8, eos_token_id=[151645, 151643], pad_token_id=151643)

def chat_prompt(q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)

def seq_logprob(m, p_len, ids):
    """ids: [B, L] prompt+response (right padded). returns per-sequence sum of response log-probs."""
    logits = m(ids).logits[:, :-1].float()
    lp = F.log_softmax(logits, -1).gather(-1, ids[:, 1:, None])[..., 0]
    mask = torch.zeros_like(lp); mask[:, p_len - 1:] = 1
    mask = mask * (ids[:, 1:] != tok.pad_token_id)   # pad id 151643 ; eos (151645) kept
    return (lp * mask).sum(1)

# sanity: raw logits from generate == our forward pass
P = chat_prompt("What is the capital of France?")
ids = tok(P, return_tensors="pt").input_ids.to(dev)
with torch.no_grad():
    g = model.generate(ids, generation_config=GenerationConfig(do_sample=False, max_new_tokens=20, eos_token_id=[151645], pad_token_id=151643),
                       output_logits=True, return_dict_in_generate=True)
gen = g.sequences[0, ids.shape[1]:]
lp_gen = sum(F.log_softmax(l[0].float(), -1)[t].item() for l, t in zip(g.logits, gen))
with torch.no_grad():
    ours = seq_logprob(model, ids.shape[1], g.sequences).item()
print("greedy", repr(tok.decode(gen)), "generate raw logits", round(lp_gen, 4), "ours", round(ours, 4))

Q = chat_prompt("What is 17 * 24? Answer with just the number.")
q_ids = tok(Q, return_tensors="pt").input_ids.to(dev); L = q_ids.shape[1]
ANS = "408"
def reward(text): return 1.0 if re.fullmatch(r"\s*408\.?\s*", text) else 0.0

def p_correct(m):
    a = tok(ANS + "<|im_end|>", return_tensors="pt", add_special_tokens=False).input_ids.to(dev)
    with torch.no_grad():
        return seq_logprob(m, L, torch.cat([q_ids, a], 1)).exp().item()

opt = torch.optim.Adam(model.parameters(), lr=1e-6)
G, beta = 8, 0.0
torch.manual_seed(0)
print("step 0  P(408) =", round(p_correct(model), 3))
for step in range(1, 16):
    t0 = time.time()
    model.eval()
    with torch.no_grad():
        seqs = model.generate(q_ids.repeat(G, 1), generation_config=plain)
    texts = [tok.decode(s[L:], skip_special_tokens=True) for s in seqs]
    R = torch.tensor([reward(t) for t in texts], device=dev)
    A = (R - R.mean()) / (R.std() + 1e-6)
    model.train()
    lp = seq_logprob(model, L, seqs)
    loss = -(A * lp).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    print(f"step {step:2d} mean reward {R.mean():.2f}  P(408) = {p_correct(model):.3f}  samples {sorted(set(t.strip() for t in texts))[:5]}  {time.time()-t0:.1f}s")
print("max mem GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
