"""Pick a question the model gets right ~10-35% of the time; then tiny RL loop with plain SGD + KL to reference."""
import torch, torch.nn.functional as F, re, time, copy, sys
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
dev="cuda"; tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).to(dev)
def chat(q): return tok.apply_chat_template([{"role":"user","content":q}], tokenize=False, add_generation_prompt=True)
def seq_logprob(m, p_len, ids):
    lp=F.log_softmax(m(ids).logits[:, :-1].float(), -1).gather(-1, ids[:,1:,None])[...,0]
    mask=torch.zeros_like(lp); mask[:, p_len-1:]=1; mask=mask*(ids[:,1:]!=151643)
    return (lp*mask).sum(1)
def pc(m, q, a):
    qi=tok(chat(q),return_tensors="pt").input_ids.to(dev); ai=tok(a+"<|im_end|>",return_tensors="pt",add_special_tokens=False).input_ids.to(dev)
    with torch.no_grad(): return seq_logprob(m, qi.shape[1], torch.cat([qi,ai],1)).exp().item()
if sys.argv[1]=="scan":
    for a,b in [(23,47),(36,58),(19,27),(64,75),(13,17),(29,31),(48,52),(17,38),(12,85),(43,21)]:
        q=f"What is {a} * {b}? Answer with just the number."; print(a,b,a*b, round(pc(model,q,str(a*b)),3))
    sys.exit()
a,b=map(int,sys.argv[2:4]); lr=float(sys.argv[4]); ANS=str(a*b)
Q=f"What is {a} * {b}? Answer with just the number."
ref=copy.deepcopy(model).eval(); [p.requires_grad_(False) for p in ref.parameters()]
plain=GenerationConfig(do_sample=True,temperature=1.0,top_p=1.0,top_k=None,repetition_penalty=1.0,max_new_tokens=10,eos_token_id=[151645,151643],pad_token_id=151643)
qi=tok(chat(Q),return_tensors="pt").input_ids.to(dev); L=qi.shape[1]
opt=torch.optim.SGD(model.parameters(), lr=lr); G=8; torch.manual_seed(0)
print("step 0 P =", round(pc(model,Q,ANS),3))
for step in range(1,int(sys.argv[5]) if len(sys.argv)>5 else 21):
    model.eval()
    with torch.no_grad(): seqs=model.generate(qi.repeat(G,1), generation_config=plain, attention_mask=torch.ones_like(qi.repeat(G,1)))
    texts=[tok.decode(s[L:],skip_special_tokens=True).strip() for s in seqs]
    R=torch.tensor([1.0 if re.fullmatch(ANS+r"\.?",t) else 0.0 for t in texts],device=dev)
    A=(R-R.mean())/(R.std()+1e-6)
    model.train(); lp=seq_logprob(model,L,seqs)
    with torch.no_grad(): lpr=seq_logprob(ref,L,seqs)
    kl=(lp.detach()-lpr).mean().item()
    loss=-(A*lp).mean(); opt.zero_grad(); loss.backward(); opt.step()
    print(f"step {step:2d} reward {R.mean():.2f} P={pc(model,Q,ANS):.3f} KL~{kl:.3f} {texts}")
print("mem", round(torch.cuda.max_memory_allocated()/1e9,2))
for x,y in [(17,38),(43,21),(19,27),(36,58),(23,48),(24,47)]:
    print("after", x,y, round(pc(model,f"What is {x} * {y}? Answer with just the number.",str(x*y)),3), "before", round(pc(ref,f"What is {x} * {y}? Answer with just the number.",str(x*y)),3))
