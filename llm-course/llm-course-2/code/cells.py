"""Lesson 2 notebook (SFT), cell by cell: what viewers see typed in Colab. Run locally first with assets/simulate.py."""
C = {}

C["install"] = '''!pip install -q "transformers==5.23.0" "trl==1.18.1" "peft==0.21.3" "datasets==5.2.0" "accelerate==1.16.0"
!pip uninstall -q -y torchao     # Colab's old torchao breaks peft; we don't need it
import transformers, trl, peft
print("transformers", transformers.__version__, "| trl", trl.__version__, "| peft", peft.__version__)'''

C["setup"] = '''import math, random, time, copy, re, json, gc, ctypes, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
random.seed(0); torch.manual_seed(0)

MODEL = "Qwen/Qwen2.5-0.5B"          # the BASE model: no chat training yet
tok = AutoTokenizer.from_pretrained(MODEL)
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to("cuda").eval()
IM_START, IM_END, EOT = tok.convert_tokens_to_ids("<|im_start|>"), tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id
print(f"{sum(p.numel() for p in base.parameters()):,} parameters")
print("eos:", tok.eos_token, EOT, "   end of a chat turn: <|im_end|>", IM_END)

def free():                          # give memory back: Colab's free tier has ~12.7 GB of RAM
    gc.collect(); torch.cuda.empty_cache(); ctypes.CDLL("libc.so.6").malloc_trim(0)'''

C["basechat"] = '''def chat(m, user, stop=(IM_END, EOT), max_new_tokens=150):
    enc = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to("cuda")
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         eos_token_id=list(stop), pad_token_id=EOT)
    return tok.decode(out[0, enc["input_ids"].shape[1]:])   # special tokens stay visible

print(tok.apply_chat_template([{"role": "user", "content": "Hi! Who are you?"}],
                              tokenize=False, add_generation_prompt=True))
print(chat(base, "Hi! Who are you?", stop=(EOT,)))   # the base model only knows its own stop token'''

C["data"] = '''ds = load_dataset("HuggingFaceTB/everyday-conversations-llama3.1-2k")
train, test = ds["train_sft"], ds["test_sft"]
print(train)
for m in train[0]["messages"][:4]: print(m["role"], ":", m["content"])'''

C["mask"] = '''from trl.chat_template_utils import get_training_chat_template
TT = get_training_chat_template(tok)          # Qwen2.5's template, with assistant turns marked

def encode(messages, train_on_prompt=False, train_on_im_end=True):
    out = tok.apply_chat_template(messages, tokenize=True, return_dict=True,
                                  return_assistant_tokens_mask=True, chat_template=TT)
    ids = torch.tensor(out["input_ids"]); trained = torch.tensor(out["assistant_masks"]).bool()
    labels = ids.clone()
    if not train_on_prompt: labels[~trained] = -100       # -100 = no loss here
    if not train_on_im_end: labels[ids == IM_END] = -100   # (an ablation for later)
    return ids, labels

def show_mask(ids, labels):                                # [brackets] = trained tokens
    s, inside = "", False
    for t, l in zip(ids.tolist(), labels.tolist()):
        if (l != -100) != inside: s += "]" if inside else "["; inside = not inside
        s += tok.decode([t])
    return s + ("]" if inside else "")

ids, labels = encode(train[0]["messages"])
print(show_mask(ids, labels))
print((labels != -100).sum().item(), "of", len(ids), "tokens are trained")'''

C["lp"] = '''def response_logprob(model, prompt, response):          # lesson 1, unchanged
    p_ids = tok(prompt, return_tensors="pt").input_ids
    r_ids = tok(response, return_tensors="pt", add_special_tokens=False).input_ids
    ids = torch.cat([p_ids, r_ids], dim=1).to("cuda")
    with torch.no_grad():
        logits = model(ids).logits[0, :-1]                  # position t predicts token t+1
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_logp = logp.gather(-1, ids[0, 1:, None])[:, 0]
    return tok_logp[p_ids.shape[1] - 1:].sum().item()'''

C["ex1"] = '''def sft_loss(model, ids, labels):                          # exercise 1
    logits = model(ids).logits[:, :-1].float()             # position t predicts token t+1
    targets = labels[:, 1:]
    mask = (targets != -100).float()                       # lesson 1's prompt mask, now a label mask
    tok_lp = F.log_softmax(logits, -1).gather(-1, targets.clamp(min=0)[..., None])[..., 0]
    return -(tok_lp * mask).sum() / mask.sum()             # = -response_logprob / number of trained tokens

def collate(batch):                                        # right-pad a list of (ids, labels)
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), EOT); lab = torch.full((len(batch), L), -100)
    for k, (i, l) in enumerate(batch): ids[k, :len(i)], lab[k, :len(l)] = i, l
    return ids.cuda(), lab.cuda()

msgs = train[0]["messages"]                                # check 1: one turn, lesson-1 style
prompt = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True)
response = msgs[1]["content"] + "<|im_end|>"
p_ids = tok(prompt, return_tensors="pt").input_ids
r_ids = tok(response, return_tensors="pt", add_special_tokens=False).input_ids
ids1 = torch.cat([p_ids, r_ids], 1); lab1 = ids1.clone(); lab1[:, :p_ids.shape[1]] = -100
ids, lab = collate([encode(m) for m in train[:4]["messages"]])   # check 2: a batch vs Hugging Face
with torch.no_grad():
    print(f"-response_logprob / N = {-response_logprob(base, prompt, response) / r_ids.shape[1]:.6f}")
    print(f"sft_loss              = {sft_loss(base, ids1.cuda(), lab1.cuda()).item():.6f}")
    print(f"batch: ours {sft_loss(base, ids, lab).item():.6f}   Hugging Face {base(ids, labels=lab).loss.item():.6f}")
print(f"ln(vocab) = {math.log(base.config.vocab_size):.2f}   <- a model that knows nothing")'''

C["summean"] = '''with torch.no_grad():
    per_chat = torch.stack([sft_loss(base, i[None], l[None]) for i, l in zip(ids, lab)])
print("trained tokens per chat:", (lab[:, 1:] != -100).sum(1).tolist())
print("loss per chat:", [round(x, 3) for x in per_chat.tolist()])
print(f"mean over chats {per_chat.mean():.4f}   vs   mean over tokens {sft_loss(base, ids, lab):.4f}")'''

C["memory"] = '''N = sum(p.numel() for p in base.parameters())
for name, b in [("weights (fp32)", 4), ("+ gradients", 8), ("+ AdamW m and v", 16)]:
    print(f"{name:16} {N * b / 1e9:5.2f} GB")
B, L, V = 4, 320, base.config.vocab_size
print(f"logits for one batch ({B}x{L}x{V:,}): {B * L * V * 4 / 1e9:.2f} GB per fp32 copy")
print(f"GPU: {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB")'''

C["train"] = '''AMP = True       # fp16 autocast on the T4's tensor cores (fp32 master weights)

def train_sft(model, data, lr, bs=4, accum=2, warmup=20, seed=0, log_every=20):
    g = random.Random(seed); order = g.sample(range(len(data)), len(data))
    steps = len(data) // (bs * accum)                       # one epoch
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) * (1 - s / steps))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    model.gradient_checkpointing_enable(); model.config.use_cache = False; model.train()
    torch.cuda.reset_peak_memory_stats(); t0, losses = time.time(), []
    for step in range(steps):
        chunk = order[step * bs * accum:(step + 1) * bs * accum]
        micro = [collate([data[i] for i in chunk[j:j + bs]]) for j in range(0, len(chunk), bs)]
        n_tok = sum((lab[:, 1:] != -100).sum() for _, lab in micro)   # trained tokens in the whole step
        total = 0.0
        for ids, lab in micro:
            with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                logits = model(ids).logits[:, :-1]
            nll = F.cross_entropy(logits.float().flatten(0, 1), lab[:, 1:].flatten(), reduction="sum")
            loss = nll / n_tok                              # every trained token weighs the same
            scaler.scale(loss).backward(); total += loss.item()
        scaler.unscale_(opt); gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        losses.append(total)
        if step == 0 or (step + 1) % log_every == 0:
            print(f"step {step + 1:3d}/{steps}  loss {total:.3f}  grad-norm {gnorm:.2f}  {time.time() - t0:4.0f}s")
    model.eval(); model.gradient_checkpointing_disable(); model.config.use_cache = True
    print(f"done in {time.time() - t0:.0f}s, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    return losses'''

C["run_full"] = '''data = [encode(m) for m in train["messages"]]
base.to("cpu"); free()                  # park the frozen base model (our reference) in CPU RAM
ours_full = copy.deepcopy(base).to("cuda")
loss_full = train_sft(ours_full, data, lr=2e-5)  # full fine-tuning, one epoch
ours_full.generation_config.eos_token_id = [IM_END, EOT]   # stop at the end of a turn'''

C["firstchat"] = '''import matplotlib.pyplot as plt
plt.figure(figsize=(7, 2.6)); plt.plot(loss_full); plt.xlabel("step"); plt.ylabel("loss (nats / token)"); plt.show()
base.to("cuda")
for q in ["Hi! Who are you?", "What should I cook tonight?"]:
    print("USER:", q)
    print("BASE:", chat(base, q, stop=(EOT,))[:260].replace("\\n", " "))
    print("OURS:", chat(ours_full, q).replace("\\n", " ")); print()'''

C["shift"] = '''def token_shift(sft, ref, user):
    enc = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to("cuda")
    P = enc["input_ids"].shape[1]
    with torch.no_grad():
        seq = sft.generate(**enc, max_new_tokens=100, do_sample=False, pad_token_id=EOT)
        z_ref, z_sft = ref(seq).logits[0, P - 1:-1].float(), sft(seq).logits[0, P - 1:-1].float()
    tgt = seq[0, P:]
    rank = (z_ref > z_ref.gather(-1, tgt[:, None])).sum(-1)       # 0 = the base model's top choice too
    lp, lq = F.log_softmax(z_sft, -1), F.log_softmax(z_ref, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)                           # lesson 1's KL, at every position
    return [tok.decode(t) for t in tgt], rank.tolist(), kl.tolist()

toks, ranks, kls = token_shift(ours_full, base, "What should I cook tonight?")
print("".join(f"[{t}]" if r >= 3 else (f"({t})" if r > 0 else t) for t, r in zip(toks, ranks)))
print("KL at the first 5 positions:", [round(k, 2) for k in kls[:5]], "  mean after:", round(sum(kls[5:]) / len(kls[5:]), 3))
QS = ["What should I cook tonight?", "Explain why the sky is blue in two sentences.", "Give me three tips for a job interview.",
      "What is a black hole?", "How do plants make food?", "Plan a 3-day trip to Rome.", "Why do cats purr?",
      "What's a good way to learn to code?", "Tell me a fun fact about octopuses.", "Can you recommend a good book?"]
shift = [r for q in QS for r in token_shift(ours_full, base, q)[1]]
print(f"unshifted {sum(r == 0 for r in shift) / len(shift):.0%}   marginal {sum(0 < r < 3 for r in shift) / len(shift):.0%}"
      f"   shifted {sum(r >= 3 for r in shift) / len(shift):.0%}   ({len(shift)} tokens)")'''

C["magpie"] = '''ours_full.save_pretrained("ours_full"); del ours_full; free()   # saved to disk: free the memory
inst = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).to("cuda").eval()
pre = ("<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n"
       "<|im_start|>user\\n")                     # stop exactly where a user would start typing
enc = tok([pre] * 10, return_tensors="pt").to("cuda"); torch.manual_seed(0)
with torch.no_grad():
    out = inst.generate(**enc, max_new_tokens=40, do_sample=True, temperature=1.0, top_p=1.0, top_k=None,
                        eos_token_id=[IM_END, EOT], pad_token_id=EOT)
qs = [tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]
for q in qs: print("-", q[:90])
print(len(set(qs)), "distinct of", len(qs))'''

C["lora"] = '''class LoRALinear(nn.Module):                           # exercise 2
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        for p in base.parameters(): p.requires_grad_(False)    # W stays frozen
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))  # B = 0
        self.scale = alpha / r
    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
def add_lora(model, r=16, alpha=32):
    for p in model.parameters(): p.requires_grad_(False)
    for mod in list(model.modules()):
        for n, child in list(mod.named_children()):
            if n in NAMES and isinstance(child, nn.Linear): setattr(mod, n, LoRALinear(child, r, alpha))
    return model

del inst; free(); base.to("cuda")
lora = add_lora(copy.deepcopy(base))
with torch.no_grad():
    print("max |diff| at init:", (base(ids).logits - lora(ids).logits).abs().max().item())
print(f"trainable {sum(p.numel() for p in lora.parameters() if p.requires_grad):,} of {sum(p.numel() for p in lora.parameters()):,}")
from peft import LoraConfig, get_peft_model
pm = get_peft_model(copy.deepcopy(base).cpu(), LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"))
pm.print_trainable_parameters(); del pm; free()'''

C["lora_run"] = '''def merge_lora(model):                                   # fold (alpha/r)·BA into W: no extra cost at inference
    for mod in list(model.modules()):
        for n, child in list(mod.named_children()):
            if isinstance(child, LoRALinear):
                child.base.weight.data += child.scale * (child.B @ child.A).data
                setattr(mod, n, child.base)
    return model

base.to("cpu"); free()
loss_lora = train_sft(lora, data, lr=2e-4)               # ~10x the full fine-tuning learning rate
with torch.no_grad():
    before = lora(ids).logits; merge_lora(lora)
    print("max |diff| after merging:", (before - lora(ids).logits).abs().max().item())
print("OURS (LoRA):", chat(lora, "What should I cook tonight?", max_new_tokens=60).replace("\\n", " "))
lora.save_pretrained("ours_lora"); del lora; free()'''

C["rows"] = '''E = base.get_input_embeddings().weight          # tied: the same rows also score the output tokens
norms = E.norm(dim=1)
print(f"average token row:  {norms[:151643].mean():.3f}")
for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
    i = tok.convert_tokens_to_ids(t); print(f"{t:14} id {i}  row norm {norms[i]:.3f}")
print("tied input/output embeddings:", base.config.tie_word_embeddings)'''

C["lora_fix"] = '''base.to("cuda"); lora2 = add_lora(copy.deepcopy(base)); base.to("cpu")
E2 = lora2.get_input_embeddings().weight; E2.requires_grad_(True)       # unfreeze the embedding table...
keep = torch.zeros(E2.shape[0], 1, device=E2.device); keep[[IM_START, IM_END]] = 1
E2.register_hook(lambda g: g * keep)                                    # ...but only 2 rows may change
train_sft(lora2, data, lr=2e-4, log_every=100)
merge_lora(lora2); lora2.generation_config.eos_token_id = [IM_END, EOT]
for q in ["What should I cook tonight?", "What is a black hole?"]:
    print("OURS (LoRA + 2 rows):", chat(lora2, q, max_new_tokens=60).replace("\\n", " "))
lora2.save_pretrained("ours_lora2"); del lora2; free()'''

C["trl"] = '''from trl import SFTTrainer, SFTConfig                 # the same full fine-tune, the production way
cfg = SFTConfig(output_dir="sft-trl", num_train_epochs=1, per_device_train_batch_size=4, gradient_accumulation_steps=2,
    learning_rate=2e-5, lr_scheduler_type="linear", warmup_steps=20, max_grad_norm=1.0, adam_beta2=0.95,
    assistant_only_loss=True,      # loss only on the assistant's turns
    eos_token="<|im_end|>",        # train AND stop on the end-of-turn token
    max_length=512, fp16=True,     # T4: no bf16 tensor cores (TRL would default to bf16)
    gradient_checkpointing=True, logging_steps=40, report_to="none", seed=0)
trainer = SFTTrainer(model=MODEL, args=cfg, train_dataset=train.select_columns(["messages"]),
                     processing_class=AutoTokenizer.from_pretrained(MODEL))
b = trainer.data_collator([trainer.train_dataset[i] for i in range(4)])
_, our_lab = collate([encode(m) for m in train[:4]["messages"]])
print("TRL trains exactly our tokens:", torch.equal(b["labels"].cuda(), our_lab))
t0 = time.time(); trainer.train(); print(f"{time.time() - t0:.0f}s")
ours_trl = trainer.model.eval(); print("stops on:", ours_trl.generation_config.eos_token_id)
print("OURS (TRL):", chat(ours_trl, "What should I cook tonight?", max_new_tokens=60).replace("\\n", " "))
ours_trl.save_pretrained("ours_trl"); del trainer, ours_trl; free()'''

C["evaldef"] = '''def kl_drift(p_model, q_model, text):                   # exercise 3: average KL(p_t || q_t) over positions
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    with torch.no_grad():
        lp = F.log_softmax(p_model(ids).logits[0].float(), -1)
        lq = F.log_softmax(q_model(ids).logits[0].float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1).mean().item()

PARAGRAPHS = [   # unrelated to chat data: did the model forget plain text?
    "The mitochondrion is an organelle found in most eukaryotic cells. It produces most of the cell's supply of adenosine triphosphate, which is used as a source of chemical energy.",
    "In 1869, Dmitri Mendeleev published a periodic table that arranged the known elements by atomic weight and left gaps for elements that had not yet been discovered.",
    "A binary search repeatedly halves the portion of a sorted list that could contain the target, so it needs only about log2(n) comparisons for a list of n items.",
    "The Nile flows north through eleven countries before reaching the Mediterranean Sea, and its annual floods shaped farming in ancient Egypt for thousands of years.",
    "When light passes from air into water it slows down and bends toward the normal, an effect described by Snell's law."]

def replies(m, users, max_new_tokens=200):              # stop only at <|endoftext|>: what happens after a turn?
    tok.padding_side = "left"
    enc = tok([tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True)
               for u in users], return_tensors="pt", padding=True).to("cuda")
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=[EOT], pad_token_id=EOT)
    tok.padding_side = "right"
    return [tok.decode(o[enc["input_ids"].shape[1]:]).replace("<|endoftext|>", "") for o in out]

PROMPTS = QS + [c[0]["content"] for c in test.select(range(30))["messages"]]
def evaluate(name, m):
    outs = replies(m, PROMPTS)
    held = []
    with torch.no_grad():
        for i in range(0, len(test), 8):
            ids, lab = collate([encode(c) for c in test[i:i + 8]["messages"]])
            held.append((sft_loss(m, ids, lab).item(), (lab[:, 1:] != -100).sum().item()))
    R = {"stops": sum("<|im_end|>" in o for o in outs) / len(outs),
         "fake_user": sum("<|im_start|>user" in o for o in outs) / len(outs),
         "words": sum(len(o.split("<|im_end|>")[0].split()) for o in outs) / len(outs),
         "heldout": sum(l * n for l, n in held) / sum(n for _, n in held),
         "kl_base": sum(kl_drift(base, m, t) for t in PARAGRAPHS) / len(PARAGRAPHS)}
    print(f"{name:22}" + "  ".join(f"{k} {v:.2f}" for k, v in R.items()))
    return R'''

C["evalrun"] = '''base.to("cuda"); results = {"base": evaluate("base", base)}
for name, path in [("ours: full FT", "ours_full"), ("ours: LoRA", "ours_lora"),
                   ("ours: LoRA + 2 rows", "ours_lora2"), ("ours: TRL full FT", "ours_trl"), ("Qwen Instruct", "Qwen/Qwen2.5-0.5B-Instruct")]:
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to("cuda").eval()
    results[name] = evaluate(name, m); del m; free()'''

C["ablate"] = '''ABL = {"no <|im_end|> in labels": ([encode(m, train_on_im_end=False) for m in train["messages"]], 2e-5),
       "loss on prompt too":      ([encode(m, train_on_prompt=True) for m in train["messages"]], 2e-5),
       "lr 2e-4 (10x)":           (data, 2e-4),
       "lr 1e-3 (50x)":           (data, 1e-3)}
for name, (d, lr) in ABL.items():
    base.to("cpu"); m = copy.deepcopy(base).to("cuda")
    train_sft(m, d, lr, log_every=1000)
    base.to("cuda"); results[name] = evaluate(name, m); del m; free()'''

C["final"] = '''ours = AutoModelForCausalLM.from_pretrained("ours_full", dtype=torch.float32).to("cuda").eval()
for q in ["Hi! Who are you?", "Give me three tips for a job interview.", "What is a black hole?"]:
    print("USER:", q)
    print("BASE:", chat(base, q, stop=(EOT,))[:220].replace("\\n", " "))
    print("OURS:", chat(ours, q).replace("\\n", " ")); print()
tok.save_pretrained("ours_full")     # model + tokenizer: lesson 3 starts from here'''
