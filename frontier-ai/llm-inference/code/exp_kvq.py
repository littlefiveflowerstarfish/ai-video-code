"""KV cache quantization: bytes (formula vs measured), decode tok/s, perplexity, needle-in-a-haystack.
usage: python exp_kvq.py MODEL PART   (PART in bytes|speed|ppl|needle)
"""
import sys, os, time, json, math, random
sys.path.insert(0, os.path.dirname(__file__))
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, QuantizedCache
from kivi_cache import kivi_cache

name, part = sys.argv[1], sys.argv[2]
SP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = AutoTokenizer.from_pretrained(name)
m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
cfg = m.config
hd = cfg.hidden_size // cfg.num_attention_heads
per_tok = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * hd * 2
print('config', cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, hd, 'bytes/token fp16', per_tok, flush=True)
TEXT = open(f'{SP}/data/wt2_test.txt').read()
ALL = tok(TEXT, return_tensors='pt').input_ids[0]
print('wikitext tokens', len(ALL), flush=True)

def make(method):
    if method == 'fp16': return DynamicCache(config=cfg)
    if method.startswith('hqq'):
        b = int(method[3]); ak, av = 1, 1
        if '_k' in method: ak, av = int(method.split('_k')[1][0]), int(method.split('v')[-1][0])
        return QuantizedCache(backend='hqq', config=cfg, nbits=b, axis_key=ak, axis_value=av)
    if method.startswith('pertok'):
        b = int(method[6:]); return kivi_cache(m, bits=b, group=32, residual=128, key_per_token=True)
    if method.startswith('kivi'):
        b = int(method[4:]); return kivi_cache(m, bits=b, group=32, residual=128)

def cache_bytes(c):
    tot = 0
    for l in c.layers:
        if hasattr(l, 'nbytes'): tot += l.nbytes(); continue
        for t in (l.keys, l.values):
            if t is not None: tot += t.numel() * t.element_size()
        for q in (getattr(l, '_quantized_keys', None), getattr(l, '_quantized_values', None)):
            if q is None: continue
            qt, meta = q
            tot += qt.numel() * qt.element_size()
            for k in ('scale', 'zero'):
                if torch.is_tensor(meta.get(k)): tot += meta[k].numel() * meta[k].element_size()
    return tot

METHODS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['fp16', 'hqq4', 'hqq2', 'kivi4', 'kivi2']
res = {'model': name, 'per_tok_fp16': per_tok}

@torch.no_grad()
def prefill(ids, c, chunk=int(os.environ.get("CHUNK", "100000"))):
    for s in range(0, ids.shape[1], chunk):
        m(ids[:, s:s+chunk], past_key_values=c, use_cache=True, logits_to_keep=1)
    return c

if part == 'bytes':
    for T in [8192, 32768]:
        ids = ALL[:T].unsqueeze(0).cuda()
        for meth in METHODS:
            torch.cuda.empty_cache()
            c = prefill(ids, make(meth))
            b = cache_bytes(c)
            r = dict(T=T, method=meth, formula_fp16_MiB=per_tok*T/2**20, measured_MiB=b/2**20, ratio_vs_fp16=per_tok*T/b, seq=c.get_seq_length())
            res[f'{meth}_{T}'] = r; print('BYTES', r, flush=True)
            del c

if part == 'speed':
    for T in [8192, 32768]:
        ids = ALL[:T].unsqueeze(0).cuda()
        for meth in METHODS:
            def g(n):
                torch.cuda.synchronize(); t = time.time()
                m.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=make(meth), max_new_tokens=n,
                           min_new_tokens=n, do_sample=False)
                torch.cuda.synchronize(); return time.time() - t
            g(2)
            t1 = g(1); t129 = g(129)
            r = dict(T=T, method=meth, prefill_s=t1, decode_tok_s=128/(t129-t1))
            res[f'{meth}_{T}'] = r; print('SPEED', r, flush=True)
            torch.cuda.empty_cache()

if part == 'ppl':
    T, CH = 8192, 512
    ids = ALL[:T].unsqueeze(0).cuda()
    for meth in METHODS:
        c = make(meth); nll = 0.0; n = 0
        with torch.no_grad():
            for s in range(0, T, CH):
                x = ids[:, s:s+CH]
                out = m(x, past_key_values=c, use_cache=True)
                if s > 0:   # chunk 0 has no cached past; score chunks 1.. (they attend to the cached past)
                    lp = torch.log_softmax(out.logits[0, :-1].float(), -1)
                    nll += -lp.gather(-1, x[0, 1:, None]).sum().item(); n += x.shape[1] - 1
                    # also score the first token of the chunk from the previous chunk's last logit
                if s + CH < T:
                    nxt = ids[0, s+CH]
                    if s > 0 or True:
                        lp0 = torch.log_softmax(out.logits[0, -1].float(), -1)[nxt].item()
                        if s > 0: nll += -lp0; n += 1
                del out
        r = dict(method=meth, ppl=math.exp(nll/n), tokens_scored=n)
        res[meth] = r; print('PPL', r, flush=True)

if part == 'needle':
    random.seed(0)
    lens = [int(x) for x in os.environ.get('NEEDLE_LENS', '8192,16384').split(',')]
    depths = [0.1, 0.3, 0.5, 0.7, 0.9]
    for L in lens:
        for meth in METHODS:
            ok = 0; outs = []
            for i, d in enumerate(depths):
                code = f"{random.Random(L*10+i).randint(100000, 999999)}"
                needle = f" The secret passcode for the vault is {code}. Remember it. "
                hay = tok.decode(ALL[i*3000: i*3000 + L - 200])
                cut = int(len(hay) * d)
                ctx = hay[:cut] + needle + hay[cut:]
                msgs = [{"role": "user", "content": ctx + "\n\nWhat is the secret passcode for the vault? Answer with the number only."}]
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt', return_dict=True)
                x = enc['input_ids'].cuda()
                o = m.generate(x, attention_mask=torch.ones_like(x), past_key_values=make(meth), max_new_tokens=12, do_sample=False)
                ans = tok.decode(o[0, x.shape[1]:], skip_special_tokens=True)
                ok += code in ans; outs.append((d, code, ans.strip(), x.shape[1]))
                torch.cuda.empty_cache()
            r = dict(L=L, method=meth, correct=ok, of=len(depths), outs=outs)
            res[f'{meth}_{L}'] = r; print('NEEDLE', r, flush=True)

tag = name.split('/')[-1]
json.dump(res, open(f'{os.path.dirname(os.path.abspath(__file__))}/res_kvq_{tag}_{part}_{"-".join(METHODS)}.json', 'w'), indent=1)
print('DONE')
