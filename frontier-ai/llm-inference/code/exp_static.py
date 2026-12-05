"""HF: dynamic vs static cache (+ automatic torch.compile), assisted and prompt-lookup decoding, SDPA backend check."""
import torch, time, json, os, sys, traceback
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.manual_seed(0)
T = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen2.5-1.5B-Instruct'
tok = AutoTokenizer.from_pretrained(T)
m = AutoModelForCausalLM.from_pretrained(T, dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
draft = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct', dtype=torch.float16).cuda().eval()
res = {'target': T, 'torch': torch.__version__}
q = torch.randn(1, 12, 256, 128, device='cuda', dtype=torch.float16)
from torch.nn.attention import sdpa_kernel, SDPBackend
for b in [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]:
    try:
        with sdpa_kernel(b): torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
        res[f'sdpa_{b.name}'] = 'ok'
    except Exception as e: res[f'sdpa_{b.name}'] = repr(e)[:200]
print('SDPA', {k: v for k, v in res.items() if k.startswith('sdpa')}, flush=True)

chat = tok.apply_chat_template([{"role": "user", "content": "Explain in detail how a car engine works, step by step."}],
                               add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].cuda()
code = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'kivi_cache.py')).read()
edit = tok.apply_chat_template([{"role": "user", "content": "Rename the variable `bits` to `nbits` everywhere in this code and return the full code:\n\n" + code}],
                               add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].cuda()

def run(label, ids, n, **kw):
    try:
        torch.cuda.synchronize(); t = time.time()
        o = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False, **kw)
        torch.cuda.synchronize(); dt = time.time() - t
        k = o.shape[1] - ids.shape[1]
        res[label] = dict(tok_s=k / dt, new_tokens=k, seconds=dt); print('RUN', label, res[label], flush=True)
        return o
    except Exception as e:
        res[label] = 'ERROR ' + repr(e)[:400]; print('RUN', label, res[label], flush=True); traceback.print_exc(); return None

base = run('dynamic', chat, 256)
run('dynamic_2', chat, 256)
st1 = run('static_first_call_incl_compile', chat, 256, cache_implementation='static')
st2 = run('static_second_call', chat, 256, cache_implementation='static')
st3 = run('static_third_call', chat, 256, cache_implementation='static')
if base is not None and st3 is not None: res['static_identical'] = bool(torch.equal(base, st3))
a = run('assisted_dynamic', chat, 256, assistant_model=draft)
if a is not None: res['assisted_identical'] = bool(torch.equal(base, a))
run('assisted_static', chat, 256, assistant_model=draft, cache_implementation='static')
run('assisted_static_2', chat, 256, assistant_model=draft, cache_implementation='static')
eb = run('edit_dynamic', edit, 400)
p = run('edit_prompt_lookup', edit, 400, prompt_lookup_num_tokens=10)
if eb is not None and p is not None: res['pld_identical'] = bool(torch.equal(eb, p))
run('edit_prompt_lookup_static', edit, 400, prompt_lookup_num_tokens=10, cache_implementation='static')
run('edit_prompt_lookup_static_2', edit, 400, prompt_lookup_num_tokens=10, cache_implementation='static')
json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"res_static_{T.split('/')[-1]}.json"), 'w'), indent=1)
print('DONE')
