"""T4-like vLLM run: fp16 weights, forced TRITON_ATTN (what vLLM picks on SM 7.5), fixed 10 GiB KV budget.
usage: python exp_vllm_t4.py KV_DTYPE [MODEL]
Prints: KV capacity (tokens), batch throughput, GSM8K-50 exact match, needle 16K, prefix caching speedup.
"""
import sys, os, time, json, re, random
from vllm import LLM, SamplingParams

KV = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else 'Qwen/Qwen2.5-1.5B-Instruct'
SP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGET = int(float(os.environ.get('KV_GIB', '10')) * 2**30)
EAGER = os.environ.get('EAGER', '0') == '1'


def last_num(s):
    n = re.findall(r'-?\d[\d,]*\.?\d*', s.replace('$', ''))
    return n[-1].replace(',', '').rstrip('.') if n else None


def main():
    res = dict(kv_cache_dtype=KV, model=MODEL, kv_budget_gib=BUDGET / 2**30, eager=EAGER)
    t0 = time.time()
    llm = LLM(MODEL, dtype='float16', kv_cache_dtype=KV, **({} if os.environ.get('ATTN','TRITON_ATTN')=='default' else {'attention_backend': os.environ.get('ATTN','TRITON_ATTN')}),
              kv_cache_memory_bytes=BUDGET, max_model_len=20480, enable_prefix_caching=True,
              enforce_eager=EAGER, seed=0, **({'kv_cache_dtype_skip_layers': os.environ['SKIP'].split(',')} if os.environ.get('SKIP') else {}))
    res['startup_s'] = time.time() - t0
    tok = llm.get_tokenizer()
    # capacity in tokens, straight from the engine
    try:
        kvc = llm.llm_engine.vllm_config.cache_config
        res['num_gpu_blocks'] = kvc.num_gpu_blocks; res['block_size'] = kvc.block_size
        res['kv_tokens'] = kvc.num_gpu_blocks * kvc.block_size
    except Exception as e:
        res['kv_tokens_err'] = repr(e)
    print('CAP', res, flush=True)

    # 1) batch throughput: 256 requests x 256 output tokens
    sp = SamplingParams(max_tokens=256, min_tokens=256, ignore_eos=True, temperature=0)
    prompts = [f"Request {i}: Explain in detail how a car engine works, step by step." for i in range(256)]
    llm.generate(prompts[:8], sp, use_tqdm=False)
    t = time.time(); outs = llm.generate(prompts, sp, use_tqdm=False); dt = time.time() - t
    res['batch256_tok_s'] = sum(len(o.outputs[0].token_ids) for o in outs) / dt
    t = time.time(); o1 = llm.generate(prompts[:1], sp, use_tqdm=False); res['single_tok_s'] = 256 / (time.time() - t)
    print('TPUT', res['batch256_tok_s'], res['single_tok_s'], flush=True)

    # 2) GSM8K first 50 test items, greedy, zero-shot chat
    data = json.load(open(f'{SP}/data/gsm8k100.json'))[:50]
    msgs = [[{"role": "user", "content": d['question'] + "\nSolve step by step, then give the final answer after '####'."}] for d in data]
    ptxt = [tok.apply_chat_template(mm, add_generation_prompt=True, tokenize=False) for mm in msgs]
    outs = llm.generate(ptxt, SamplingParams(max_tokens=512, temperature=0), use_tqdm=False)
    ok = 0
    for d, o in zip(data, outs):
        gold = d['answer'].split('####')[-1].strip().replace(',', '')
        txt = o.outputs[0].text
        pred = last_num(txt.split('####')[-1]) if '####' in txt else last_num(txt)
        try: ok += abs(float(pred) - float(gold)) < 1e-6
        except Exception: pass
    res['gsm8k50'] = ok
    print('GSM8K', ok, '/ 50', flush=True)

    # 3) needle in a haystack at ~16K tokens, 5 depths
    text = open(f'{SP}/data/wt2_test.txt').read()
    ids = tok(text).input_ids
    nd = 0; outs_n = []
    for i, d in enumerate([0.1, 0.3, 0.5, 0.7, 0.9]):
        code = f"{random.Random(16384*10+i).randint(100000, 999999)}"
        hay = tok.decode(ids[i*3000: i*3000 + 16000])
        cut = int(len(hay) * d)
        ctx = hay[:cut] + f" The secret passcode for the vault is {code}. Remember it. " + hay[cut:]
        p = tok.apply_chat_template([{"role": "user", "content": ctx + "\n\nWhat is the secret passcode for the vault? Answer with the number only."}],
                                    add_generation_prompt=True, tokenize=False)
        a = llm.generate([p], SamplingParams(max_tokens=12, temperature=0), use_tqdm=False)[0].outputs[0].text
        nd += code in a; outs_n.append((d, code, a.strip()))
    res['needle16k'] = nd; res['needle_outs'] = outs_n
    print('NEEDLE', nd, outs_n, flush=True)

    # 4) prefix caching: 64 requests sharing a ~3000-token prefix
    prefix = "You are a helpful assistant. Here is a long manual:\n" + (" The KV cache stores keys and values for every past token." * 270)
    qs = [prefix + f"\nQuestion {i}: summarize in one sentence." for i in range(64)]
    sp2 = SamplingParams(max_tokens=16, temperature=0)
    llm.reset_prefix_cache()
    t = time.time(); llm.generate(qs, sp2, use_tqdm=False); res['prefix_cold_s'] = time.time() - t
    t = time.time(); llm.generate(qs, sp2, use_tqdm=False); res['prefix_warm_s'] = time.time() - t
    print('PREFIX', res['prefix_cold_s'], res['prefix_warm_s'], flush=True)
    json.dump(res, open(f"{os.path.dirname(os.path.abspath(__file__))}/res_vllm_t4_{KV}{'_eager' if EAGER else ''}_{os.environ.get('ATTN','TRITON_ATTN')}_skip{os.environ.get('SKIP','')}.json", 'w'), indent=1)
    print('DONE')


if __name__ == '__main__':
    main()
