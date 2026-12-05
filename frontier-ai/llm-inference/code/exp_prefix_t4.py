import time, sys, json, os
from vllm import LLM, SamplingParams
def main():
    pc = sys.argv[1] == 'on'
    llm = LLM('Qwen/Qwen2.5-1.5B-Instruct', dtype='float16', attention_backend='TRITON_ATTN',
              kv_cache_memory_bytes=10*2**30, max_model_len=4096, enable_prefix_caching=pc)
    prefix = "You are a helpful assistant. Here is a long manual:\n" + (" The KV cache stores keys and values for every past token." * 270)
    qs = [prefix + f"\nQuestion {i}: summarize in one sentence." for i in range(64)]
    sp = SamplingParams(max_tokens=16, temperature=0)
    llm.generate(qs[:1], sp, use_tqdm=False)
    t = time.time(); llm.generate(qs, sp, use_tqdm=False); dt = time.time() - t
    print('PREFIX', 'on' if pc else 'off', dt, len(llm.get_tokenizer()(qs[0]).input_ids), flush=True)
    sp = SamplingParams(max_tokens=256, min_tokens=256, ignore_eos=True, temperature=0)
    for N in [1, 16, 128, 512]:
        ps = [f"Request {i}: Explain in detail how a car engine works." for i in range(N)]
        t = time.time(); o = llm.generate(ps, sp, use_tqdm=False); dt = time.time() - t
        print('BATCH', N, N*256/dt, flush=True)
if __name__ == '__main__': main()
