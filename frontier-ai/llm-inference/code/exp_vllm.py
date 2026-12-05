import time, json
from vllm import LLM, SamplingParams
def main():
    res={}
    llm=LLM('Qwen/Qwen2.5-1.5B-Instruct',dtype='float16',gpu_memory_utilization=0.45,max_model_len=4096,enable_prefix_caching=False)
    sp=SamplingParams(max_tokens=256,min_tokens=256,ignore_eos=True,temperature=0)
    for N in [1,16,128,512]:
        prompts=[f"Request {i}: Explain in detail how a car engine works, step by step." for i in range(N)]
        t=time.time(); outs=llm.generate(prompts,sp,use_tqdm=False); dt=time.time()-t
        ntok=sum(len(o.outputs[0].token_ids) for o in outs)
        res[f'n{N}']=dict(requests=N,total_tps=ntok/dt,seconds=dt)
        print('VLLM',res[f'n{N}'],flush=True)
    # prefix sharing: 64 requests sharing a ~3000-token prefix, short outputs
    prefix="You are a helpful assistant. Here is a long manual:\n"+(" The KV cache stores keys and values for every past token."*270)
    qs=[prefix+f"\nQuestion {i}: summarize in one sentence." for i in range(64)]
    sp2=SamplingParams(max_tokens=16,temperature=0)
    t=time.time(); llm.generate(qs,sp2,use_tqdm=False); res['prefix_off_s']=time.time()-t
    print('PREFIX off',res['prefix_off_s'],flush=True)
    json.dump(res,open('results_vllm.json','w'),indent=1)
    del llm
    import gc,torch; gc.collect(); torch.cuda.empty_cache()
    llm=LLM('Qwen/Qwen2.5-1.5B-Instruct',dtype='float16',gpu_memory_utilization=0.45,max_model_len=4096,enable_prefix_caching=True)
    llm.generate(qs[:1],sp2,use_tqdm=False)
    t=time.time(); llm.generate(qs,sp2,use_tqdm=False); res['prefix_on_s']=time.time()-t
    print('PREFIX on',res['prefix_on_s'],flush=True)
    json.dump(res,open('results_vllm.json','w'),indent=1)
    print('DONE')
    
if __name__=='__main__':
    main()