import sys  # needs the kivi/hqq helpers importable (pip install hqq)
import torch,time,json
from transformers import AutoModelForCausalLM
m=AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct',dtype=torch.float16).cuda().eval()
res={}
ids=torch.randint(1000,20000,(1,16384),device='cuda')
for name,kw in [('dynamic_fp16',{}),('quanto_int4',dict(cache_implementation='quantized',cache_config={'backend':'quanto','nbits':4,'axis_key':0,'axis_value':0})),('quanto_int2',dict(cache_implementation='quantized',cache_config={'backend':'quanto','nbits':2,'axis_key':0,'axis_value':0}))]:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base=torch.cuda.memory_allocated()
    torch.cuda.synchronize(); t=time.time()
    out=m.generate(ids,max_new_tokens=64,min_new_tokens=64,do_sample=False,return_dict_in_generate=True,**kw)
    torch.cuda.synchronize(); dt=time.time()-t
    c=out.past_key_values
    try:
        sz=0
        for l in c.layers:
            for a in vars(l).values():
                if torch.is_tensor(a): sz+=a.numel()*a.element_size()
                elif hasattr(a,'_data'):
                    for t in [getattr(a,'_data',None),getattr(a,'_scale',None),getattr(a,'_shift',None)]:
                        if torch.is_tensor(t): sz+=t.numel()*t.element_size()
                        elif t is not None and hasattr(t,'_data'): sz+=t._data.numel()*t._data.element_size()
    except Exception as e: sz=-1
    res[name]=dict(cache_bytes_MB=sz/2**20,peak_MB=(torch.cuda.max_memory_allocated()-base)/2**20,seconds=dt)
    print('QC',name,res[name],flush=True); del out,c
json.dump(res,open('results_qcache.json','w'),indent=1); print('DONE')
