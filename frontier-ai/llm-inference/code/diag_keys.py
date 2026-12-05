import sys,os,torch; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.cache_utils import HQQQuantizer
from kivi_cache import quant
SP=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name=sys.argv[1]
tok=AutoTokenizer.from_pretrained(name); m=AutoModelForCausalLM.from_pretrained(name,dtype=torch.float16).cuda().eval()
ids=tok(open(f'{SP}/data/wt2_test.txt').read()[:60000],return_tensors='pt').input_ids[:,:4096].cuda()
c=DynamicCache(config=m.config)
with torch.no_grad(): m(ids,past_key_values=c,logits_to_keep=1)
def rel(a,b): return ((a.float()-b.float()).norm()/b.float().norm()).item()
def fq(x,bits,mode,G):
    B,H,T,D=x.shape; x=x.float()
    if mode=='tok':  y=x.view(B,H,T,D//G,G); q,mn,sc=quant(y,bits,4)
    else:            y=x.view(B,H,T//G,G,D); q,mn,sc=quant(y,bits,3)
    return (q.float()*sc+mn).view(B,H,T,D)
def hq(x,bits,axis,rep=1):
    for _ in range(rep):
        q,meta=HQQQuantizer.quantize(x,axis=axis,device=x.device,compute_dtype=x.dtype,nbits=bits,group_size=64)
        meta['compute_dtype']=x.dtype; HQQQuantizer.cuda(q,meta=meta,device=x.device)
        x=HQQQuantizer.dequantize(q,meta).view_as(x).to(torch.float16)
    return x
for L in [0,13,27]:
    K=c.layers[L].keys; V=c.layers[L].values
    cmax=K.float().abs().amax(dim=(0,1,2)); 
    print(f'L{L} key |max| per channel: top3 {cmax.topk(3).values.tolist()} median {cmax.median().item():.2f}; value |max| top {V.float().abs().amax(dim=(0,1,2)).max().item():.2f} median {V.float().abs().amax(dim=(0,1,2)).median().item():.2f}')
    for bits in [4,2]:
        print(f'  int{bits} relerr K per-token {rel(fq(K,bits,"tok",32),K):.3f} per-channel {rel(fq(K,bits,"ch",32),K):.3f} | V per-token {rel(fq(V,bits,"tok",32),V):.3f} per-channel {rel(fq(V,bits,"ch",32),V):.3f}'
              f' | HQQ K ax1 {rel(hq(K,bits,1),K):.3f} ax0 {rel(hq(K,bits,0),K):.3f} ax1x16 {rel(hq(K,bits,1,16),K):.3f}')
