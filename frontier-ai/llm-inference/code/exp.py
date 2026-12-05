import torch, time, json, sys
from transformers import AutoModelForCausalLM, AutoTokenizer
dev='cuda'; dt=torch.float16
res={}
def load(n):
    m=AutoModelForCausalLM.from_pretrained(n, dtype=dt).to(dev).eval(); return m
def sync(): torch.cuda.synchronize()
tokS=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')
prompt="Explain in detail how a car engine works, step by step."
def gen_time(m,ids,n,**kw):
    sync(); t=time.time(); out=m.generate(ids,max_new_tokens=n,min_new_tokens=n,do_sample=False,**kw); sync(); return time.time()-t,out
# EXP1 cache vs no cache
for name in ['Qwen/Qwen2.5-0.5B-Instruct','Qwen/Qwen2.5-1.5B-Instruct']:
    m=load(name); tok=AutoTokenizer.from_pretrained(name)
    ids=tok(prompt,return_tensors='pt').input_ids.to(dev)
    gen_time(m,ids,16)
    r={}
    for n in [128,512,1024]:
        tc,_=gen_time(m,ids,n,use_cache=True)
        tn,_=gen_time(m,ids,n,use_cache=False)
        r[n]=dict(cache_tps=n/tc,nocache_tps=n/tn,speedup=tn/tc)
        print('EXP1',name,n,r[n],flush=True)
    res['exp1_'+name]=r
    del m; torch.cuda.empty_cache()
# EXP2 KV size formula vs measured, EXP3 TTFT vs per-token
name='Qwen/Qwen2.5-1.5B-Instruct'; m=load(name); cfg=m.config
L=cfg.num_hidden_layers; kvh=cfg.num_key_value_heads; hd=getattr(cfg,'head_dim',None) or cfg.hidden_size//cfg.num_attention_heads
per_tok=2*L*kvh*hd*2
print('CFG',L,cfg.num_attention_heads,kvh,hd,'bytes/token',per_tok,flush=True)
r2={}
for T in [1024,4096,16384,32768]:
    ids=torch.randint(100,20000,(1,T),device=dev)
    torch.cuda.empty_cache(); sync(); base=torch.cuda.memory_allocated()
    with torch.no_grad():
        sync(); t=time.time(); out=m(ids,use_cache=True,logits_to_keep=1); sync(); ttft=time.time()-t
        pkv=out.past_key_values
        sz=sum(l.keys.numel()*l.keys.element_size()+l.values.numel()*l.values.element_size() for l in pkv.layers)
        del out
        torch.cuda.empty_cache(); after=torch.cuda.memory_allocated()
        # decode 32 tokens timing
        nxt=ids[:,-1:]
        sync(); t=time.time()
        for i in range(32):
            o=m(nxt,past_key_values=pkv,use_cache=True); pkv=o.past_key_values; nxt=o.logits[:,-1:].argmax(-1)
        sync(); tpot=(time.time()-t)/32
    r2[T]=dict(formula_MB=per_tok*T/2**20,cache_tensors_MB=sz/2**20,alloc_delta_MB=(after-base)/2**20,ttft_ms=ttft*1e3,tpot_ms=tpot*1e3)
    print('EXP2/3',T,r2[T],flush=True)
    del pkv,o; torch.cuda.empty_cache()
res['exp2_3']=r2
# EXP7 batch sweep
tok=AutoTokenizer.from_pretrained(name); tok.padding_side='left'
r7={}
for B in [1,4,16,64,128]:
    ids=tok([prompt]*B,return_tensors='pt',padding=True).to(dev)
    t,_=gen_time(m,ids.input_ids,128,attention_mask=ids.attention_mask)
    r7[B]=dict(total_tps=B*128/t,per_seq_tps=128/t,ms_per_step=t/128*1e3)
    print('EXP7',B,r7[B],flush=True)
res['exp7']=r7
# EXP4 speculative
draft=load('Qwen/Qwen2.5-0.5B-Instruct')
r4={}
for tgt in ['Qwen/Qwen2.5-1.5B-Instruct','Qwen/Qwen2.5-7B-Instruct']:
    if tgt!=name:
        del m; torch.cuda.empty_cache(); m=load(tgt)
    tok=AutoTokenizer.from_pretrained(tgt)
    msgs=[{"role":"user","content":prompt}]
    ids=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors='pt',return_dict=True)['input_ids'].to(dev)
    gen_time(m,ids,16)
    tb,ob=gen_time(m,ids,256)
    ta,oa=gen_time(m,ids,256,assistant_model=draft)
    same=torch.equal(ob[0,:oa.shape[1]],oa[0,:ob.shape[1]])
    r4[tgt]=dict(base_tps=256/tb,assisted_tps=256/ta,speedup=tb/ta,identical=bool(same))
    print('EXP4',tgt,r4[tgt],flush=True)
    # prompt lookup: summarise/edit a provided text
    text=(prompt+" ")*1
    doc=" ".join(["The KV cache stores the key and value vectors of every previous token so the model does not recompute them."]*1)
    code="def add(a, b):\n    return a + b\n\n"*1
    src=open(__file__).read()[:2500]
    msgs=[{"role":"user","content":"Rewrite this Python code exactly, but rename the variable `res` to `results`. Output only code.\n\n"+src}]
    ids=tok.apply_chat_template(msgs,add_generation_prompt=True,return_tensors='pt',return_dict=True)['input_ids'].to(dev)
    tb,ob=gen_time(m,ids,300)
    tp,op=gen_time(m,ids,300,prompt_lookup_num_tokens=10)
    r4[tgt+'_pld']=dict(base_tps=300/tb,pld_tps=300/tp,speedup=tb/tp,identical=bool(torch.equal(ob,op)),prompt_len=ids.shape[1])
    print('EXP4-PLD',tgt,r4[tgt+'_pld'],flush=True)
res['exp4']=r4
json.dump(res,open('results.json','w'),indent=1,default=str)
print('DONE')
