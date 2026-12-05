import torch, time, json
from transformers import AutoModelForCausalLM, AutoTokenizer
dev='cuda'; dt=torch.float16
def load(n): return AutoModelForCausalLM.from_pretrained(n, dtype=dt).to(dev).eval()
def sync(): torch.cuda.synchronize()
def gen_time(m,ids,n,**kw):
    sync(); t=time.time(); out=m.generate(ids,max_new_tokens=n,min_new_tokens=n,do_sample=False,repetition_penalty=1.0,**kw); sync(); return time.time()-t,out
res={}
# EXP1b long prompt cache vs no cache
name='Qwen/Qwen2.5-1.5B-Instruct'; m=load(name); tok=AutoTokenizer.from_pretrained(name)
for P in [256,2048,8192]:
    ids=torch.randint(1000,20000,(1,P),device=dev)
    gen_time(m,ids,4)
    tc,_=gen_time(m,ids,64,use_cache=True); tn,_=gen_time(m,ids,64,use_cache=False)
    res[f'exp1b_{P}']=dict(prompt=P,cache_tps=64/tc,nocache_tps=64/tn,speedup=tn/tc)
    print('EXP1b',res[f'exp1b_{P}'],flush=True)
del m; torch.cuda.empty_cache()
# EXP4 3B target, 0.5B draft
draft=load('Qwen/Qwen2.5-0.5B-Instruct'); tgt='Qwen/Qwen2.5-3B-Instruct'; m=load(tgt); tok=AutoTokenizer.from_pretrained(tgt)
prompt="Explain in detail how a car engine works, step by step."
ids=tok.apply_chat_template([{"role":"user","content":prompt}],add_generation_prompt=True,return_tensors='pt',return_dict=True)['input_ids'].to(dev)
gen_time(m,ids,8)
tb,ob=gen_time(m,ids,256); ta,oa=gen_time(m,ids,256,assistant_model=draft)
res['exp4_3b']=dict(base_tps=256/tb,assisted_tps=256/ta,speedup=tb/ta,identical=bool(torch.equal(ob,oa)))
print('EXP4',res['exp4_3b'],flush=True)
src=open(__file__).read()[:2500]
ids2=tok.apply_chat_template([{"role":"user","content":"Rewrite this Python code exactly, but rename the variable `res` to `results`. Output only code.\n\n"+src}],add_generation_prompt=True,return_tensors='pt',return_dict=True)['input_ids'].to(dev)
tb,ob=gen_time(m,ids2,300); tp,op=gen_time(m,ids2,300,prompt_lookup_num_tokens=10)
res['exp4_3b_pld']=dict(base_tps=300/tb,pld_tps=300/tp,speedup=tb/tp,identical=bool(torch.equal(ob,op)))
print('EXP4-PLD',res['exp4_3b_pld'],flush=True)
# manual greedy speculative loop to measure acceptance (k=5), no cache, counts only
@torch.no_grad()
def spec_accept(target,draftm,ids,new=200,k=5):
    seq=ids.clone(); steps=0; acc=[]
    while seq.shape[1]-ids.shape[1]<new:
        d=seq
        for _ in range(k):
            nt=draftm(d).logits[:,-1:].argmax(-1); d=torch.cat([d,nt],1)
        prop=d[:,seq.shape[1]:]
        tl=target(d).logits[:,seq.shape[1]-1:-1].argmax(-1)  # target preds for each proposed position
        match=(tl==prop)[0].int()
        n=int(match.cumprod(0).sum())
        acc.append(n)
        bonus=target(torch.cat([seq,prop[:,:n]],1)).logits[:,-1:].argmax(-1) if n==k else tl[:,n:n+1]
        seq=torch.cat([seq,prop[:,:n],bonus],1); steps+=1
    return dict(target_passes=steps,tokens=seq.shape[1]-ids.shape[1],tokens_per_pass=(seq.shape[1]-ids.shape[1])/steps,mean_accepted_of_k=sum(acc)/len(acc),alpha_per_token=sum(acc)/(len(acc)*k))
for nm,i in [('chat',ids),('code_edit',ids2)]:
    r=spec_accept(m,draft,i); res['accept_'+nm]=r; print('ACCEPT',nm,r,flush=True)
json.dump(res,open('results2.json','w'),indent=1)
print('DONE')
