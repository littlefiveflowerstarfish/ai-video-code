import re, sys
from vllm import LLM, SamplingParams
from datasets import load_dataset
def main():
    M = sys.argv[1]
    gsm = load_dataset("openai/gsm8k", "main")["test"].select(range(300))
    P = {
     "A": "Solve the math problem step by step. At the end, write the final number inside <answer> </answer>.",
     "B": "Solve the math problem. Reason briefly inside <think> </think>, then give only the final number inside <answer> </answer>.",
     "C": "Think step by step, then put the final number inside <answer></answer> tags.",
    }
    llm = LLM(M, dtype="half", gpu_memory_utilization=0.3, max_model_len=1024)
    NUM = re.compile(r"<answer>\s*\$?(-?[\d,]*\.?\d+)\s*</answer>")
    for k, s in P.items():
        msgs = [[{"role": "system", "content": s}, {"role": "user", "content": q}] for q in gsm["question"]]
        outs = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=400), use_tqdm=False)
        ok = fm = 0; L = 0
        for o, a in zip(outs, gsm["answer"]):
            t = o.outputs[0].text; L += len(o.outputs[0].token_ids); m = NUM.findall(t); a = a.split("####")[-1].strip().replace(",", "")
            fm += bool(m); ok += bool(m) and float(m[-1].replace(",", "")) == float(a)
        print(k, "acc", ok / 300, "fmt", fm / 300, "avg tokens", L / 300); print("   ", repr(outs[1].outputs[0].text[-200:]))
if __name__ == '__main__':
    main()
