# LLM Inference Explained: KV Cache, Speculative Decoding & the Tricks Behind Fast AI (2026)

- Video: https://youtu.be/MPI9Iiaib-k
- Playlists: Frontier AI
- Made: 2026-11-22

## Notebooks

Outputs are stripped: run the notebook to see your own results. Free tiers are enough (Colab T4 / TPU v5e-1, Kaggle T4).

- `notebooks/llm_inference.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/littlefiveflowerstarfish/ai-video-code/blob/main/frontier-ai/llm-inference/notebooks/llm_inference.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/littlefiveflowerstarfish/ai-video-code/blob/main/frontier-ai/llm-inference/notebooks/llm_inference.ipynb)

## Code

- `code/cells.py` (7.7 KB)
- `code/diag_keys.py` (2.0 KB)
- `code/exp.py` (4.4 KB)
- `code/exp2.py` (3.1 KB)
- `code/exp_kvq.py` (6.2 KB)
- `code/exp_prefix_t4.py` (1.2 KB)
- `code/exp_qcache.py` (1.6 KB)
- `code/exp_static.py` (3.5 KB)
- `code/exp_vllm.py` (1.7 KB)
- `code/exp_vllm_t4.py` (5.0 KB)
- `code/kivi_cache.py` (4.7 KB)
- `code/res_kvq_Qwen2.5-1.5B-Instruct_bytes.json` (1.6 KB)
- `code/res_kvq_Qwen2.5-1.5B-Instruct_needle.json` (3.9 KB)
- `code/res_kvq_Qwen2.5-1.5B-Instruct_ppl.json` (0.4 KB)
- `code/res_kvq_Qwen2.5-1.5B-Instruct_ppl_pertok4-pertok2-kivi4.json` (0.3 KB)
- `code/res_kvq_Qwen2.5-1.5B-Instruct_speed.json` (1.3 KB)
- `code/res_kvq_Qwen2.5-3B-Instruct_needle_fp16-hqq4-hqq2-kivi4-kivi2.json` (4.2 KB)
- `code/res_kvq_Qwen2.5-3B-Instruct_ppl.json` (0.5 KB)
- `code/res_kvq_Qwen2.5-3B-Instruct_speed_fp16-hqq4-hqq2-kivi4-kivi2.json` (1.3 KB)
- `code/res_static_Qwen2.5-1.5B-Instruct.json` (1.5 KB)
- `code/res_vllm_t4_auto.json` (0.6 KB)
- `code/res_vllm_t4_auto_FLEX_ATTENTION_skip.json` (0.6 KB)
- `code/res_vllm_t4_auto_default.json` (0.6 KB)
- `code/res_vllm_t4_auto_eager_TRITON_ATTN.json` (0.6 KB)
- `code/res_vllm_t4_int4_per_token_head.json` (0.8 KB)
- `code/res_vllm_t4_int4_per_token_head_TRITON_ATTN_skip0.json` (0.6 KB)
- `code/res_vllm_t4_int8_per_token_head.json` (0.6 KB)
- `code/results2.json` (1.0 KB)
- `code/results_vllm.json` (0.5 KB)
- `code/simulate.py` (1.2 KB)

`code/exp*.py` are the measurement scripts behind the numbers in the video; `res_*.json` / `results*.json` are their outputs.

## Requirements

See `requirements.txt` (unpinned). On Colab/Kaggle most of it is preinstalled; the notebook's first cell installs the rest.
