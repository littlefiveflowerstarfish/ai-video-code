# vLLM Explained: How It Makes LLMs Fast, How to Use It, vLLM vs SGLang (Hands-On, 2026)

- Video: https://youtu.be/ryvXKkbA27A
- Playlists: AI Engineering Hands-On
- Made: 2026-11-26

## Notebooks

Outputs are stripped: run the notebook to see your own results. Free tiers are enough (Colab T4 / TPU v5e-1, Kaggle T4).

- `notebooks/vllm_explained.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/littlefiveflowerstarfish/ai-video-code/blob/main/ai-engineering-hands-on/vllm-explained/notebooks/vllm_explained.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/littlefiveflowerstarfish/ai-video-code/blob/main/ai-engineering-hands-on/vllm-explained/notebooks/vllm_explained.ipynb)

## Code

- `code/DRYRUN.md` (12.6 KB)
- `code/cells.py` (14.9 KB)
- `code/compare_load.py` (2.1 KB)
- `code/compare_results.jsonl` (5.0 KB)
- `code/results_local.json` (2.4 KB)
- `code/run_local.py` (2.7 KB)

`code/run_local.py` dry-runs the cells; set `LOCAL_GPU_GIB` to your GPU's total memory so budgets scale to a 15 GB T4, and `SGLANG_ENV` to a separate SGLang env for the comparison cells.

## Requirements

See `requirements.txt` (unpinned). On Colab/Kaggle most of it is preinstalled; the notebook's first cell installs the rest.
