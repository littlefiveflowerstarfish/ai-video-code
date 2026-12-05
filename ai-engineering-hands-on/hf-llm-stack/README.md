# Hugging Face LLM Stack Explained: Transformers, PEFT, TRL and Friends, Hands-On (Free Colab, 2026)

- Video: https://youtu.be/79TJ-P6v324
- Playlists: AI Engineering Hands-On, Transformers Tutorial
- Made: 2026-11-28

## Notebooks

Outputs are stripped: run the notebook to see your own results. Free tiers are enough (Colab T4 / TPU v5e-1, Kaggle T4).

- `notebooks/hf_llm_stack.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/littlefiveflowerstarfish/ai-video-code/blob/main/ai-engineering-hands-on/hf-llm-stack/notebooks/hf_llm_stack.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/littlefiveflowerstarfish/ai-video-code/blob/main/ai-engineering-hands-on/hf-llm-stack/notebooks/hf_llm_stack.ipynb)

## Code

- `code/DRYRUN.md` (2.6 KB)
- `code/before.py` (0.6 KB)
- `code/cells.py` (10.8 KB)
- `code/dbg.py` (0.9 KB)
- `code/grpo1.py` (3.2 KB)
- `code/grpo2.py` (3.3 KB)
- `code/grpo3.py` (3.4 KB)
- `code/probe.py` (1.4 KB)
- `code/run_local.py` (1.4 KB)
- `code/sft1.py` (1.7 KB)

`code/` holds the local dry-run scripts (`run_local.py`, GRPO/SFT probes). Trained adapters and the merged GRPO model (~3.5 GB) are not included; the notebook re-creates them.

## Requirements

See `requirements.txt` (unpinned). On Colab/Kaggle most of it is preinstalled; the notebook's first cell installs the rest.
