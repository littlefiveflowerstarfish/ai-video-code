# The PyTorch Stack Explained: Tensors, Autograd, torch.compile, FSDP2, torchao and Export, Hands-On (Free Colab, 2026)

- Video: https://youtu.be/LOFUE6HAsDQ
- Playlists: AI Engineering Hands-On, Pytorch Tutorial
- Made: 2026-11-29

## Notebooks

Outputs are stripped: run the notebook to see your own results. Free tiers are enough (Colab T4 / TPU v5e-1, Kaggle T4).

- `notebooks/pytorch_stack.ipynb` [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/littlefiveflowerstarfish/ai-video-code/blob/main/ai-engineering-hands-on/pytorch-stack/notebooks/pytorch_stack.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/littlefiveflowerstarfish/ai-video-code/blob/main/ai-engineering-hands-on/pytorch-stack/notebooks/pytorch_stack.ipynb)

## Code

- `code/cells.py` (18.8 KB)
- `code/dist_demo.py` (1.3 KB)
- `code/order.txt` (0.2 KB)
- `code/run_local.py` (1.5 KB)

`code/run_local.py` dry-runs the cells with T4-sized memory caps. Exported model files (`gpt.pt/.pt2/.pte/.onnx`, ~170 MB) are not included; the notebook re-creates them.

## Requirements

See `requirements.txt` (unpinned). On Colab/Kaggle most of it is preinstalled; the notebook's first cell installs the rest.
