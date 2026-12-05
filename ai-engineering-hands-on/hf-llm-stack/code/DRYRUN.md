# Local dry run (2026-11-28) of tools/cells.py — run_local.py, T4-like memory (torch capped at 14.74 GiB, vLLM shares scaled), fp16
Env: fresh venv, `pip install "trl[vllm]" peft bitsandbytes` -> transformers 5.22.2, trl 1.19.0, peft 0.22.0, datasets 5.2.0,
accelerate 1.16.0, bitsandbytes 0.50.2, vllm 0.34.0, torch 2.14.0 (vllm pins transformers/torch; without vllm: transformers 5.24.1).
Timings below are LOCAL (faster GPU than a T4); Colab numbers come from the capture.

Results (log_full.txt):
- hub: SmolLM2-360M repo: model.safetensors 723.7 MB, tokenizer.json 2.1 MB, ...; safetensors header: 290 tensors, 362 M numbers.
- tokens: "Hugging Face makes LLMs easy" -> 7 tokens ['H','ugging','ĠFace','Ġmakes','ĠLL','Ms','Ġeasy']; chat template shows <|im_start|> + default system prompt.
- model: LlamaForCausalLM, 32 x LlamaDecoderLayer, q 960->960, k/v 960->320 (GQA), gate/up 960->2560 + SiLU (SwiGLU), RMSNorm, rotary; 362 M params.
- before (base): "I'm sorry, I don't have any suggestions. ## 1.1.2.2.1.1.1..." / repeats the question in a loop.
- lora: trainable 8,683,520 of 370,504,640 (2.34%); q_proj -> lora.Linear with lora_A 960->16, lora_B 16->960.
- sft: 1 epoch, 283 steps, 96 s local; loss 1.90 -> ~0.82; accelerator.state: "Distributed environment: NO ... Mixed precision type: fp16".
- after: "A quick, healthy breakfast could be a bowl of oatmeal with fresh fruit and a glass of milk..." ; adapter 34 MB.
- quant: Qwen2.5-1.5B-Instruct fp16 3.09 GB vs 4-bit NF4 1.12 GB.
- grpo: before 20% correct / 36% tagged (50 test problems) -> 30 steps (2 problems x 8 answers), 120 s local -> after 64% / 86%.
- merge: 2.9 GB merged dir; serve: vLLM answers the muffin question with "<answer>$32</answer>" (note: "$" inside the tag; our extractor allows it).

Pitfalls found (worth a line in the video):
1. SFTTrainer refuses nn.DataParallel if more than one GPU is visible (Colab has one GPU, so it does not apply there).
2. After trainer.train() the model is still in training mode with gradient checkpointing -> generate() produced
   "Asystemsystemsystem..." garbage. model.eval() fixes it (cell "after").
3. The base model has no chat template -> borrow the -Instruct tokenizer (same vocab).
4. TRL's chunked-logprob Triton kernel needs a C compiler at runtime (local only; Colab has gcc).
5. GRPO prompt choice matters: "<think>/<answer>" prompt made the 0.5B skip reasoning (4% correct); on Qwen2.5-0.5B the
   tag was used <2% with the step-by-step prompt -> no reward signal. 1.5B + step-by-step prompt: 24-36% tagged = signal.
6. per_device_train_batch_size=32 OOMs at T4 budget; 16 + gradient checkpointing peaks ~9.4 GB + vLLM 0.3 share.
