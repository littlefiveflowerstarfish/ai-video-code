"""Real diffusion frames from an open model (Stable Diffusion 1.5, fp16) for the video.

Writes assets/real/:
  steps/xt_NN.png    the noisy latent x_t decoded at each sampling step (what the sampler holds)
  steps/x0_NN.png    the model's guess of the clean image at each step (x0 prediction)
  forward/fwd_NN.png the finished image with noise added back at increasing noise levels (the forward process)
  cfg/cfg_<s>.png    the same seed and prompt at several guidance scales
  latent.png         the 64x64x4 latent shown as an image (first 3 channels), next to the 512x512 decode
  meta.json          prompt, seed, steps, scheduler, timings
Usage: .venv/bin/python assets/denoise.py
"""
import json, time
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

OUT = Path(__file__).resolve().parent / "real"
PROMPT = "a red fox sitting in fresh snow, soft morning light, photograph"
NEG = ""
SEED, STEPS = 7, 30
for d in ("steps", "forward", "cfg"):
    (OUT / d).mkdir(parents=True, exist_ok=True)

pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", variant="fp16",
                                               torch_dtype=torch.float16, safety_checker=None).to("cuda")
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
pipe.set_progress_bar_config(disable=True)
vae, sf = pipe.vae, pipe.vae.config.scaling_factor


def decode(lat):
    with torch.no_grad():
        img = vae.decode(lat / sf).sample
    return pipe.image_processor.postprocess(img, output_type="pil")[0]


alphas = pipe.scheduler.alphas_cumprod.to("cuda")
log = []


def cb(p, i, t, kw):
    lat = kw["latents"]                       # x_{t-1} after this step
    decode(lat).save(OUT / "steps" / f"xt_{i:02d}.png")
    log.append(int(t))
    return kw


# the x0 prediction needs the model's noise estimate: recompute it from the step's input with a tiny hook
x0_frames = []
orig_step = pipe.scheduler.step


def step_hook(model_output, timestep, sample, **kw):
    rd = kw.pop("return_dict", True)
    out = orig_step(model_output, timestep, sample, return_dict=True, **kw)
    x0_frames.append(out.pred_original_sample.detach().clone())
    return out if rd else (out.prev_sample,)


pipe.scheduler.step = step_hook
t0 = time.time()
g = torch.Generator("cuda").manual_seed(SEED)
img = pipe(PROMPT, negative_prompt=NEG, num_inference_steps=STEPS, guidance_scale=7.5, generator=g,
           callback_on_step_end=cb, callback_on_step_end_tensor_inputs=["latents"]).images[0]
gen_s = time.time() - t0
pipe.scheduler.step = orig_step
img.save(OUT / "final.png")
for i, x0 in enumerate(x0_frames):
    decode(x0).save(OUT / "steps" / f"x0_{i:02d}.png")

# the latent itself: 4 x 64 x 64 numbers, shown as a tiny picture (channels 0-2, normalised)
with torch.no_grad():
    x = pipe.image_processor.preprocess(img).to("cuda", torch.float16)
    lat = vae.encode(x).latent_dist.mean * sf
z = lat[0, :3].float(); z = (z - z.min()) / (z.max() - z.min())
from PIL import Image
Image.fromarray((z.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")).resize((512, 512), Image.NEAREST).save(OUT / "latent.png")

# forward process: add noise to the finished latent at increasing t
g2 = torch.Generator("cuda").manual_seed(1)
eps = torch.randn(lat.shape, generator=g2, device="cuda", dtype=lat.dtype)
TS = [0, 100, 250, 400, 550, 700, 850, 999]
for k, t in enumerate(TS):
    a = alphas[t].to(lat.dtype)
    decode(a.sqrt() * lat + (1 - a).sqrt() * eps).save(OUT / "forward" / f"fwd_{k:02d}.png")

# guidance sweep, same seed
for s in [1.0, 3.0, 7.5, 15.0]:
    g = torch.Generator("cuda").manual_seed(SEED)
    pipe(PROMPT, num_inference_steps=STEPS, guidance_scale=s, generator=g).images[0].save(OUT / "cfg" / f"cfg_{s:g}.png")

json.dump({"model": "stable-diffusion-v1-5/stable-diffusion-v1-5 (fp16)", "prompt": PROMPT, "seed": SEED, "steps": STEPS,
           "scheduler": "DDIM", "guidance": 7.5, "timesteps": log, "forward_t": TS, "latent_shape": list(lat.shape),
           "gen_seconds": round(gen_s, 2)}, open(OUT / "meta.json", "w"), indent=1)
print("done", round(gen_s, 2), "s;", len(x0_frames), "steps; latent", list(lat.shape))
