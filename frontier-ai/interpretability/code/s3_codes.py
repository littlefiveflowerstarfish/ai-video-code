CODES.update({
 "nb_load": '''import kagglehub, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

path = kagglehub.model_download("google/gemma-2/transformers/gemma-2-2b")
tokenizer = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to("cuda:0")
model.eval()

n_params = sum(p.numel() for p in model.parameters())
print(path)
print(f"Gemma 2 2B: {n_params / 1e9:.2f}B parameters, {len(model.model.layers)} layers, float32 on {torch.cuda.get_device_name(0)}")''',

 "sae_load": '''import numpy as np
from huggingface_hub import hf_hub_download

# Gemma Scope: Google DeepMind's sparse autoencoder for layer 20 (16,384 features)
file = hf_hub_download("google/gemma-scope-2b-pt-res",
                       "layer_20/width_16k/average_l0_71/params.npz")
params = np.load(file)
for k in params.files:
    print(f"{k:10} {params[k].shape}")
W_enc, W_dec, b_enc, b_dec, threshold = (
    torch.tensor(params[k]).to("cuda:0") for k in ["W_enc", "W_dec", "b_enc", "b_dec", "threshold"])

def encode(x):   # JumpReLU: a feature fires only above its own threshold
    pre = x @ W_enc + b_enc
    return (pre > threshold) * torch.relu(pre)

def decode(acts):   # rebuild the activation from the features
    return acts @ W_dec + b_dec''',

 "sae_features": '''import requests
LAYER = 20

def residual(prompt):   # the residual stream right after layer 20
    ids = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        out = model(**ids, output_hidden_states=True)
    return out.hidden_states[LAYER + 1][0]

def explain(i):   # look the feature up on Neuronpedia
    url = f"https://www.neuronpedia.org/api/feature/gemma-2-2b/20-gemmascope-res-16k/{i}"
    ex = requests.get(url).json().get("explanations") or [{}]
    return ex[-1].get("description", "?")   # the newest auto-explanation

def top_features(prompt, k=8):
    acts = encode(residual(prompt))[-1]   # features at the last token
    vals, idx = acts.topk(k)
    print(f"{prompt!r}: {int((acts > 0).sum())} of {len(acts)} features fire on the last token")
    for v, i in zip(vals.tolist(), idx.tolist()):
        print(f"  #{i:<6} {v:6.1f}   {explain(i)}")
    print("  see each one at neuronpedia.org/gemma-2-2b/20-gemmascope-res-16k/<number>")

top_features("The Golden Gate Bridge is in San")''',

 "sae_contrast": '''top_features("The Eiffel Tower is in Paris")''',

 "sae_recon": '''x = residual("The Golden Gate Bridge is in San Francisco, California.")[1:]   # skip <bos>
acts = encode(x)
recon = decode(acts)
explained = 1 - (recon - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()
print(f"variance explained by the SAE: {explained.item():.1%}")
print(f"features active per token: {(acts > 0).sum(-1).float().mean().item():.0f} of 16384")
print(f"residual norm per token: {x.norm(dim=-1).median().item():.0f}")''',
})
CODES.update({
 "steer_bridge": '''def steer_sweep(feature, strengths, prompt="My favourite thing to do on the weekend is"):
    direction = W_dec[feature]   # the feature's direction in the residual stream
    def add_feature(module, inputs, output):   # runs after layer 20, at every position
        hidden = output[0] if isinstance(output, tuple) else output
        hidden += strength * direction
    hook = model.model.layers[LAYER].register_forward_hook(add_feature)
    ids = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    print(f"{prompt} ... (feature #{feature}: {explain(feature)})")
    for strength in strengths:
        out = model.generate(**ids, max_new_tokens=30, do_sample=False)
        text = tokenizer.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"{strength:>5} | {text.strip()}".replace("\\n", " "))
    hook.remove()

steer_sweep(1370, [0, 50, 100, 150, 300])   # 1370 = the bridge feature from our first prompt''',
 "steer_dogs": '''steer_sweep(12082, [0, 100, 200, 300, 400])   # 12082 = a "dogs" feature''',
})
