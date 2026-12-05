"""Colab cells for "OpenRouter from zero" (free models only; the key comes from Colab Secrets, never printed)."""
C = {}

C["first"] = '''from openai import OpenAI
from google.colab import userdata

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=userdata.get("OPENROUTER_API_KEY"),
)

reply = client.chat.completions.create(
    model="nvidia/nemotron-3-ultra-550b-a55b:free",
    messages=[{"role": "user", "content": "Give me three fun facts about octopuses, one short line each."}],
)
print("model:", reply.model)
print(reply.choices[0].message.content)'''

C["swap"] = '''question = "What is 17 x 23? Answer with just the number."

for model in ["nvidia/nemotron-3-ultra-550b-a55b:free",
              "baidu/ernie-5.5-flash-preview:free",
              "google/gemma-4-31b-it:free"]:
    try:
        r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": question}])
        print(f"{model:42} -> {r.choices[0].message.content.strip()}")
    except Exception as e:
        print(f"{model:42} -> busy right now ({type(e).__name__})")'''

C["fallback"] = '''reply = client.chat.completions.create(
    model="google/gemma-4-31b-it:free",            # first choice
    extra_body={"models": [
        "google/gemma-4-31b-it:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",  # if busy, try this
        "openrouter/free",                         # last resort: any free model
    ]},
    messages=[{"role": "user", "content": "Write a haiku about learning to code."}],
)
print("answered by:", reply.model)
print(reply.choices[0].message.content)'''

C["quota"] = '''import requests

key = userdata.get("OPENROUTER_API_KEY")
info = requests.get("https://openrouter.ai/api/v1/key",
                    headers={"Authorization": f"Bearer {key}"}).json()["data"]

print("free requests today:", info["free_model_daily_requests"])
print("spent on this key:  $", info["usage"])
print("key credit limit:   $", info["limit"])'''
