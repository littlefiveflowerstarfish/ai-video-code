import csv, json, time
from ollama import chat

reviews = list(csv.DictReader(open("reviews.csv")))
schema = {"type": "object", "required": ["sentiment"],
          "properties": {"sentiment": {"enum": ["positive", "negative", "mixed"]}}}

start, correct = time.time(), 0
for r in reviews:
    reply = chat(model="gemma4:e2b", think=False, format=schema, messages=[
        {"role": "user", "content": "Sentiment of this review: " + r["review"]}])
    guess = json.loads(reply.message.content)["sentiment"]
    correct += guess == r["label"]
    print(f"{guess:9} {r['review'][:55]}")

print(f"{correct}/{len(reviews)} correct in {time.time() - start:.1f} s")
