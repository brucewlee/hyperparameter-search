"""Subsample 500 examples from Tulu v3 SFT mixture, stratified by source dataset.
Excludes non-English examples."""

import json
import math
import random
from collections import Counter, defaultdict

from datasets import load_dataset

SEED = 42
N = 1000
OUTPUT_PATH = "tulu3_1000.jsonl"

EXCLUDE_SOURCES = {
    "ai2-adapt-dev/tulu_v3.9_aya_100k",
}

random.seed(SEED)

ds = load_dataset("allenai/tulu-3-sft-mixture", split="train")

# Fast batch filter: exclude multilingual sources, then filter non-English
ds = ds.filter(lambda batch: [s not in EXCLUDE_SOURCES for s in batch["source"]], batched=True)


def is_english_batch(batch):
    results = []
    for messages in batch["messages"]:
        eng = True
        for msg in messages:
            content = msg["content"]
            if content and sum(1 for c in content if ord(c) < 128) / len(content) < 0.9:
                eng = False
                break
        results.append(eng)
    return results


ds = ds.filter(is_english_batch, batched=True, batch_size=1000)
print(f"After filtering: {len(ds)} English examples")

# Group indices by source
source_to_indices = defaultdict(list)
for i, source in enumerate(ds["source"]):
    source_to_indices[source].append(i)

total = len(ds)

# Proportional allocation
raw_alloc = {s: (len(idxs) / total) * N for s, idxs in source_to_indices.items()}
floor_alloc = {s: max(1, math.floor(v)) for s, v in raw_alloc.items()}
remainder = N - sum(floor_alloc.values())
fractional = {s: raw_alloc[s] - floor_alloc[s] for s in raw_alloc}
for s in sorted(fractional, key=fractional.get, reverse=True):
    if remainder <= 0:
        break
    floor_alloc[s] += 1
    remainder -= 1

# Sample from each source
selected_indices = []
for source, n_sample in floor_alloc.items():
    idxs = source_to_indices[source]
    selected_indices.extend(random.sample(idxs, min(n_sample, len(idxs))))

random.shuffle(selected_indices)
subset = ds.select(selected_indices)

with open(OUTPUT_PATH, "w") as f:
    for ex in subset:
        f.write(json.dumps({"messages": ex["messages"]}) + "\n")

print(f"Saved {len(selected_indices)} examples to {OUTPUT_PATH}")
print(f"\nStratified composition:")
source_counts = Counter(subset["source"])
for name, count in source_counts.most_common():
    short = name.split("/")[-1]
    print(f"  {short}: {count}")
