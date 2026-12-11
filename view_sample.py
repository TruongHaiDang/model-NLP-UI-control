import json
import random

DATASET_PATH = "datasets/cleaned/train.jsonl"
NUM_SAMPLES = 3

samples = {
    "mind2web": [],
    "rico_sca": []
}

counts = {source: 0 for source in samples}

with open(DATASET_PATH, encoding="utf-8") as f:
    for line in f:
        sample = json.loads(line)
        source = sample["source"]

        if source not in samples:
            continue

        counts[source] += 1

        if len(samples[source]) < NUM_SAMPLES:
            samples[source].append(sample)
        else:
            i = random.randrange(counts[source])
            if i < NUM_SAMPLES:
                samples[source][i] = sample

for source, records in samples.items():
    print(f"\n{'=' * 80}")
    print(f"SOURCE: {source}")
    print(f"{'=' * 80}")

    for sample in records:
        print(json.dumps(sample, indent=2, ensure_ascii=False))
        print("-" * 80)