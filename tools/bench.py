"""Print the duplicate F1 and the artifact size of the current dedup build.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import alertdedup as mod

QUALITY_MIN = 0.85
SIZE_MAX = 2200

PROFILES = {
    "small": dict(history=24, queries=60),
    "large": dict(history=240, queries=120),
}


def make_workload(seed, history, queries, rules=20, entities=40, buckets=3, duplicate_share=0.5):
    rnd = random.Random(seed)
    samples = []
    for _ in range(history):
        samples.append({
            "rule": rnd.randrange(rules),
            "entity": rnd.randrange(entities),
            "bucket": rnd.randrange(buckets),
        })
    known = {(item["rule"], item["entity"], item["bucket"]) for item in samples}
    known_list = sorted(known)
    queries_out = []
    truth = []
    for index in range(queries):
        if index < int(queries * duplicate_share) and known_list:
            rule, entity, bucket = known_list[rnd.randrange(len(known_list))]
            queries_out.append({"rule": rule, "entity": entity, "bucket": bucket})
            truth.append(1)
        else:
            alert = {"rule": rnd.randrange(rules), "entity": entities + rnd.randrange(entities),
                     "bucket": rnd.randrange(buckets)}
            queries_out.append(alert)
            truth.append(1 if (alert["rule"], alert["entity"], alert["bucket"]) in known else 0)
    return {"samples": samples, "queries": queries_out, "truth": truth}


def run(scale):
    config = PROFILES[scale]
    workload = make_workload(2036, **config)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = mod.score(mod.deserialize(data), workload["queries"])
    tp = fp = fn = 0
    for guess, wanted in zip(preds, workload["truth"]):
        if wanted and guess:
            tp += 1
        elif wanted:
            fn += 1
        elif guess:
            fp += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    quality = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"scale={scale} history={config['history']} queries={config['queries']}")
    print(f"quality={quality:.4f} (floor {QUALITY_MIN})")
    print(f"size={len(data)} bytes (ceiling {SIZE_MAX})")
    print("quality_ok=", quality >= QUALITY_MIN)
    print("size_ok=", len(data) <= SIZE_MAX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default="small")
    args = parser.parse_args()
    run(args.scale)


if __name__ == "__main__":
    main()