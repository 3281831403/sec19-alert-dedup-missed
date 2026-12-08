"""Public acceptance tests for sec19-alert-dedup-missed.

Every test builds a deterministic alert history, fits the memory, serializes
it, restores it and decides unseen alerts through the restored copy.  Each test
asserts the duplicate F1 floor and the serialized size ceiling together.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import alertdedup as mod

QUALITY_MIN = 0.85
SIZE_MAX = 2200

RULES = 20
ENTITIES = 40


def make_workload(seed, history=240, queries=120, rules=RULES, entities=ENTITIES,
                  buckets=3, duplicate_share=0.5):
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


def quality_of(preds, truth):
    tp = fp = fn = 0
    for guess, wanted in zip(preds, truth):
        if wanted and guess:
            tp += 1
        elif wanted:
            fn += 1
        elif guess:
            fp += 1
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every alert"
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"dedup F1 {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_dedup():
    assert_balanced(8301)


def test_second_seed():
    assert_balanced(8302, history=260)


def test_third_seed():
    assert_balanced(8303, history=220)


def test_deterministic_roundtrip():
    workload = make_workload(8304)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored memory must decide identically"
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"dedup F1 {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_fourth_seed():
    assert_balanced(8305, history=280)