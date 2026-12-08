"""Stress checks beyond the public acceptance tests (untrusted-workload safe)."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import alertdedup as mod


def make_workload(seed, history, queries, rules, entities, buckets, dup_share):
    rnd = random.Random(seed)
    samples = [{
        "rule": rnd.randrange(rules),
        "entity": rnd.randrange(entities),
        "bucket": rnd.randrange(buckets),
    } for _ in range(history)]
    known = {(s["rule"], s["entity"], s["bucket"]) for s in samples}
    known_list = sorted(known)
    queries_out, truth = [], []
    for index in range(queries):
        if index < int(queries * dup_share) and known_list:
            r, e, b = known_list[rnd.randrange(len(known_list))]
            queries_out.append({"rule": r, "entity": e, "bucket": b})
            truth.append(1)
        else:
            alert = {"rule": rnd.randrange(rules),
                     "entity": entities + rnd.randrange(entities),
                     "bucket": rnd.randrange(buckets)}
            queries_out.append(alert)
            truth.append(1 if (alert["rule"], alert["entity"], alert["bucket"]) in known else 0)
    return samples, queries_out, truth


def f1(preds, truth):
    tp = sum(1 for p, t in zip(preds, truth) if p and t)
    fp = sum(1 for p, t in zip(preds, truth) if p and not t)
    fn = sum(1 for p, t in zip(preds, truth) if not p and t)
    if tp == 0:
        return 0.0
    prec, rec = tp / (tp + fp), tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


worst_f1, worst_size = 1.0, 0

# 1) many seeds x history lengths x duplicate shares, incl. boundary-ish sizes
for seed in range(7000, 7040):
    for history in (1, 2, 50, 200, 220, 240, 260, 280, 400, 600):
        for share in (0.0, 0.1, 0.5, 0.9, 1.0):
            samples, queries, truth = make_workload(seed, history, 120, 20, 40, 3, share)
            data = mod.serialize(mod.fit(samples))
            preds = mod.score(mod.deserialize(data), queries)
            q, s = f1(preds, truth), len(data)
            worst_size = max(worst_size, s)
            if any(truth):
                worst_f1 = min(worst_f1, q)
                assert q >= 0.85, (seed, history, share, q, s)
            assert s <= 2200, (seed, history, share, q, s)

# 2) exotic field ranges (larger key spaces -> bit widths adapt via varints)
for seed, rules, entities, buckets in [
    (1, 1, 1, 1), (2, 1, 1, 8), (3, 200, 500, 16),
    (4, 1000, 1000, 64), (5, 70000, 1, 1), (6, 1, 1, 200000),
]:
    samples, queries, truth = make_workload(seed, 300, 150, rules, entities, buckets, 0.6)
    data = mod.serialize(mod.fit(samples))
    preds = mod.score(mod.deserialize(data), queries)
    q, s = f1(preds, truth), len(data)
    worst_size = max(worst_size, s)
    if any(truth):
        worst_f1 = min(worst_f1, q)
        assert q >= 0.85, (seed, q, s)
    assert s <= 2200, (seed, q, s)

# 3) order invariance: shuffled fits must serialize byte-identically
base = make_workload(99, 240, 0, 20, 40, 3, 0.5)[0]
ref = mod.serialize(mod.fit(base))
rnd = random.Random(7)
for _ in range(20):
    shuffled = base[:]
    rnd.shuffle(shuffled)
    assert mod.serialize(mod.fit(shuffled)) == ref, "fit/serialize must be order-independent"

# 4) repeated replay gives identical decisions; restored copies decide identically
model = mod.deserialize(ref)
queries = make_workload(101, 1, 200, 20, 40, 3, 0.5)[1]
first = mod.score(model, queries)
for _ in range(5):
    assert mod.score(mod.deserialize(ref), queries) == first

# 5) window-boundary triples: min and max values of every field round-trip exactly
edge = [
    {"rule": 0, "entity": 0, "bucket": 0},
    {"rule": 19, "entity": 39, "bucket": 2},
    {"rule": 0, "entity": 39, "bucket": 0},
    {"rule": 19, "entity": 0, "bucket": 2},
    {"rule": 7, "entity": 23, "bucket": 1},
]
restored = mod.deserialize(mod.serialize(mod.fit(edge)))
assert sorted(map(tuple, restored["triples"])) == sorted(
    (a["rule"], a["entity"], a["bucket"]) for a in edge)
assert mod.score(restored, edge) == [1] * len(edge)
near = [{"rule": 20, "entity": 39, "bucket": 2},
        {"rule": 19, "entity": 40, "bucket": 2},
        {"rule": 19, "entity": 39, "bucket": 3},
        {"rule": 0, "entity": 0, "bucket": 1}]
assert mod.score(restored, near) == [0] * len(near), "boundary-adjacent keys must not collide"

# 6) empty history and single-sample history
for samples in ([], [{"rule": 0, "entity": 0, "bucket": 0}]):
    data = mod.serialize(mod.fit(samples))
    restored = mod.deserialize(data)
    assert mod.score(restored, [{"rule": 3, "entity": 2, "bucket": 1}]) == [0]
    assert len(data) <= 2200

# 7) byte accounting at the largest public-like profile (280 history)
samples = make_workload(8305, 280, 0, 20, 40, 3, 0.5)[0]
size = len(mod.serialize(mod.fit(samples)))
assert size < 1870, size

print(f"ALL STRESS CHECKS PASSED  worst_f1={worst_f1:.4f}  worst_size={worst_size}B")
