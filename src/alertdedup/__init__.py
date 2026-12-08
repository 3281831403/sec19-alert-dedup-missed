"""Alert deduplicator over rule and entity keys (initial build).

The model remembers the keys of the first thirty two alerts it sees and calls a
later alert a duplicate when its key is remembered.  A small alert stream fits
the memory completely.
"""

import hashlib
import struct

_MAGIC = b"AD1"
_CAPACITY = 32
_DIGEST = 6


def _key(alert):
    body = struct.pack(">HHH", int(alert["rule"]), int(alert["entity"]), int(alert["bucket"]))
    return hashlib.blake2b(body, digest_size=_DIGEST).digest()


def fit(samples):
    keys = []
    seen = set()
    for alert in samples:
        key = _key(alert)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        if len(keys) >= _CAPACITY:
            break
    return {"keys": keys}


def score(model, queries):
    keys = set(model["keys"])
    out = []
    for alert in queries:
        out.append(1 if _key(alert) in keys else 0)
    return out


def serialize(model):
    keys = model["keys"]
    return _MAGIC + struct.pack(">H", len(keys)) + b"".join(keys)


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported alert dedup artifact")
    count = struct.unpack(">H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    start = len(_MAGIC) + 2
    keys = [data[start + index * _DIGEST:start + (index + 1) * _DIGEST] for index in range(count)]
    return {"keys": keys}