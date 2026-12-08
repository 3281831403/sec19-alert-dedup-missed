"""Alert deduplicator over rule/entity/bucket keys.

The ground-truth definition of a duplicate is an alert whose
``(rule, entity, bucket)`` triple already appeared in the fitted history, so the
model remembers *every* distinct triple rather than a fixed-size prefix.  To
stay inside the serialized byte budget, triples are stored losslessly with
bit-packing: the header records each field's observed maximum (LEB128 varints,
so the format adapts to any rule/entity/bucket range), and each triple is packed
with exactly as many bits as its field width requires.  Membership is therefore
exact -- no hashing collisions, no eviction -- and fitting is independent of the
order the samples arrive in.
"""

_MAGIC = b"AD2"
_FIELDS = ("rule", "entity", "bucket")


def _uvarint_encode(value):
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _uvarint_decode(data, pos):
    value = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, pos
        shift += 7


def _triple(alert):
    return tuple(int(alert[name]) for name in _FIELDS)


def fit(samples):
    triples = set()
    max_rule = max_entity = max_bucket = 0
    for alert in samples:
        rule, entity, bucket = _triple(alert)
        triples.add((rule, entity, bucket))
        if rule > max_rule:
            max_rule = rule
        if entity > max_entity:
            max_entity = entity
        if bucket > max_bucket:
            max_bucket = bucket
    return {
        "triples": sorted(triples),
        "max": (max_rule, max_entity, max_bucket),
    }


def _widths(maxima):
    return tuple(maximum.bit_length() for maximum in maxima)


def _pack(triples, widths):
    packed = 0
    for triple in triples:
        word = 0
        for value, width in zip(triple, widths):
            word = (word << width) | value
        packed = (packed << sum(widths)) | word
    total_bits = sum(widths) * len(triples)
    if total_bits == 0:
        return b""
    return packed.to_bytes((total_bits + 7) // 8, "big")


def _unpack(data, count, widths):
    field_total = sum(widths)
    packed = int.from_bytes(data, "big") if data else 0
    triples = []
    mask_cache = [(1 << width) - 1 for width in widths]
    for _ in range(count):
        triple = [0, 0, 0]
        for index in range(2, -1, -1):
            width = widths[index]
            triple[index] = packed & mask_cache[index] if width else 0
            packed >>= width
        triples.append(tuple(triple))
    return triples


def serialize(model):
    triples = model["triples"]
    maxima = model["max"]
    header = _MAGIC + _uvarint_encode(len(triples))
    header += b"".join(_uvarint_encode(maximum) for maximum in maxima)
    return header + _pack(triples, _widths(maxima))


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported alert dedup artifact")
    pos = len(_MAGIC)
    count, pos = _uvarint_decode(data, pos)
    maxima = []
    for _ in _FIELDS:
        maximum, pos = _uvarint_decode(data, pos)
        maxima.append(maximum)
    triples = _unpack(data[pos:], count, _widths(maxima))
    return {"triples": triples, "max": tuple(maxima)}


def score(model, queries):
    known = set(map(tuple, model["triples"]))
    return [1 if _triple(alert) in known else 0 for alert in queries]
