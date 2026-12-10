"""Minimal JTX2 container reader shared by the experiment scripts."""
import lzma

import brotli

NAMES = "EV KEYID KEYDICT WSF WSL COLHDR NK NS NRAW STR NUMS".split()
CODEC_NAME = {0: 'store', 1: 'lzma', 2: 'brotli', 3: 'split'}


def varint(b, p):
    r = s = 0
    while True:
        c = b[p]
        p += 1
        r |= (c & 127) << s
        s += 7
        if c < 128:
            return r, p


def _decode(codec, props, data):
    if codec == 0:
        return bytes(data)
    if codec == 1:
        f = [{"id": lzma.FILTER_LZMA2, "dict_size": 64 << 20, "lc": props[0], "lp": props[1], "pb": props[2]}]
        return lzma.decompress(data, format=lzma.FORMAT_RAW, filters=f)
    if codec == 2:
        return brotli.decompress(data)
    if codec == 3:
        n, q = varint(data, 0)
        out = bytearray()
        for _ in range(n):
            c = data[q]
            q += 1
            pr = data[q:q + 3] if c == 1 else b''
            q += len(pr)
            _, q = varint(data, q)
            ln, q = varint(data, q)
            out += _decode(c, pr, data[q:q + ln])
            q += ln
        return bytes(out)
    raise ValueError('codec %d' % codec)


def sections(path):
    """Yields (name, codec, props, raw_len, stored_len, payload) for every section."""
    b = open(path, 'rb').read()
    assert b[:4] == b'JTX2', 'not a JTX2 file'
    p = 5
    _, p = varint(b, p)
    for name in NAMES:
        codec = b[p]
        p += 1
        props = b[p:p + 3] if codec == 1 else b''
        p += len(props)
        raw, p = varint(b, p)
        ln, p = varint(b, p)
        yield name, codec, props, raw, ln + 1 + len(props), b[p:p + ln]
        p += ln
    assert p == len(b), 'trailing bytes'


def original_length(path):
    b = open(path, 'rb').read()
    return varint(b, 5)[0]


def section(path, name):
    """Returns (decoded bytes, stored size) of one section."""
    for nm, codec, props, raw, stored, payload in sections(path):
        if nm == name:
            out = _decode(codec, props, payload)
            assert len(out) == raw
            return out, stored
    raise KeyError(name)
