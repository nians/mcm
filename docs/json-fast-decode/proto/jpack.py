#!/usr/bin/env python3
"""Write a JTX2 container: transform (jtx2) + per-section backend choice.

usage: jpack.py in.json out.jtx [--str=doc|col|auto] [--codecs=lzma,brotli] [--split=8]

Container layout:
  'JTX2' | flags (bit0: strings in column order) | varint original_length
  then for each section in SECTION_ORDER:
    codec (0 store, 1 raw LZMA2, 2 brotli, 3 split) | [lc lp pb if codec 1]
    | varint raw_length | varint payload_length | payload
  A split payload (big NUMS sections; at most --split pieces, size growth
  at most SPLIT_BUDGET) is
    varint n | n x (codec | [lc lp pb] | varint raw | varint len | data);
    the pieces' raw bytes concatenate to the section and decode independently.
  NUMS (before the backend) holds, per numeric sequence in column order:
    layout (0 fixed-width big endian, 1 byte planes) | width | width*count bytes
  (sequence counts come from COLHDR).
"""
import lzma
import os
import sys

import brotli

sys.setrecursionlimit(100000)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jtx2  # noqa: E402

SECTION_ORDER = ['EV', 'KEYID', 'KEYDICT', 'WSF', 'WSL', 'COLHDR', 'NK', 'NS', 'NRAW', 'STR', 'NUMS']
LZMA_PROPS = [(3, 0, 2), (0, 0, 0), (1, 0, 0), (4, 0, 0), (0, 2, 2), (0, 3, 3)]
DICT_SIZE = 64 << 20
SPLIT_MIN = 256 << 10   # sections at least this large are split for parallel decoding
SPLIT_BUDGET = 0.015    # accepted size growth of a split section
SPLIT_THREADS = 4       # decoder threads assumed when estimating the critical path
SPLIT_CP_SLACK = 0.6    # accepted critical-path excess for a smaller split


def lzma_raw(b, lc, lp, pb):
    f = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": lc, "lp": lp, "pb": pb,
          "dict_size": DICT_SIZE}]
    return lzma.compress(bytes(b), format=lzma.FORMAT_RAW, filters=f)


def best_codec(b, codecs):
    """Returns (codec, props, payload)."""
    b = bytes(b)
    best = (0, b'', b)
    if len(b) < 16:
        return best
    if 'lzma' in codecs:
        for lc, lp, pb in LZMA_PROPS:
            c = lzma_raw(b, lc, lp, pb)
            if len(c) + 3 < len(best[2]) + len(best[1]):
                best = (1, bytes([lc, lp, pb]), c)
    if 'brotli' in codecs:
        c = brotli.compress(b, quality=11, lgwin=24)
        if len(c) < len(best[2]) + len(best[1]):
            best = (2, b'', c)
    return best


def plane_bytes(seq, w):
    out = bytearray()
    for i in range(w):
        sh = 8 * (w - 1 - i)
        out += bytes(((u >> sh) & 255) for u in seq)
    return out


def fixed_bytes(seq, w):
    out = bytearray()
    for u in seq:
        out += u.to_bytes(w, 'big')
    return out


def build_nums(enc, bounds=None):
    """Per numeric sequence: layout byte (0 fixed BE, 1 planes), width byte, payload.

    If bounds is a list, the end offset of every sequence is appended to it."""
    out = bytearray()
    for U, R in enc.numcols:
        for seq in (U, R):
            if not seq:
                continue
            w = max(1, (max(seq).bit_length() + 7) // 8)
            fb = fixed_bytes(seq, w)
            pb = plane_bytes(seq, w)
            if w == 1:
                lay, payload = 0, fb
            else:
                a = min(len(lzma_raw(fb, lc, lp, p)) for lc, lp, p in [(0, 0, 0), (3, 0, 2)])
                b = min(len(lzma_raw(pb, lc, lp, p)) for lc, lp, p in [(0, 0, 0), (3, 0, 2)])
                lay, payload = (0, fb) if a <= b else (1, pb)
            out.append(lay)
            out.append(w)
            out += payload
            if bounds is not None:
                bounds.append(len(out))
    return out


def code_pieces(raw, cuts, codecs):
    """Codec 3 payload: raw cut at `cuts`, every piece coded on its own.
    Returns (payload, largest piece raw size)."""
    payload = bytearray()
    edges = [0] + cuts + [len(raw)]
    jtx2.put_varint(payload, len(edges) - 1)
    for a, b in zip(edges, edges[1:]):
        codec, props, data = best_codec(raw[a:b], codecs)
        payload.append(codec)
        payload += props
        jtx2.put_varint(payload, b - a)
        jtx2.put_varint(payload, len(data))
        payload += data
    return bytes(payload), max(b - a for a, b in zip(edges, edges[1:]))


def split_codec(raw, bounds, parts, codecs, single_size, budget=SPLIT_BUDGET):
    """Codec 3: the section as independently coded pieces, so the decoder can
    decompress them in parallel. Candidates: cuts at sequence boundaries (a
    sequence larger than the target piece size gets a piece of its own), and
    equal-size cuts into 2..parts pieces. Every candidate within `budget`
    (relative size growth over the single stream) gets an estimated critical
    path on SPLIT_THREADS cores, max(largest piece, total / threads); the
    smallest candidate whose critical path is within SPLIT_CP_SLACK of the best
    one wins. Returns (codec, props, payload) or None."""
    target = len(raw) / parts
    cands = []
    cuts, last = [], 0
    for start, end in zip([0] + bounds[:-1], bounds):
        if end - start >= target and start > last:
            cuts.append(start)  # isolate a big sequence
            last = start
        if end - last >= target and end < len(raw):
            cuts.append(end)
            last = end
    if cuts:
        cands.append(cuts)
    k = 2
    while k <= parts:
        cands.append([len(raw) * i // k for i in range(1, k)])
        k *= 2
    ok = []
    for cuts in cands:
        payload, largest = code_pieces(raw, cuts, codecs)
        if len(payload) <= (1 + budget) * single_size:
            ok.append((max(largest, len(raw) / SPLIT_THREADS), len(payload), payload))
    if not ok:
        return None
    best_cp = min(c[0] for c in ok)
    pick = min((c for c in ok if c[0] <= (1 + SPLIT_CP_SLACK) * best_cp), key=lambda c: c[1])
    return 3, b'', pick[2]


def pack(data, str_order='auto', codecs=('lzma', 'brotli'), split=8):
    orders = ['doc', 'col'] if str_order == 'auto' else [str_order]
    best = None
    for order in orders:
        enc, s = jtx2.encode(data, order)
        s = dict(s)
        bounds = []
        s['NUMS'] = build_nums(enc, bounds)
        out = bytearray(b'JTX2')
        out.append(1 if order == 'col' else 0)
        jtx2.put_varint(out, len(data))
        sizes = {}
        for name in SECTION_ORDER:
            raw = s.get(name, b'')
            codec, props, payload = best_codec(raw, codecs)
            if name == 'NUMS' and split > 1 and len(raw) >= SPLIT_MIN:
                alt = split_codec(raw, bounds, split, codecs, len(payload) + len(props))
                if alt is not None:
                    codec, props, payload = alt
            out.append(codec)
            out += props
            jtx2.put_varint(out, len(raw))
            jtx2.put_varint(out, len(payload))
            out += payload
            sizes[name] = (len(raw), len(payload) + len(props) + 1, codec)
        if best is None or len(out) < len(best[0]):
            best = (bytes(out), sizes, order)
    return best


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    opts = dict(a[2:].split('=', 1) for a in sys.argv[1:] if a.startswith('--'))
    data = open(args[0], 'rb').read()
    codecs = tuple(opts.get('codecs', 'lzma,brotli').split(','))
    blob, sizes, order = pack(data, opts.get('str', 'auto'), codecs, int(opts.get('split', '8')))
    open(args[1], 'wb').write(blob)
    print(os.path.basename(args[0]), len(data), '->', len(blob), 'order=%s' % order,
          ' '.join('%s:%d>%d/%d' % (k, v[0], v[1], v[2]) for k, v in sizes.items() if v[0]))
