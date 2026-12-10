#!/usr/bin/env python3
"""JSON structural transform prototype v2 (lossless, exact bytes).

Differences from v1:
  * objects used as maps (many distinct keys) collapse to a wildcard column,
    their keys go to a per-map key-string column instead of the key dictionary
  * strings either in document order (one stream) or grouped by column
  * numbers: per-column decimal exponent e (ALP-like); formats
       INT   integer
       DEC   decimal with explicit scale (NS stream)
       DECN  decimal normalised to column exponent e, trailing zeros stripped
       G17   '%.17g' print of a double = (v / 10^e) + ulp residual r
       RAW   raw text
    main value per number is zigzag(delta) or zigzag(value) (per column);
    (e, delta) are chosen with NumCostModel, an adaptive-binary cost proxy.
    The per-column integer sequences (U, R) end up in Encoder.numcols and are
    serialised / entropy coded by jpack.py (build_nums).

The container itself is written by jpack.py; see its docstring.
"""
import math
import re
import struct
import sys

STR_RE = re.compile(rb'"((?:[^"\\\x00-\x1f]|\\.)*)"', re.S)
NUM_RE = re.compile(rb'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')
WS_RE = re.compile(rb'[ \t\r\n]*')
DEC_RE = re.compile(rb'(-?)([0-9]+)(?:\.([0-9]+))?')

T_OBJ, T_ARR, T_STR, T_NUM, T_TRUE, T_FALSE, T_NULL, T_END = range(8)
K_BOF, K_LBRACE, K_RBRACE, K_LBRACK, K_RBRACK, K_COLON, K_COMMA, K_KEY, K_STR, K_NUM, K_LIT, K_EOF = range(12)
TYPE_KIND = {T_OBJ: K_LBRACE, T_ARR: K_LBRACK, T_STR: K_STR, T_NUM: K_NUM,
             T_TRUE: K_LIT, T_FALSE: K_LIT, T_NULL: K_LIT}
LIT = {T_TRUE: b'true', T_FALSE: b'false', T_NULL: b'null'}
ARR_SLOTS = 4
MAP_KEYS = 24          # an object path with more distinct keys than this is a map
NK_INT, NK_DEC, NK_DECN, NK_G17, NK_RAW = range(5)
EV_HIT, EV_END, EV_KEYID, EV_MAPKEY = 0, 1, 2, 3
POW10 = [10 ** i for i in range(23)]


def put_varint(buf, v):
    while v >= 0x80:
        buf.append((v & 0x7f) | 0x80)
        v >>= 7
    buf.append(v)


def zz(v):
    return 2 * v if v >= 0 else -2 * v - 1


def type_of(c):
    return {0x7b: T_OBJ, 0x5b: T_ARR, 0x22: T_STR, 0x74: T_TRUE, 0x66: T_FALSE, 0x6e: T_NULL}.get(c, T_NUM)


def fmt_dec(mant, scale):
    s = str(abs(mant))
    if scale:
        s = s.rjust(scale + 1, '0')
        s = s[:-scale] + '.' + s[-scale:]
    return ('-' if mant < 0 else '') + s


def fmt_decn(v, e):
    s = fmt_dec(v, e)
    if e:
        s = s.rstrip('0')
        if s.endswith('.'):
            s = s[:-1]
        if s == '-0':
            s = None  # not representable; caller falls back
    return s


def dbits(x):
    return struct.unpack('<q', struct.pack('<d', x))[0]


def bitsd(b):
    return struct.unpack('<d', struct.pack('<q', b))[0]


def g17(x):
    return '%.17g' % x


# ---------------------------------------------------------------------------
# Cost proxy: adaptive binary model (12-bit probs, shift 4) of a simple numeric
# coder. Only used to choose per-column parameters (exponent, delta mode) and
# for the num_estimate() report; the shipped backend is chosen in jpack.py.
PSHIFT = 4
LOG2 = [0.0] * 4097
for _p in range(1, 4096):
    LOG2[_p] = -math.log2(_p / 4096.0)


class NumCostModel:
    """Per-column model: bucket tree (ctx = min(prev bucket, 15)), 3 mantissa bits adaptive."""

    def __init__(self):
        self.bt = {}
        self.mt = {}
        self.prevb = 0
        self.bits = 0.0

    def _bit(self, table, key, bit):
        p = table.get(key, 2048)
        self.bits += LOG2[p] if bit else LOG2[4096 - p]
        if bit:
            p += (4096 - p) >> PSHIFT
        else:
            p -= p >> PSHIFT
        table[key] = p

    def code(self, u):
        b = u.bit_length()  # 0..64
        ctx = min(self.prevb, 15)
        node = 1
        for i in range(6, -1, -1):
            bit = (b >> i) & 1
            self._bit(self.bt, (ctx, node), bit)
            node = node * 2 + bit
        self.prevb = b
        if b >= 2:
            n = b - 1
            na = min(n, 3)
            node = 1
            for i in range(na):
                bit = (u >> (n - 1 - i)) & 1
                self._bit(self.mt, (b, node), bit)
                node = node * 2 + bit
            self.bits += n - na  # raw bits


class Col:
    __slots__ = ('last_t', 'nums', 'STR', 'NK', 'NS', 'exp', 'delta', 'U', 'R')

    def __init__(self):
        self.last_t = -1
        self.nums = []
        self.STR = bytearray()
        self.NK = bytearray()
        self.NS = bytearray()
        self.exp = 0
        self.delta = 0
        self.U = []
        self.R = []


def classify_number(text):
    """Returns (kind, payload): NK_INT int, NK_DEC (mantissa, scale) or NK_RAW text."""
    m = DEC_RE.fullmatch(text)
    if m is None:
        return NK_RAW, text
    sign, ip, fp = m.group(1), m.group(2), m.group(3)
    if fp is None:
        if len(ip) <= 18 and (ip == b'0' or ip[0:1] != b'0') and text != b'-0':
            return NK_INT, int(text)
        return NK_RAW, text
    if len(ip) + len(fp) > 18 or (len(ip) > 1 and ip[0:1] == b'0'):
        return NK_RAW, text
    mant = int(sign + ip + fp)
    if fmt_dec(mant, len(fp)).encode() != text:
        return NK_RAW, text
    return NK_DEC, (mant, len(fp))


class Encoder:
    def __init__(self, data, str_order='doc'):
        self.d = data
        self.p = 0
        self.s = {k: bytearray() for k in ('EV', 'KEYID', 'KEYDICT', 'WSF', 'WSL', 'STR', 'NRAW')}
        self.keys = {}
        self.succ = {}
        self.ws_last = {}
        self.prev_kind = K_BOF
        self.depth = 0
        self.colids = {}
        self.cols = []
        self.pend = b''
        self.str_order = str_order
        self.objkeys = {}  # P -> set of distinct keys

    def col(self, parent, slot):
        k = (parent, slot)
        c = self.colids.get(k)
        if c is None:
            c = len(self.cols)
            self.colids[k] = c
            self.cols.append(Col())
        return c

    def skip_ws(self):
        m = WS_RE.match(self.d, self.p)
        self.pend = m.group(0)
        self.p = m.end()
        return self.d[self.p] if self.p < len(self.d) else -1

    def emit_ws(self, kind):
        ctx = (self.prev_kind, kind, min(self.depth, 255))
        w = self.pend
        if self.ws_last.get(ctx, b'') == w:
            self.s['WSF'].append(0)
        else:
            self.s['WSF'].append(1)
            put_varint(self.s['WSL'], len(w))
            self.s['WSL'] += w
            self.ws_last[ctx] = w
        self.prev_kind = kind

    def put_str(self, col, raw):
        if self.str_order == 'doc':
            self.s['STR'] += raw + b'\0'
        else:
            self.cols[col].STR += raw + b'\0'

    def read_value(self, col, t):
        d = self.d
        if t == T_OBJ:
            self.p += 1
            self.prev_kind = K_LBRACE
            self.depth += 1
            self.obj(col)
        elif t == T_ARR:
            self.p += 1
            self.prev_kind = K_LBRACK
            self.depth += 1
            self.elements(col, False)
        elif t == T_STR:
            m = STR_RE.match(d, self.p)
            self.p = m.end()
            self.put_str(col, m.group(1))
            self.prev_kind = K_STR
        elif t == T_NUM:
            m = NUM_RE.match(d, self.p)
            self.p = m.end()
            kind, pl = classify_number(m.group(0))
            if kind == NK_RAW:
                self.s['NRAW'] += pl + b'\0'
            self.cols[col].nums.append((kind, pl, m.group(0)))
            self.prev_kind = K_NUM
        else:
            lit = LIT[t]
            assert d.startswith(lit, self.p)
            self.p += len(lit)
            self.prev_kind = K_LIT

    def obj(self, P):
        d = self.d
        prev = -2
        ks = self.objkeys.setdefault(P, set())
        c = self.skip_ws()
        while True:
            pred = self.succ.get((P, prev))
            if c == 0x7d:
                self.emit_ws(K_RBRACE)
                self.s['EV'].append(EV_HIT if pred == -1 else EV_END)
                self.succ[(P, prev)] = -1
                self.p += 1
                self.prev_kind = K_RBRACE
                self.depth -= 1
                return
            self.emit_ws(K_KEY)
            m = STR_RE.match(d, self.p)
            key = m.group(1)
            self.p = m.end()
            self.prev_kind = K_KEY
            kid = self.keys.get(key)
            is_map = len(ks) > MAP_KEYS
            if kid is None and is_map:
                # map key: goes to the map's key column, not to the dictionary
                self.s['EV'].append(EV_MAPKEY)
                self.put_str(self.col(P, ('mapkey',)), key)
                slot = ('k', '*')
                actual = -3
            else:
                if kid is None:
                    kid = len(self.keys)
                    self.keys[key] = kid
                    new = True
                else:
                    new = False
                actual = kid
                if pred == kid:
                    self.s['EV'].append(EV_HIT)
                else:
                    self.s['EV'].append(EV_KEYID)
                    put_varint(self.s['KEYID'], kid)
                    if new:
                        self.s['KEYDICT'] += key + b'\0'
                if len(ks) <= MAP_KEYS:
                    ks.add(kid)
                slot = ('k', kid) if (kid in ks) else ('k', '*')
            self.succ[(P, prev)] = actual
            c = self.skip_ws()
            assert c == 0x3a
            self.emit_ws(K_COLON)
            self.p += 1
            c = self.skip_ws()
            t = type_of(c)
            self.emit_ws(TYPE_KIND[t])
            col = self.col(P, slot)
            cd = self.cols[col]
            if t == cd.last_t:
                self.s['EV'].append(0)
            else:
                self.s['EV'].append(1 + t)
                cd.last_t = t
            self.read_value(col, t)
            prev = actual
            c = self.skip_ws()
            if c == 0x2c:
                self.emit_ws(K_COMMA)
                self.p += 1
                c = self.skip_ws()

    def elements(self, P, root):
        idx = 0
        c = self.skip_ws()
        while True:
            end = (c == -1) if root else (c == 0x5d)
            if end:
                self.emit_ws(K_EOF if root else K_RBRACK)
                actual = T_END
            else:
                actual = type_of(c)
                self.emit_ws(TYPE_KIND[actual])
            col = self.col(P, ('a', min(idx, ARR_SLOTS)))
            cd = self.cols[col]
            if actual == cd.last_t:
                self.s['EV'].append(0)
            elif actual == T_END:
                self.s['EV'].append(1)
            else:
                self.s['EV'].append(2 + actual)
            cd.last_t = actual
            if end:
                if not root:
                    self.p += 1
                    self.prev_kind = K_RBRACK
                    self.depth -= 1
                return
            self.read_value(col, actual)
            idx += 1
            c = self.skip_ws()
            if not root and c == 0x2c:
                self.emit_ws(K_COMMA)
                self.p += 1
                c = self.skip_ws()

    # ----- numbers -------------------------------------------------------
    def plan_column(self, cd):
        """Choose exponent e and delta mode; fill NK, NS, U, R."""
        nums = cd.nums
        decs = [pl for k, pl, _ in nums if k == NK_DEC]
        cands = {0}
        for mant, sc in decs:
            cands.add(sc)
        cands = sorted(c for c in cands if c <= 18)
        if decs:
            cands = sorted(set(cands) | set(range(max(0, max(cands) - 2), min(18, max(cands) + 1))))
            # G17-like columns: also try coarse grids
            cands = sorted(set(cands) | {4, 5, 6, 7, 8, 9})
        best = None
        sample = nums if len(nums) <= 4000 else nums[:4000]
        for e in cands:
            for delta in (0, 1):
                r = self.encode_column(sample, e, delta, dry=True)
                if best is None or r[0] < best[0]:
                    best = (r[0], e, delta)
        _, e, delta = best
        cd.exp = e
        cd.delta = delta
        _, cd.NK, cd.NS, cd.U, cd.R = self.encode_column(nums, e, delta, dry=False)

    def encode_column(self, nums, e, delta, dry):
        NK = bytearray()
        NS = bytearray()
        U = []
        R = []
        prev = 0
        mu = NumCostModel()
        mr = NumCostModel()
        extra = 0.0
        for kind, pl, text in nums:
            if kind == NK_RAW:
                NK.append(NK_RAW)
                extra += 8 * (len(text) + 1) * 0.5
                continue
            if kind == NK_INT:
                k, v, s, r = NK_INT, pl, None, None
            else:
                mant, sc = pl
                k = None
                if sc <= e and e <= 18 and len(str(abs(mant))) + (e - sc) <= 18:
                    v = mant * POW10[e - sc]
                    if fmt_decn(v, e) == text.decode():
                        k, s, r = NK_DECN, None, None
                if k is None and len(str(abs(mant))) >= 15 and e <= 22:
                    x = float(text)
                    if g17(x) == text.decode():
                        v = round(x * POW10[e]) if abs(x) * POW10[e] < 2 ** 62 else None
                        if v is not None and abs(v) < 2 ** 53:
                            base = v / POW10[e]
                            r = dbits(x) - dbits(base)
                            if g17(bitsd(dbits(base) + r)) == text.decode():
                                k, s = NK_G17, None
                if k is None:
                    k, v, s, r = NK_DEC, mant, sc, None
            NK.append(k)
            if s is not None:
                NS.append(s)
                extra += 1.0
            u = zz(v - prev) if delta else zz(v)
            prev = v
            U.append(u)
            mu.code(u)
            if r is not None:
                R.append(zz(r))
                mr.code(zz(r))
        cost = mu.bits + mr.bits + extra + len(set(NK)) * 4
        return (cost / 8, NK, NS, U, R)

    def run(self):
        root = self.col(-1, ('root',))
        self.elements(root, True)
        assert self.p == len(self.d)
        hdr = bytearray()
        put_varint(hdr, len(self.cols))
        NK = bytearray()
        NS = bytearray()
        STRC = bytearray()
        numcols = []
        est = 0.0
        for cd in self.cols:
            if cd.nums:
                self.plan_column(cd)
            hdr.append(cd.exp)
            hdr.append(cd.delta)
            put_varint(hdr, len(cd.STR))
            put_varint(hdr, len(cd.NK))
            put_varint(hdr, len(cd.NS))
            put_varint(hdr, len(cd.U))
            put_varint(hdr, len(cd.R))
            NK += cd.NK
            NS += cd.NS
            STRC += cd.STR
            if cd.U:
                numcols.append((cd.U, cd.R))
        if self.str_order != 'doc':
            self.s['STR'] = STRC
        self.s['COLHDR'] = hdr
        self.s['NK'] = NK
        self.s['NS'] = NS
        self.numcols = numcols
        return self.s

    def num_estimate(self):
        tot = 0.0
        for U, R in self.numcols:
            mu = NumCostModel()
            for u in U:
                mu.code(u)
            mr = NumCostModel()
            for r in R:
                mr.code(r)
            tot += (mu.bits + mr.bits) / 8
        return tot

    def write_nums(self, path):
        """Debug dump of the numeric sequences: per column nU, nR, U[], R[] (uint64 LE)."""
        with open(path, 'wb') as f:
            f.write(struct.pack('<I', len(self.numcols)))
            for U, R in self.numcols:
                f.write(struct.pack('<II', len(U), len(R)))
                f.write(struct.pack('<%dQ' % len(U), *U))
                f.write(struct.pack('<%dQ' % len(R), *R))


SECTIONS = ['EV', 'KEYID', 'KEYDICT', 'WSF', 'WSL', 'COLHDR', 'NK', 'NS', 'NRAW', 'STR']


def encode(data, str_order='doc'):
    e = Encoder(data, str_order)
    s = e.run()
    return e, s


if __name__ == '__main__':
    sys.setrecursionlimit(100000)
    for fn in sys.argv[1:]:
        data = open(fn, 'rb').read()
        e, s = encode(data)
        print(fn, {k: len(v) for k, v in s.items()}, 'num_est=%.0f' % e.num_estimate())
