#!/usr/bin/env python3
"""NUMS section: the stored LZMA stream vs zstd -19/-22 (size, decode speed).

usage: numsalt.py file.jtx ...   (needs the `zstandard` package)
"""
import os
import sys
import time

import zstandard as zstd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jtxread import section  # noqa: E402


def best_time(f, x, reps=5):
    best = 9.0
    for _ in range(reps):
        t = time.perf_counter()
        f(x)
        best = min(best, time.perf_counter() - t)
    return best


def main():
    for fn in sys.argv[1:]:
        raw, stored = section(fn, 'NUMS')
        res = ['%s: NUMS raw=%d stored=%d' % (os.path.basename(fn), len(raw), stored)]
        for lvl in (19, 22):
            p = zstd.ZstdCompressionParameters.from_level(lvl, window_log=26)
            c = zstd.ZstdCompressor(compression_params=p).compress(raw)
            t = best_time(zstd.ZstdDecompressor().decompress, c)
            res.append('zstd%d=%d (%.0fMB/s)' % (lvl, len(c), len(raw) / t / 1e6))
        print(' '.join(res))


if __name__ == '__main__':
    main()
