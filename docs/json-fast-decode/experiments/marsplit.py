#!/usr/bin/env python3
"""NUMS section cut into 2/4/8 equal pieces, each LZMA coded on its own:
size growth vs one stream and the longest piece decode time (critical path).

usage: marsplit.py file.jtx   (e.g. marine_ik.jtx)
"""
import os
import lzma, time, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jtxread import section  # noqa: E402
raw, cur = section(sys.argv[1], 'NUMS')  # e.g. marine_ik.jtx
print('NUMS raw', len(raw), 'current', cur)
def best_lzma(b):
    r=None
    for lc,lp,pb in [(3,0,2),(0,0,0),(1,0,0),(4,0,0),(0,2,2),(0,3,3)]:
        c=lzma.compress(b,format=lzma.FORMAT_RAW,filters=[{"id":lzma.FILTER_LZMA2,"preset":9|lzma.PRESET_EXTREME,"lc":lc,"lp":lp,"pb":pb,"dict_size":64<<20}])
        if r is None or len(c)<len(r[0]): r=(c,(lc,lp,pb))
    return r
def tl(c,pr):
    f=[{"id":lzma.FILTER_LZMA2,"dict_size":64<<20,"lc":pr[0],"lp":pr[1],"pb":pr[2]}]
    t=9
    for _ in range(5):
        t0=time.perf_counter(); lzma.decompress(c,format=lzma.FORMAT_RAW,filters=f); t=min(t,time.perf_counter()-t0)
    return t
c,pr=best_lzma(raw); print(f"single lzma {len(c)} dec {tl(c,pr)*1000:.1f}ms")
for k in (2,4,8):
    n=len(raw); cuts=[n*i//k for i in range(k+1)]
    sz=0; ts=[]
    for i in range(k):
        piece=raw[cuts[i]:cuts[i+1]]; c,pr=best_lzma(piece); sz+=len(c)+6; ts.append(tl(c,pr))
    print(f"split {k} equal: size {sz} ({100*(sz/cur-1):+.2f}%) max piece dec {max(ts)*1000:.1f}ms sum {sum(ts)*1000:.1f}ms")
