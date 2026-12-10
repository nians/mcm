#!/usr/bin/env python3
"""G17 numbers: order-0 entropy of the ulp residual r vs a decimal residual d
(17-digit integer minus the grid value), for column exponents 5..7.

usage: g17dec.py file.json   (e.g. canada.json)
"""
import re, struct, math, collections, sys
d=open(sys.argv[1],'rb').read()  # e.g. canada.json
nums=re.findall(rb'-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', d)
def dbits(x): return struct.unpack('<q', struct.pack('<d', x))[0]
def zz(v): return 2*v if v>=0 else -2*v-1
def H(xs):
    c=collections.Counter(xs); n=len(xs); return -sum(v*math.log2(v/n) for v in c.values())/8
print("total numbers", len(nums), "examples", [t.decode() for t in nums[:4]])
for e in (5,6,7):
    R=[];D=[];bad=0;g=0
    for t in nums:
        s=t.decode()
        if 'e' in s or 'E' in s or '.' not in s: continue
        ip,fp=s.lstrip('-').split('.')
        if len((ip+fp).lstrip('0'))<15: continue
        x=float(s)
        if '%.17g'%x!=s: continue
        g+=1
        v=round(x*10**e); r=dbits(x)-dbits(v/10**e)
        f=len(fp)
        if f<e: bad+=1; continue
        Dv=int(('-' if s[0]=='-' else '')+ip+fp)
        dd=Dv - v*10**(f-e)
        R.append(zz(r)); D.append(zz(dd))
    print(f"e={e}: g17={g} skipped={bad} H0(ulp residual r)={H(R):.0f}B H0(decimal residual d)={H(D):.0f}B max|r|={max(R)//2} max|d|={max(D)//2}")
