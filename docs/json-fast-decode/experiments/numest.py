#!/usr/bin/env python3
"""NUMS sequences: LZMA on fixed-width big endian vs entropy estimates of
simple dedicated coders (static order-0 per byte position, adaptive order-0,
adaptive order-1 with context (byte position, previous byte)).

usage: numest.py file.json ...
"""
import os
import sys, math, collections, lzma, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'proto'))
import jtx2
def adaptive_cost(syms_ctx):
    # adaptive frequency model per context (KT-like, inc 1, alphabet 256 -> init 0.4 each)
    cnt=collections.defaultdict(lambda: [0, 0.0]); tab={}
    bits=0.0
    for ctx,s in syms_ctx:
        d=tab.get(ctx)
        if d is None: d=tab[ctx]={}; cnt[ctx]=[0,0]
        tot=cnt[ctx][0]; c=d.get(s,0)
        p=(c+0.02)/(tot+0.02*256)
        bits-=math.log2(p); d[s]=c+1; cnt[ctx][0]=tot+1
    return bits/8
def static_o0(groups):
    tot=0; hdr=0
    for g in groups.values():
        h=collections.Counter(g); n=len(g)
        tot+=-sum(v*math.log2(v/n) for v in h.values())/8
        hdr+=len(h)*1.5+2
    return tot+hdr
for fn in sys.argv[1:]:
    data=open(fn,'rb').read()
    t=time.time(); enc,_=jtx2.encode(data,'doc')
    a1=a0=s0=lz=0
    for U,R in enc.numcols:
        for seq in (U,R):
            if not seq: continue
            w=max(1,(max(seq).bit_length()+7)//8)
            bs=[[(v>>(8*(w-1-j)))&255 for j in range(w)] for v in seq]
            o1=[];o0=[];groups=collections.defaultdict(list)
            prev=[0]*w
            for b in bs:
                for j in range(w):
                    o0.append((j,b[j])); groups[j].append(b[j])
                    ctx=(j, b[j-1] if j>0 else prev[0])
                    o1.append((ctx,b[j]))
                prev=b
            a0+=adaptive_cost(o0); a1+=adaptive_cost(o1); s0+=static_o0(groups)
            fb=b''.join(v.to_bytes(w,'big') for v in seq)
            lz+=min(len(lzma.compress(fb,format=lzma.FORMAT_RAW,filters=[{"id":lzma.FILTER_LZMA2,"preset":9|lzma.PRESET_EXTREME,"lc":lc,"lp":lp,"pb":pb,"dict_size":1<<26}])) for lc,lp,pb in [(0,0,0),(3,0,2)])
    print(f"{fn.split('/')[-1]} encode={time.time()-t:.0f}s NUMS: lzma_fixedBE={lz} static_o0_per_bytepos={s0:.0f} adaptive_o0={a0:.0f} adaptive_o1(pos,prevbyte)={a1:.0f}")
