#!/usr/bin/env python3
"""NUMS split per numeric sequence: size growth and the 4-core critical path
of decoding the pieces in parallel (greedy schedule of measured LZMA times).

usage: splitnums.py file.json ...
"""
import os
import sys, time, lzma
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'proto'))
import jtx2, jpack
for fn in sys.argv[1:]:
    data=open(fn,'rb').read()
    enc,_=jtx2.encode(data,'doc')
    whole=jpack.build_nums(enc)
    def best(b):
        r=None
        for lc,lp,pb in [(0,0,0),(3,0,2),(1,0,0),(4,0,0),(0,2,2),(0,3,3)]:
            c=jpack.lzma_raw(b,lc,lp,pb)
            if r is None or len(c)<len(r[0]): r=(c,(lc,lp,pb))
        return r
    def tdec(c,props):
        f=[{"id":lzma.FILTER_LZMA2,"dict_size":64<<20,"lc":props[0],"lp":props[1],"pb":props[2]}]
        t=9
        for _ in range(5):
            t0=time.perf_counter(); lzma.decompress(c,format=lzma.FORMAT_RAW,filters=f); t=min(t,time.perf_counter()-t0)
        return t
    cw,pw=best(whole); tw=tdec(cw,pw)
    parts=[]
    for U,R in enc.numcols:
        for seq in (U,R):
            if not seq: continue
            class E: pass
            e=E(); e.numcols=[(seq,[])]
            parts.append(jpack.build_nums(e))
    sizes=[];times=[]
    for p in parts:
        c,pr=best(p); sizes.append(len(c)+4); times.append(tdec(c,pr))
    times.sort(reverse=True)
    # greedy schedule on 4 cores
    cores=[0.0]*4
    for t in times: cores[cores.index(min(cores))]+=t
    print(f"{fn.split('/')[-1]}: whole={len(cw)} dec={tw*1000:.1f}ms | split into {len(parts)} seqs: size={sum(sizes)} ({100*(sum(sizes)/len(cw)-1):+.2f}%) sum_dec={sum(times)*1000:.1f}ms critical_path_4cores={max(cores)*1000:.1f}ms largest={times[0]*1000:.1f}ms")
