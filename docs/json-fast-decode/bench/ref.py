import sys, time, zstandard as zstd, brotli, lzma, bz2
data = open(sys.argv[1],'rb').read()
def bench(name, c, d, reps=3):
    t=time.perf_counter(); comp=c(data); ct=time.perf_counter()-t
    best=1e9
    for _ in range(reps):
        t=time.perf_counter(); out=d(comp); best=min(best,time.perf_counter()-t)
    assert out==data
    print(f"{name:28s} comp={len(comp):>9d} ratio={len(data)/len(comp):6.2f} ctime={ct:7.2f}s dtime={best:6.3f}s dMB/s={len(data)/best/1e6:8.1f}")
bench("zstd-3", lambda x: zstd.ZstdCompressor(level=3).compress(x), lambda y: zstd.ZstdDecompressor().decompress(y))
bench("zstd-19", lambda x: zstd.ZstdCompressor(level=19).compress(x), lambda y: zstd.ZstdDecompressor().decompress(y))
p=zstd.ZstdCompressionParameters.from_level(22, window_log=27, enable_ldm=True)
bench("zstd-22-ultra-long", lambda x: zstd.ZstdCompressor(compression_params=p).compress(x), lambda y: zstd.ZstdDecompressor(max_window_size=1<<27).decompress(y))
bench("brotli-11-w24", lambda x: brotli.compress(x, quality=11, lgwin=24), brotli.decompress)
bench("xz-9e", lambda x: lzma.compress(x, preset=9|lzma.PRESET_EXTREME), lzma.decompress)
f=[{"id":lzma.FILTER_LZMA2,"preset":9|lzma.PRESET_EXTREME,"lc":0,"lp":0,"pb":0,"nice_len":273}]
bench("xz-9e-lc0pb0", lambda x: lzma.compress(x, format=lzma.FORMAT_RAW, filters=f), lambda y: lzma.decompress(y, format=lzma.FORMAT_RAW, filters=f))
bench("bzip2-9", lambda x: bz2.compress(x, 9), bz2.decompress, reps=1)
