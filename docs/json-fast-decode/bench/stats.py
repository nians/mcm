import json, sys, re, collections
tokre = re.compile(rb'"(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[{}\[\]:,]|\s+')
for fn in sys.argv[1:]:
    d = open(fn,'rb').read()
    cat = collections.Counter()
    pos = 0; prev_nonws=None
    stack=[]
    for m in tokre.finditer(d):
        t = m.group(0)
        if t[0:1]==b'"':
            # key if followed by ':'
            j = m.end()
            while j < len(d) and d[j] in b' \t\r\n': j+=1
            cat['key' if j<len(d) and d[j:j+1]==b':' else 'str'] += len(t)
        elif t[0:1] in b'-0123456789': cat['num']+=len(t)
        elif t in (b'true',b'false',b'null'): cat['lit']+=len(t)
        elif t.isspace(): cat['ws']+=len(t)
        else: cat['punct']+=len(t)
    tot=sum(cat.values())
    print(f"{fn.split('/')[-1]:20s} {len(d):>9d} " + " ".join(f"{k}={100*v/len(d):5.1f}%" for k,v in sorted(cat.items())) + f" covered={100*tot/len(d):.1f}%")
