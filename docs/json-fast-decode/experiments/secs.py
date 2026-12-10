#!/usr/bin/env python3
"""Per-section sizes of JTX2 files.

usage: secs.py file.jtx ...
prints: name original_len file_len SECTION:raw>stored(codec) ...
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jtxread import CODEC_NAME, original_length, sections  # noqa: E402

for fn in sys.argv[1:]:
    parts = ['%s:%d>%d(%s)' % (nm, raw, stored, CODEC_NAME[c]) for nm, c, _, raw, stored, _ in sections(fn)]
    print(os.path.basename(fn), original_length(fn), os.path.getsize(fn), ' '.join(parts))
