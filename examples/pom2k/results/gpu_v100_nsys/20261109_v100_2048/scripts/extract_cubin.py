#!/usr/bin/env python3
"""Extract the cubins embedded in gpu.binary ops of a *-nvvm.mlir file.
usage: extract_cubin.py <nvvm.mlir> <out dir>"""
import re, sys, os
src = open(sys.argv[1], encoding="utf-8").read()
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
for m in re.finditer(r"gpu\.binary @(\w+)\s+\[#gpu\.object<#nvvm\.target<[^>]*>,(?: properties = \{[^}]*\},)? \"", src):
    name, i = m.group(1), m.end()
    buf = bytearray()
    while True:
        c = src[i]
        if c == '"': break
        if c == '\\':
            n = src[i+1]
            if n in '\\"': buf.append(ord(n)); i += 2; continue
            if n == 'n': buf.append(10); i += 2; continue
            if n == 't': buf.append(9); i += 2; continue
            buf.append(int(src[i+1:i+3], 16)); i += 3; continue
        buf += c.encode('utf-8'); i += 1
    open(os.path.join(out, name + ".fatbin"), "wb").write(buf)
    print(name, len(buf))
