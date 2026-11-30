#!/usr/bin/env python3
"""Static load/store counts per array argument of a pom2k MLIR function, for
the pipeline input, old and new outputs.
usage: arg_access.py <kernel> ...   -> CSV"""
import re, sys
ROOT = "/home/mkozma/mlir_onlab"
FILES = {"input": f"{ROOT}/src/pom2k_generated_affine_loops/mlir/{{k}}.mlir",
         "old": f"{ROOT}/src/loop_fusion/pom2k/compare/old/{{k}}.mlir",
         "new": f"{ROOT}/src/loop_fusion/pom2k/compare/new/{{k}}.mlir"}

def count(path, k):
    src = open(path).read()
    m = re.search(rf"func\.func @{k}\((.*?)\)\s*(?:attributes|\{{)", src, re.S)
    args = re.findall(r"(%arg\d+): memref<[^>]*>(?: \{polygeist\.name = \"(\w+)\")?", m.group(1))
    root = {a: (n or a) for a, n in args}
    body = src[m.end():]
    end = body.find("\n  func.func ")
    body = body if end < 0 else body[:end]
    for mm in re.finditer(r"(%[\w.]+) = memref\.(?:reinterpret_cast|cast|subview|collapse_shape|expand_shape) (%[\w.]+)", body):
        if mm.group(2) in root: root[mm.group(1)] = root[mm.group(2)]
    ld, st = {}, {}
    for mm in re.finditer(r"(?:affine|memref)\.load (%[\w.]+)\[", body):
        r = root.get(mm.group(1));  ld[r] = ld.get(r, 0) + 1 if r else 0
    for mm in re.finditer(r"(?:affine|memref)\.store %[\w.#]+, (%[\w.]+)\[", body):
        r = root.get(mm.group(1));  st[r] = st.get(r, 0) + 1 if r else 0
    names = [n or a for a, n in args]
    return names, ld, st

print("kernel,array,in_ld,in_st,old_ld,old_st,new_ld,new_st")
for k in sys.argv[1:]:
    res = {v: count(p.format(k=k), k) for v, p in FILES.items()}
    for n in res["new"][0]:
        row = [k, n]
        for v in FILES:
            row += [res[v][1].get(n, 0), res[v][2].get(n, 0)]
        print(",".join(map(str, row)))
