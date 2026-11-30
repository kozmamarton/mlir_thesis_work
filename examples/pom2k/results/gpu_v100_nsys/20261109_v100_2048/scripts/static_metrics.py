#!/usr/bin/env python3
"""Static per-GPU-function metrics (regs, local mem, SASS global ld/st) for the
old/new MLIR variants and the CUDA reference of pom2k kernels.
usage: static_metrics.py <work dir> <kernel> [<kernel> ...]   -> CSV on stdout"""
import os, re, subprocess, sys
ROOT = "/home/mkozma/mlir_onlab"
CUDA = "/home/shared/software/cuda/12.3/bin"
TOOLS = os.path.dirname(os.path.abspath(__file__))
work = sys.argv[1]

def kdir(k):
    name = k[len("ext_"):-1]
    for d in (f"pom2k_{name}", f"pom2k_ext_{name}"):
        p = os.path.join(ROOT, "examples/pom2k", d)
        if os.path.isdir(p): return p
    raise SystemExit(f"no dir for {k}")

def sass_stats(binfile):
    res = subprocess.run([f"{CUDA}/cuobjdump", "-res-usage", binfile], capture_output=True, text=True).stdout
    regs = {}
    for m in re.finditer(r"Function (\S+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", res):
        regs[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(5)))
    sass = subprocess.run([f"{CUDA}/cuobjdump", "-sass", binfile], capture_output=True, text=True).stdout
    stats, cur = {}, None
    for line in sass.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1); stats[cur] = dict(ldg=0, stg=0, ldl=0, stl=0, inst=0, fp=0); continue
        if cur and re.search(r"/\*[0-9a-f]{4}\*/", line):
            op = re.search(r"\*/\s+(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)", line)
            if not op: continue
            op = op.group(1); s = stats[cur]; s["inst"] += 1
            base = op.split(".")[0]
            if base == "LDG": s["ldg"] += 1
            elif base == "STG": s["stg"] += 1
            elif base == "LDL": s["ldl"] += 1
            elif base == "STL": s["stl"] += 1
            elif base in ("FADD", "FMUL", "FFMA", "MUFU", "FSETP", "FMNMX"): s["fp"] += 1
    return regs, stats

print("kernel,variant,function,regs,stack,local,ldg,stg,ldl,stl,fp_inst,sass_inst")
for k in sys.argv[2:]:
    out = os.path.join(work, k); os.makedirs(out, exist_ok=True)
    bins = []
    for v in ("old", "new"):
        d = os.path.join(out, v)
        subprocess.run([sys.executable, "-I", f"{TOOLS}/extract_cubin.py",
                        f"{ROOT}/artifacts/mlir/pom2k/gpu_v100/{v}/{k}-nvvm.mlir", d],
                       check=True, capture_output=True)
        bins += [(v, os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".fatbin")]
    cub = os.path.join(out, "cuda_ref.cubin")
    subprocess.run([f"{CUDA}/nvcc", "-std=c++17", "-O3", "-arch=sm_70", "-cubin", "--fmad=false",
                    "-prec-sqrt=false", "-prec-div=true", "-ftz=false", f"-I{ROOT}/examples/pom2k/lib",
                    os.path.join(kdir(k), "cuda_ref.cu"), "-o", cub], check=True)
    bins.append(("cuda", cub))
    for v, b in bins:
        regs, stats = sass_stats(b)
        mod = os.path.basename(b).rsplit(".", 1)[0] if v != "cuda" else None
        for fn, s in stats.items():
            r = regs.get(fn, (0, 0, 0))
            if mod: fn = mod
            else:
                m = re.search(r"_cu_[0-9a-f]{8}(\d+)", fn)
                fn = fn[m.end():m.end() + int(m.group(1))] if m else fn
            print(f"{k},{v},{fn},{r[0]},{r[1]},{r[2]},{s['ldg']},{s['stg']},{s['ldl']},{s['stl']},{s['fp']},{s['inst']}")
