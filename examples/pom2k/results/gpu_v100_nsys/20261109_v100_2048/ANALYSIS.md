# pom2k kernels on a V100: MLIR ("new") vs. native CUDA

**Question:** which MLIR kernels are faster and which are slower than the hand-written CUDA reference, and why?
For each one we look at memory traffic (which arrays are read/written how many times, what could be eliminated),
register usage, and time spent on the host.

## 1. Setup

| | |
|---|---|
| GPU | Tesla V100-PCIE-16GB (sm_70, ~900 GB/s theoretical HBM2 bandwidth) |
| Problem size | 2048 × 2048 × 20 (one 3D float array ≈ 335 MB, one 2D array ≈ 16.8 MB) |
| Measurement | `run_all_benchmarks.sh --target gpu_v100 --samples 30 --skip-apply`, median host wall-clock time per call |
| Profiling | nsys (10 samples) → kernel times, launches, registers; SASS analysis (`cuobjdump`) → LDG/STG instructions |
| Correctness | all 31 kernels **PASS**; every output array is bit-identical across old / new / CUDA |

**Variants:**
- **old** = the pipeline without the non-conservative fusion pass;
- **new** = all custom passes (`reinterpret-flat-array-access`, `affine-loop-fusion-non-conservative`,
  `affine-scalrep-distinct-roots`, `scf-sink-into-nested-parallel`, `scf-offload-host-loops`,
  `scf-gpu-coalesced-tiling`);
- **cuda** = a 1:1 translation of the C source: every loop nest is its own kernel, no fusion, no `__restrict__`.

> Note: the `compare/new` files were generated with the fusion pass. In `apply_loop_fusion_pom2k.sh` that pass is
> currently commented out, so regenerating now would make new identical to old. The benchmark therefore runs on the
> committed files (verified: re-enabling the pass reproduces 33/33 files bit-for-bit).

**Ranking:** `speedup = cuda_ms / new_ms` (> 1 means MLIR is faster). `ext_etf_update_` is left out.
With the harness's selector values neither variant launches a kernel (nsys: 0 launches), so its 0.02 ms is pure call overhead.

## 2. Results at a glance

| | kernel | old ms | new ms | cuda ms | **new vs cuda** | GPU kernel time new / cuda (ms) | launches new / cuda |
|---|---|---:|---:|---:|---:|---:|---:|
| 🟢 1 | uaf | 0.507 | 0.386 | 0.477 | **1.24×** | 0.363 / 0.468 | 1 / 2 |
| 🟢 2 | vaf | 0.501 | 0.385 | 0.476 | **1.24×** | 0.364 / 0.468 | 1 / 2 |
| 🟢 3 | advq | 10.54 | 9.28 | 10.74 | **1.16×** | 9.31 / 10.75 | 2 / 3 |
| 🟢 4 | updeta_t_s | 4.03 | 4.03 | 4.22 | **1.05×** | 4.01 / 4.19 | 1 / 1 |
| 🟢 5 | update_turbulane | 4.03 | 4.03 | 4.22 | **1.05×** | 4.01 / 4.21 | 1 / 1 |
| 🔴 1 | bcond_1 | 0.112 | 0.112 | 0.077 | **0.69×** | 0.068 / 0.067 | 3 / 3 |
| 🔴 2 | bcond_2 | 0.205 | 0.202 | 0.152 | **0.75×** | 0.136 / 0.136 | 3 / 3 |
| 🔴 3 | aam | 2.50 | 2.52 | 1.96 | **0.78×** | 2.50 / 1.96 | 1 / 1 |
| 🔴 4 | dens | 2.23 | 2.23 | 1.91 | **0.86×** | 2.19 / 1.89 | 1 / 1 |
| 🔴 5 | apply_filter | 0.816 | 0.819 | 0.728 | **0.89×** | 0.626 / 0.630 | 4 / 4 |

(advu ties for 5th place at 1.045×; covered briefly in section 5.3.)

**The results come down to three causes:**

1. **Less memory traffic → faster.**
   - Fusion: uaf, vaf, advq. Here the gain comes from the custom passes; old ≈ CUDA.
   - Elimination of redundant loads/stores: updeta_t_s, update_turbulane. This is already in the base MLIR pipeline
     (old = new), because it treats different memref arguments as non-aliasing, while the CUDA reference, lacking
     `__restrict__`, has to assume they may alias.
2. **Per-call host overhead → slower for small kernels** (bcond_1, bcond_2, apply_filter).
   - Time spent on the GPU is **identical**; the whole difference arises on the host.
   - The MLIR runtime wraps **every single launch** in `StreamCreate → Launch → StreamSynchronize → StreamDestroy`.
   - The CUDA reference launches asynchronously and synchronizes once.
3. **More expensive address computation → slower for compute-heavy kernels** (aam, dens).
   - Same number of memory instructions.
   - MLIR uses 64-bit `index` arithmetic, dynamic strides, and a separate address register per access.
   - This means many more integer instructions and more registers.

**None of the five slowest kernels is made worse by the custom passes** (old ≈ new for every one of them).
These are weaknesses of the lowering and the runtime, not of the fusion.

---

## 3. Top 5 – where MLIR is faster

### 3.1 uaf and vaf (1.24×)
*Steps the external-mode (2D) velocity (ua/va) forward: one large stencil expression followed by a normalization step.*

**What happens?** The C code has two consecutive 2D loops. The first computes `uaf`; the second reads it back at the
same point and overwrites it.
- The CUDA reference runs this 1:1 as two kernels.
- In the new variant, fusion produces a single kernel, so the intermediate value of `uaf` **stays in a register**.
- In addition, `aru`, `elb` and `elf`, which both loops read, only need to be loaded once.

**Array traffic (2D array passes):**

| | reads | writes | total |
|---|---:|---:|---:|
| CUDA (2 kernels) | 20 | 2 | **22** |
| new (1 kernel) | 16 | 1 | **17** (−23 %) |

- **Eliminated:** one write + one read-back of `uaf` (resp. `vaf`), and the second read of `aru`, `elb`, `elf`.
- **Remaining:** only genuine inputs and one output are left; no further array can be eliminated.

**Why does this make it faster?** Both variants run at the bandwidth ceiling:
- new: 285 MB / 0.363 ms ≈ **786 GB/s**;
- CUDA: 369 MB / 0.468 ms ≈ **789 GB/s**.

So kernel time is exactly proportional to the bytes moved: −23 % bytes → −22 % time.
There is also one fewer launch, but that is secondary here.

**Registers / instructions:**
- The fused kernel uses 32 registers (CUDA: 32 + 24, resp. 40 + 22), no spills, 100 % occupancy.
- At SASS level: new 27 LDG + 1 STG; CUDA 33 LDG + 2 STG.

### 3.2 advq (1.16×)
*Advection of the turbulence quantities (q2, q2l): horizontal flux, diffusion, then vertical advection and time stepping.*

**What happens?** There are three loop nests:
1. `xflux`/`yflux` = advective flux;
2. the same arrays `-=` diffusion, then `*=` scaling;
3. `qf` from the divergence of the fluxes.

Nests 1 and 2 depend on each other point-wise, so the fusion pass merged them. Nest 3, however, reads
`xflux(i+1)` and `yflux(j+1)` (a neighbouring point), so fusing it is not trivial.

**Array traffic (3D array passes):**

| | kernel 1 | kernel 2 | kernel 3 | total |
|---|---|---|---|---:|
| CUDA | 3 reads + 2 writes | 4 reads + 2 writes (RMW) | 5 reads + 1 write | **17** |
| new | 5 reads + 2 writes (1+2 fused) | – | 5 reads + 1 write | **13** (−24 %) |

- **Eliminated:** the intermediate write and read-back of `xflux` and `yflux` (2 writes + 2 reads).
- **Double-written `qf`:** CUDA writes `qf` twice (because of aliasing); new writes it once.
- **Could still be eliminated:** `xflux`/`yflux` are really work arrays that are dead after the kernel. If they were
  also fused into nest 3 **with recomputation** (each thread computes the flux at (i,j), (i+1,j), (i,j+1)), traffic
  would drop **13 → 9** passes. The cost is roughly 3× the flux computation, and the two arrays would no longer be
  outputs (the harness currently checks them as outputs).

**Kernel times (nsys):**
- The fused kernel takes **5.40 ms**, versus **6.92 ms** for CUDA's two kernels (2.60 + 4.32).
- Kernel 3 is roughly the same (3.91 vs 3.83 ms; MLIR is slightly slower here, see address computation in section 4.3).

**Registers:**
- The fused kernel uses 40 registers (CUDA: 24 and 38), giving 75 % theoretical occupancy instead of 100 %.
- The gain from fusion easily outweighs this.
- SASS: fused new 30 LDG + 2 STG; CUDA's two kernels together 42 LDG + 6 STG.

### 3.3 updeta_t_s and update_turbulane (1.05×)
*Time filter (Asselin) and time-level rotation: smoothing of t, s (resp. q2, q2l), then the `tb ← t`, `t ← uf` swap.*

The two kernels have identical structure, so they are discussed together.

**What happens?** A single point-wise kernel with six statements in the loop body:

```c
t  = t + 0.5*smoth*(uf + tb - 2*t);   s = ...;
tb = t;  t = uf;  sb = s;  s = vf;
```

**The difference is aliasing.** The CUDA reference's pointers are not `__restrict__`, so nvcc must assume that
`t`, `tb`, `s`, `sb`, `uf`, `vf` may overlap. As a result it:
- reloads the affected values after every write;
- writes `t` and `s` out **twice**.

On the MLIR side different memref arguments count as distinct, so store→load forwarding already happens in the base
pipeline (mem2reg + affine-scalrep). That is why old = new.

| | LDG / thread | STG / thread | registers |
|---|---:|---:|---:|
| CUDA | 12 | 6 | 22 |
| MLIR (old = new) | **7** | **4** | 32 |

7 loads + 4 stores is the theoretical minimum: reading 6 arrays + `smoth`, writing 4 arrays.

**Why only 5 %?**
- DRAM traffic is roughly the same (10 × 335 MB), because the redundant reloads are L1/L2 hits and the L2 merges the
  double writes.
- new reaches **838 GB/s**, CUDA **800 GB/s**; both are near the ceiling.
- The gain comes from fewer memory instructions and a shorter dependency chain.

**What else could be eliminated?** Nothing inside the kernel. At the caller level, however, `t ← uf` and `s ← vf` are
plain copies (time-level rotation). A pointer swap could replace them, saving **2 reads + 2 writes** (40 % of the
traffic). That is an interprocedural optimization beyond the kernel boundary, though.

> Caution: MLIR's advantage relies on the assumption that "different arguments don't alias". At pom2k call sites
> this is not always true (e.g. in advave `curv2d == tps`, and in profq some arrays are passed twice); there this
> transformation can produce wrong results.

---

## 4. Bottom 5 – where MLIR is slower

### 4.1 bcond_1 (0.69×) and bcond_2 (0.75×)
*Boundary conditions: setting the edge rows/columns (bcond_1: copying elf; bcond_2: radiation boundary for ua/va),
then masking over the full 2D grid.*

**There is no difference on the GPU.** The same 3 kernels run on both sides, and kernel times match:

| | bcond_1 kernel time | bcond_2 kernel time |
|---|---:|---:|
| new | 0.068 ms | 0.136 ms |
| CUDA | 0.067 ms | 0.136 ms |

The load/store counts are practically identical too. In bcond_2's boundary kernels MLIR even writes less
(5 STG vs 7), because it merges the `uaf = ramp * uaf` rewrite.

**The difference arises around the call.** In the lowered LLVM IR every `gpu.launch_func` looks like this:

```
mgpuModuleGetFunction → mgpuStreamCreate → mgpuLaunchKernel → mgpuStreamSynchronize → mgpuStreamDestroy
```

The CUDA reference, by contrast, issues 3 asynchronous launches and calls a single `cudaDeviceSynchronize` at the end.

| (nsys, ms) | wall clock | of which GPU kernel | **host overhead** | GPU idle between kernels |
|---|---:|---:|---:|---:|
| bcond_1 new | 0.128 | 0.068 | **0.060** | 0.037 |
| bcond_1 CUDA | 0.083 | 0.067 | 0.016 | 0.004 |
| bcond_2 new | 0.268 | 0.136 | **0.132** | 0.062 |
| bcond_2 CUDA | 0.176 | 0.136 | 0.040 | 0.007 |

That is roughly **+15–30 µs per launch**. When a function does only ~0.1 ms of GPU work, this means a 30–50 % slowdown.

- **Array elimination:** nothing to eliminate (in-place boundary condition).
- **With fusion:** the boundary and masking kernels could be merged into one (boundary threads first compute the
  boundary value, then mask). The order of the corner points needs care.
- **Simpler fix:** asynchronous chaining of the launches (one stream, one synchronization at the end). This alone
  would remove most of the gap. The in-progress `GpuAsyncLaunchChain` pass targets exactly this.

### 4.2 apply_filter (0.89×)
*Time filter on the external-mode variables (ua, va, el), applied conditionally (`vamax < vmaxl`), followed by
updates of the egf/utf/vtf accumulators.*

- **Identical on the GPU:** 4 kernels on both sides, total kernel time 0.626 vs 0.630 ms; registers and loads/stores
  are practically identical too.
- **The difference:** the host overhead described above. With 4 launches this is about 0.19 ms vs CUDA's 0.10 ms.
- **Unified-memory page faults:** both variants read the `vamax`/`vmaxl` (resp. `iext`/`isplit`) selectors on the
  host, which causes UM page faults (nsys: 3 faults per call). This adds noise to the measurement on both sides.
- **Missed opportunity, not fused:**
  - `egf += el*ispi` is point-wise and runs over the same grid as the first kernel, so it could be fused trivially
    (`el` is in a register).
  - `utf`/`vtf` read `d(i-1,j)` and `d(i,j-1)`. But `d = h + elf` is cheap to recompute, so
    **all 4 kernels could be merged into one**.
  - This would save about 4 array read-backs (el, ua, va, d) and 3 launches.
  - Fusion probably doesn't happen now because the three loops sit inside an `scf.if` (`iext != isplit`) and have
    different bounds (i = 1.., j = 1..).

### 4.3 aam (0.78×)
*Smagorinsky horizontal viscosity: a point-wise stencil over velocity gradients, with one `sqrt` and many divisions.*

**The memory side is completely identical:**
- a single kernel, 14 LDG + 1 STG per thread on both sides;
- no array can be eliminated: `aam` is the output, `u`, `v`, `dx`, `dy` are genuine inputs.

**The GPU kernel really is slower:** 2.50 ms vs 1.96 ms. In effective bandwidth that is ≈ 400 GB/s vs ≈ 505 GB/s,
so the kernel is **not** bandwidth-bound but instruction- and latency-bound. Every extra instruction counts here.

| SASS (per thread) | MLIR | CUDA |
|---|---:|---:|
| total instructions | 398 | 254 |
| IMAD / IADD3 / LEA | 102 / 55 / 33 | 29 / 14 / 3 |
| 64-bit carry (`IADD3.X`, `LEA.HI.X`) | 16 + 16 | 0 |
| distinct address registers for the 14 loads | 14 | 7 (with `[R+0x4]`, `[R-0x4]` offsets) |
| registers | **38** | 26 |
| theoretical occupancy | **75 %** | 100 % |

**Cause:**
- MLIR's `index` type is 64-bit.
- The memrefs arrive in the kernel with dynamic strides (`strided<[?, ?, 1]>`).
- Every access like `u[k][j][i+1]` gets its own 64-bit address computation.

nvcc works with 32-bit `int` indices. It recognizes that `u(i+1,j,k)` and `u(i,j,k)` are 4 bytes apart, so it uses a
shared base register plus an immediate offset.

The many extra registers also cut occupancy: 38 registers → rounded to 40 → 6 blocks per SM instead of 8.

### 4.4 dens (0.86×)
*Seawater density equation of state (UNESCO): temperature and salinity polynomials with one `powf(|sr|, 1.5)`.*

**The memory side is identical:** 7 LDG + 1 STG on both sides, and no array can be eliminated.
The kernel is very compute-heavy: ~150 floating-point instructions per point.

| SASS (per thread) | MLIR | CUDA |
|---|---:|---:|
| FFMA / FMUL / FADD / MUFU | 46 / 41 / 40 / 6 | 46 / 41 / 38 / 6 |
| IMAD + IADD3 + LEA | **97** | 36 |
| F2F (f32↔f64 conversion) + FP64 instruction | **2 + 1** | 0 |
| registers | 30 | 24 |

The GPU kernel takes 2.19 ms vs 1.89 ms. There are two causes:
1. **The same address-computation overhead as in aam.** Occupancy doesn't suffer here (30 registers → 32, still 100 %),
   but in a compute-heavy kernel the +60 integer instructions translate directly into time.
2. **`fabs` in double precision.** In the C source `fabs(sr)` is the `double` version. Polygeist translates it
   faithfully as an `extf → absf f64 → truncf` chain, and this survives into the SASS.
   In CUDA, the `fabs(float)` overload calls the float version.
   Fix: `fabsf` in the source, or a simple `truncf(absf(extf x)) → absf x` pattern rewrite.

---

## 5. Summary tables

### 5.1 Arrays, memory traffic, elimination

| kernel | eliminated in new | could still be eliminated | passes (CUDA → new) |
|---|---|---|---|
| uaf / vaf | intermediate write + read-back of `uaf`/`vaf`; double reads of `aru`, `elb`, `elf` | – | 22 → 17 (2D) |
| advq | intermediate write + read of `xflux`, `yflux`; double write of `qf` | `xflux`, `yflux` entirely (with recomputation) | 17 → 13 (→ 9) (3D) |
| updeta_t_s / update_turbulane | redundant reloads, double writes of `t`/`s` (base pipeline) | `t←uf`, `s←vf` copies via pointer swap (caller level) | 10 → 10 (→ 6) (3D) |
| bcond_1 / bcond_2 | (bcond_2: 2 double writes) | merging kernels (launches, not arrays) | ≈ same |
| apply_filter | – | read-backs of `el`, `ua`, `va`, `d`; 3 launches (full fusion, recomputing `d`) | ≈ same |
| aam / dens | – | – (one output, every read is needed) | same |

### 5.2 Register usage (nsys + cuobjdump; no kernel spills)

| kernel | new | CUDA | note |
|---|---|---|---|
| uaf / vaf | 32 | 32+24 / 40+22 | fused kernel, 100 % occupancy |
| advq | 40, 32 | 24, 38, 24 | fused kernel 75 % occupancy |
| updeta_t_s / update_turbulane | 32 | 22 | both 100 % |
| bcond_1 / bcond_2 | 12–26 | 10–21 | irrelevant (tiny kernels) |
| aam | **38** | 26 | 75 % vs 100 % occupancy |
| dens | 30 | 24 | both 100 % |
| apply_filter | 12–32 | 12–32 | identical |

General pattern: MLIR kernels use **6–12 more registers** for the same work.
The cause is 64-bit indices and the memref descriptors (base + offset + sizes + strides) passed as kernel parameters.

### 5.3 Side note: advu (1.045×, tied for 5th)

- Fusion wins here too: one 4.87 ms kernel instead of CUDA's pair of 3.22 + 2.06 ms.
- Cost: the fused kernel uses **98 registers**, giving 25 % theoretical occupancy (CUDA: 49 registers, 50 %).
- This shows the limit of fusion: many merged stencil expressions eat up registers.
- A register cap (`maxnreg` / launch bounds) or a smaller block would probably speed it up further.

---

## 6. Conclusions and recommendations

1. **We win where fusion and scalar replacement save memory traffic** (uaf, vaf, advq, advu).
   - The gain is proportional to the array passes saved, because these kernels are bandwidth-bound.
   - This is the real benefit of the custom passes.
2. **The slowdowns are not faults of the passes but weaknesses of the lowering and the runtime.** In priority order:
   - **Asynchronous launch chain** (one stream, one synchronization): removes the disadvantage of bcond_1, bcond_2 and
     apply_filter, and saves 15–30 µs per launch on every multi-kernel function.
   - **32-bit indexing / simpler address computation** in the GPU kernels: the main cause of the aam and dens
     disadvantage; it would also reduce register pressure. Possible tools:
     - `index-bitwidth=32` in the NVVM lowering;
     - static strides or a single base pointer;
     - `nsw` / `inbounds` flags so that LLVM can form a shared base + offset.
   - **`fabs` f64 → f32 simplification** (dens).
3. **Further array elimination is possible:**
   - fusion inside an `scf.if` and across different bounds (apply_filter);
   - fusion with recomputation when there is a neighbouring dependence (advq `xflux`/`yflux`);
   - pointer swapping at the caller level for time-level rotations (updeta_t_s, update_turbulane).

## 7. Methodology notes

- **No hardware counters.** ncu cannot be used on this node (`ERR_NVGPUCTRPERM`). DRAM traffic is therefore an
  **estimate**: unique array passes × array size, divided by the nsys kernel time. It does not include extra cache
  misses caused by stencil neighbours.
- **SASS counts are static**: instruction counts per thread, not dynamic execution. Because of branches (e.g. the slow
  path of `powf`) they are indicative only.
- **Files** in this same directory:
  - raw data: `benchmark_summary.txt`, `summary.csv`, `launches.csv`, `sass_static_metrics.csv`, `ir_array_access.csv`;
  - scripts: `scripts/` (`profile_one.sh`, `analyze.py`, `static_metrics.py`, `extract_cubin.py`, `arg_access.py`).
