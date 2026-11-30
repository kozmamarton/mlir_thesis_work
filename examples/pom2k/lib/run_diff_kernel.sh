#!/usr/bin/env bash
# Differential benchmark of one pom2k kernel: lowers the pipeline output without
# (old) and with (new) the custom fusion pass, links both into the kernel's
# generated harness and runs it. On gpu_a100/gpu_v100 the harness
# also runs the kernel's native CUDA reference (<kernel dir>/cuda_ref.cu), on
# gpu_amd its native HIP reference (<kernel dir>/hip_ref.hip).
#
# Compilers and library paths: examples/pom2k/benchmark.conf (BENCH_CONF).
# Nothing is stored: the lowering/build logs and the harness output live in a
# temporary directory, failing steps print their log, and the harness output
# (including every timing sample, SAMPLES_MS) and the timing statistics of
# lib/bench_stats.py go to stdout. The last line is always a machine-readable
# "SUMMARY kernel=... status=... mismatched_arrays=..." line, which
# run_all_benchmarks.sh collects into the overall summary.
#
# Called through <kernel dir>/run_diff_benchmark.sh, which sets KERNEL and
# KERNEL_DIR. Usage:
#   run_diff_benchmark.sh --target cpu_parallel|gpu_a100|gpu_v100|gpu_amd [--size IMxJMxKB]
#                         [--samples N] [--memory device|managed]
#
# --memory (gpu_amd only, default device) selects the harness's array memory,
# see diff_gpu_amd.hip. In device mode the lowered code must not touch the
# arrays on the host; lib/host_array_access.py checks that before the run.
#
# Exit codes: 0 PASS, 1 FAIL (outputs differ), 2 usage error, 3 lowering failed,
# 4 build failed, 5 harness crashed or errored, 6 no native reference (gpu_a100,
# gpu_v100, gpu_amd), 7 host access to the arrays in device mode (gpu_amd).
set -uo pipefail

LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$LIB_DIR/../../.." && pwd)"
# Toolchain paths (clang/clang++, libomp, llc, nvcc, hipcc, ...): see
# examples/pom2k/benchmark.conf. Relative paths there are relative to the
# project root; bare command names are looked up in PATH.
BENCH_CONF="${BENCH_CONF:-$LIB_DIR/../benchmark.conf}"
[[ -f "$BENCH_CONF" ]] || { echo "missing toolchain config $BENCH_CONF" >&2; exit 2; }
# shellcheck source=../benchmark.conf
source "$BENCH_CONF"
for var in CLANG CLANGXX OMP_LIB_DIR LLVM_BIN LLVM_LIB NVCC ROCM_PATH HIPCC; do
  val="${!var-}"
  [[ -n "$val" && "$val" != /* && "$val" == */* ]] && printf -v "$var" '%s' "$PROJECT_ROOT/$val"
done
export AMDGPU_CHIP
COMPARE_DIR="$PROJECT_ROOT/src/loop_fusion/pom2k/compare"
CPU_LOWER_SCRIPT="$PROJECT_ROOT/scripts/build_src/pom2k/lower_cpu_to_llvm.sh"
GPU_LOWER_SCRIPT="$PROJECT_ROOT/scripts/build_src/pom2k/lower_gpu_a100_to_llvm.sh"
V100_LOWER_SCRIPT="$PROJECT_ROOT/scripts/build_src/pom2k/lower_gpu_v100_to_llvm.sh"
AMD_LOWER_SCRIPT="$PROJECT_ROOT/scripts/build_src/pom2k/lower_gpu_amd_to_llvm.sh"

: "${KERNEL:?KERNEL must be set (use the kernel's run_diff_benchmark.sh)}"
: "${KERNEL_DIR:?KERNEL_DIR must be set (use the kernel's run_diff_benchmark.sh)}"

TARGET=""
SIZE="1024x1024x20"
SAMPLES="20"
MEMORY=""
usage() {
  echo "usage: $(basename "$0") --target cpu_parallel|gpu_a100|gpu_v100|gpu_amd [--size IMxJMxKB]" \
    "[--samples N] [--memory device|managed]" >&2
}
while (($# > 0)); do
  case "$1" in
    --target) TARGET="${2-}"; shift 2 ;;
    --size) SIZE="${2-}"; shift 2 ;;
    --samples) SAMPLES="${2-}"; shift 2 ;;
    --memory) MEMORY="${2-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$TARGET" in
  cpu_parallel) LOWER_SCRIPT="$CPU_LOWER_SCRIPT"; ARCH_DIR="cpu"; LL_SUFFIX="cpu"; HARNESS="diff_cpu_parallel.cpp" ;;
  gpu_a100) LOWER_SCRIPT="$GPU_LOWER_SCRIPT"; ARCH_DIR="gpu_a100"; LL_SUFFIX="gpu_a100"; HARNESS="diff_gpu_a100.cu"; CUDA_ARCH="sm_80" ;;
  gpu_v100) LOWER_SCRIPT="$V100_LOWER_SCRIPT"; ARCH_DIR="gpu_v100"; LL_SUFFIX="gpu_v100"; HARNESS="diff_gpu_v100.cu"; CUDA_ARCH="sm_70" ;;
  gpu_amd) LOWER_SCRIPT="$AMD_LOWER_SCRIPT"; ARCH_DIR="gpu_amd"; LL_SUFFIX="gpu_amd"; HARNESS="diff_gpu_amd.hip" ;;
  *) echo "unsupported target '${TARGET}' (implemented: cpu_parallel, gpu_a100, gpu_v100, gpu_amd)" >&2; exit 2 ;;
esac
# Native reference of the GPU targets: name used in the harness output and file.
REF=""
case "$TARGET" in
  gpu_a100|gpu_v100) REF="cuda"; REF_SRC="cuda_ref.cu" ;;
  gpu_amd) REF="hip"; REF_SRC="hip_ref.hip" ;;
esac
if [[ "$TARGET" == "gpu_amd" ]]; then
  MEMORY="${MEMORY:-device}"
  [[ "$MEMORY" == "device" || "$MEMORY" == "managed" ]] ||
    { echo "invalid --memory '$MEMORY' (expected device or managed)" >&2; exit 2; }
elif [[ -n "$MEMORY" ]]; then
  echo "--memory is only supported for gpu_amd" >&2; exit 2
fi

WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pom2k_${KERNEL}_XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
LOG_DIR="$WORK_DIR"
RAW_FILE="$WORK_DIR/harness.log"
BIN="$KERNEL_DIR/diff_${TARGET}.out"

record() {
  echo "SUMMARY kernel=$KERNEL status=$1 mismatched_arrays=${2:-NA}"
}

if [[ -n "$REF" && ! -f "$KERNEL_DIR/$REF_SRC" ]]; then
  echo "missing native ${REF^^} reference $KERNEL_DIR/$REF_SRC" >&2
  record "NO_${REF^^}_REF"
  exit 6
fi

# Lower one variant and give its kernel symbol a variant suffix so that both
# variants can be linked into one binary. (On the GPU the embedded cubin and
# its loader are internal symbols, so only the entry point needs renaming.)
lower_variant() {
  local variant="$1"
  local input="$COMPARE_DIR/$variant/$KERNEL.mlir"
  local ll_dir="$PROJECT_ROOT/artifacts/llvm/pom2k/$ARCH_DIR/$variant"
  local mlir_dir="$PROJECT_ROOT/artifacts/mlir/pom2k/$ARCH_DIR/$variant"
  local ll="$ll_dir/${KERNEL}_${LL_SUFFIX}.ll"
  local renamed="$ll_dir/${KERNEL}_${LL_SUFFIX}_${variant}.ll"
  [[ -f "$input" ]] || { echo "missing $input" >&2; return 1; }
  OUTPUT_DIR_LL="$ll_dir" OUTPUT_DIR_MLIR="$mlir_dir" \
    "$LOWER_SCRIPT" "$input" > "$LOG_DIR/lower_${variant}.log" 2>&1 ||
    { cat "$LOG_DIR/lower_${variant}.log" >&2; return 1; }
  sed "s/@${KERNEL}(/@${KERNEL}_${variant}(/g" "$ll" > "$renamed" || return 1
  local defs remaining
  defs="$(grep -c "^define .*@${KERNEL}_${variant}(" "$renamed")"
  remaining="$(grep -c "@${KERNEL}(" "$renamed")"
  if [[ "$defs" != "1" || "$remaining" != "0" ]]; then
    echo "symbol rename failed in $renamed (definitions=$defs, leftovers=$remaining)" >&2
    return 1
  fi
  echo "$renamed"
}

echo "[$KERNEL] lowering old and new variants"
OLD_LL="$(lower_variant old)" || { record LOWER_FAIL; exit 3; }
NEW_LL="$(lower_variant new)" || { record LOWER_FAIL; exit 3; }

# Device buffers are not host-accessible, so in device mode the lowered entry
# points must not load or store the arrays on the host.
rm -f "$LOG_DIR/host_access.log"
if [[ "$MEMORY" == "device" ]]; then
  : > "$LOG_DIR/host_access.log"
  for v in old new; do
    ll="$OLD_LL"; [[ "$v" == "new" ]] && ll="$NEW_LL"
    python3 -I "$LIB_DIR/host_array_access.py" "$ll" "${KERNEL}_${v}" \
      | sed "s/^/$v: /" >> "$LOG_DIR/host_access.log"
  done
  if [[ -s "$LOG_DIR/host_access.log" ]]; then
    cat "$LOG_DIR/host_access.log" >&2
    echo "[$KERNEL] the lowered code accesses the arrays on the host;" \
      "rerun with --memory managed" >&2
    record HOST_ACCESS
    exit 7
  fi
fi

echo "[$KERNEL] building $BIN"
build_cpu() {
  local omp=(-fopenmp=libomp)
  [[ -n "$OMP_LIB_DIR" ]] && omp+=(-L"$OMP_LIB_DIR" -Wl,-rpath,"$OMP_LIB_DIR")
  echo "using $CLANGXX ($("$CLANGXX" --version 2>&1 | head -n 1))"
  "$CLANGXX" -std=c++17 -O3 "$KERNEL_DIR/$HARNESS" "$OLD_LL" "$NEW_LL" "${omp[@]}" -o "$BIN"
}
# The LLVM build has no clang/opt, so the lowered host code is compiled with
# llc; the inputs still carry Polygeist's arm64-apple-macosx triple, which is
# overridden. The CUDA reference is compiled with the floating-point semantics
# of the MLIR NVVM lowering: no FMA contraction and libdevice's default
# (approximate) sqrt; division and denormal handling are IEEE in both.
build_gpu() {
  local old_obj="${OLD_LL%.ll}.o" new_obj="${NEW_LL%.ll}.o"
  local llc=("$LLVM_BIN/llc" -O3 -filetype=obj -relocation-model=pic -mtriple=x86_64-unknown-linux-gnu)
  "${llc[@]}" "$OLD_LL" -o "$old_obj" &&
  "${llc[@]}" "$NEW_LL" -o "$new_obj" &&
  "$NVCC" -std=c++17 -O3 -arch="$CUDA_ARCH" --fmad=false -prec-sqrt=false -prec-div=true \
    -ftz=false -Xcompiler -fopenmp -I"$LIB_DIR" \
    "$KERNEL_DIR/$HARNESS" "$KERNEL_DIR/cuda_ref.cu" "$old_obj" "$new_obj" \
    -L"$LLVM_LIB" -Xlinker -rpath -Xlinker "$LLVM_LIB" -lmlir_cuda_runtime -lcuda \
    -o "$BIN"
}
# Same for AMD: llc for the lowered host code (the ROCm code object is embedded
# in it), hipcc for the harness and the HIP reference. The reference is
# compiled without FMA contraction, like the MLIR ROCDL lowering, which emits
# separate multiplies and adds; division and sqrt are correctly rounded in both.
build_amd() {
  local old_obj="${OLD_LL%.ll}.o" new_obj="${NEW_LL%.ll}.o"
  local llc=("$LLVM_BIN/llc" -O3 -filetype=obj -relocation-model=pic -mtriple=x86_64-unknown-linux-gnu)
  "${llc[@]}" "$OLD_LL" -o "$old_obj" &&
  "${llc[@]}" "$NEW_LL" -o "$new_obj" &&
  "$HIPCC" -std=c++17 -O3 --offload-arch="$AMDGPU_CHIP" -ffp-contract=off -fopenmp \
    -I"$LIB_DIR" "$KERNEL_DIR/$HARNESS" "$KERNEL_DIR/hip_ref.hip" -x none "$old_obj" "$new_obj" \
    -L"$LLVM_LIB" -Wl,-rpath,"$LLVM_LIB" -lmlir_rocm_runtime \
    -o "$BIN"
}
case "$TARGET" in
  gpu_a100|gpu_v100) build_fn=build_gpu ;;
  gpu_amd) build_fn=build_amd ;;
  *) build_fn=build_cpu ;;
esac
if ! "$build_fn" > "$LOG_DIR/build.log" 2>&1; then
  cat "$LOG_DIR/build.log" >&2
  record BUILD_FAIL
  exit 4
fi

RUN_ARGS=(--size "$SIZE" --samples "$SAMPLES")
[[ -n "$MEMORY" ]] && RUN_ARGS+=(--memory "$MEMORY")
echo "[$KERNEL] running $BIN ${RUN_ARGS[*]}"
"$BIN" "${RUN_ARGS[@]}" 2>&1 | tee "$RAW_FILE"
rc="${PIPESTATUS[0]}"

summary="$(grep '^SUMMARY ' "$RAW_FILE" | tail -n 1)"
field() { sed -nE "s/.* $1=([^ ]+).*/\1/p" <<< "$summary"; }
if [[ "$rc" == "0" || "$rc" == "1" ]] && [[ -n "$summary" ]]; then
  echo ""
  python3 -I "$LIB_DIR/bench_stats.py" kernel "$RAW_FILE" ||
    echo "[$KERNEL] computing the timing statistics failed" >&2
  record "$(field status)" "$(field mismatched_arrays)"
  exit "$rc"
fi
if (( rc > 128 )); then
  echo "harness terminated by signal $((rc - 128))"
fi
record "CRASH(rc=$rc)"
exit 5
