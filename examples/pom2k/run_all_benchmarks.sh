#!/usr/bin/env bash
# Runs the differential benchmark of every pom2k kernel on one target.
#
# For each kernel: regenerates the pipeline output without (old) and with (new)
# the custom fusion pass into src/loop_fusion/pom2k/compare/{old,new}, regenerates
# the kernel's harness, then calls <kernel dir>/run_diff_benchmark.sh. Kernels
# run one at a time to bound memory use. gpu_a100 also runs each kernel's native
# CUDA reference (<kernel dir>/cuda_ref.cu) and must run on an A100 node
# (gpu_v100: the same, built for sm_70, on a V100 node);
# gpu_amd runs each kernel's native HIP reference (<kernel dir>/hip_ref.hip) on
# an AMD GPU (ROCm; chip AMDGPU_CHIP, default gfx1101).
# Compilers and library paths come from benchmark.conf next to this script.
#
# Output (examples/pom2k/results/<target>/, nothing is written per kernel):
#   summary_<stamp>.txt  run configuration, status overview, timing statistics
#                        (total, mean, standard deviation, confidence intervals,
#                        quartiles, ...; see lib/bench_stats.py) per kernel and
#                        variant, speedups and aggregates over all kernels
#   summary_<stamp>.csv  one row per kernel with all of these statistics
#   samples_<stamp>.csv  every timing sample (for plots)
#   log_<stamp>.log      full log of the run (pipeline, build, harness output)
#   summary_latest.{txt,csv}, samples_latest.csv  copies of the latest run
#
# Usage:
#   run_all_benchmarks.sh --target cpu_parallel|gpu_a100|gpu_v100|gpu_amd [--size IMxJMxKB]
#                         [--samples N] [--kernels k1,k2,...] [--skip-apply]
#                         [--memory device|managed]
#
#   --kernels     default: the CASES list of apply_loop_fusion_pom2k.sh
#   --skip-apply  reuse the existing compare/{old,new} outputs
#   --memory      gpu_amd only (default device): array memory of the harness,
#                 see lib/run_diff_kernel.sh
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
APPLY_SCRIPT="$PROJECT_ROOT/scripts/build_src/pom2k/apply_loop_fusion_pom2k.sh"
INPUT_DIR="$PROJECT_ROOT/src/pom2k_generated_affine_loops/mlir"
COMPARE_DIR="$PROJECT_ROOT/src/loop_fusion/pom2k/compare"

TARGET=""
SIZE="1024x1024x20"
SAMPLES="20"
KERNELS=""
SKIP_APPLY=0
MEMORY=""
usage() {
  sed -n '2,32p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}
while (($# > 0)); do
  case "$1" in
    --target) TARGET="${2-}"; shift 2 ;;
    --size) SIZE="${2-}"; shift 2 ;;
    --samples) SAMPLES="${2-}"; shift 2 ;;
    --kernels) KERNELS="${2-}"; shift 2 ;;
    --skip-apply) SKIP_APPLY=1; shift ;;
    --memory) MEMORY="${2-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$TARGET" in
  cpu_parallel|gpu_a100|gpu_v100|gpu_amd) ;;
  "") echo "--target is required (implemented: cpu_parallel, gpu_a100, gpu_v100, gpu_amd)" >&2; exit 2 ;;
  *) echo "target '$TARGET' is not implemented yet (implemented: cpu_parallel, gpu_a100, gpu_v100, gpu_amd)" >&2; exit 2 ;;
esac
# Native reference of the GPU targets (column and SUMMARY field names).
REF=""
case "$TARGET" in
  gpu_a100|gpu_v100) REF="cuda" ;;
  gpu_amd) REF="hip"; MEMORY="${MEMORY:-device}" ;;
esac
if [[ -n "$MEMORY" && "$TARGET" != "gpu_amd" ]]; then
  echo "--memory is only supported for gpu_amd" >&2; exit 2
fi
RUN_ARGS=(--target "$TARGET" --size "$SIZE" --samples "$SAMPLES")
[[ -n "$MEMORY" ]] && RUN_ARGS+=(--memory "$MEMORY")

if [[ -n "$KERNELS" ]]; then
  IFS=',' read -r -a kernel_list <<< "$KERNELS"
else
  mapfile -t kernel_list < <(awk '/^CASES=\(/{f=1} /^all_cases_unused/{f=0} f' "$APPLY_SCRIPT" \
    | grep -oE 'ext_[A-Za-z0-9_]+\.mlir' | sed 's/\.mlir$//' | awk '!seen[$0]++')
fi

RESULTS_DIR="$SCRIPT_DIR/results/$TARGET"
STAMP="$(date -u +"%Y%m%dT%H%M%SZ")"
RUN_LOG="$RESULTS_DIR/log_$STAMP.log"
SUMMARY_TXT="$RESULTS_DIR/summary_$STAMP.txt"
SUMMARY_CSV="$RESULTS_DIR/summary_$STAMP.csv"
SAMPLES_CSV="$RESULTS_DIR/samples_$STAMP.csv"
# Per-kernel output, only kept until the summary is written.
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pom2k_run_all_XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT
mkdir -p "$RESULTS_DIR" "$COMPARE_DIR/old" "$COMPARE_DIR/new"
: > "$RUN_LOG"

declare -A status mismatched kdir

if (( ! SKIP_APPLY )); then
  echo "[apply] regenerating compare/old and compare/new for ${#kernel_list[@]} kernels"
  for k in "${kernel_list[@]}"; do
    input="$INPUT_DIR/$k.mlir"
    if [[ ! -f "$input" ]]; then
      status[$k]="NO_INPUT"; continue
    fi
    for variant in old new; do
      echo "================ apply $variant $k ================" >> "$RUN_LOG"
      env_args=(OUTPUT_DIR="$COMPARE_DIR/$variant")
      [[ "$variant" == "old" ]] && env_args+=(DISABLE_CUSTOM_FUSION=1)
      if ! env "${env_args[@]}" "$APPLY_SCRIPT" -f "$input" >> "$RUN_LOG" 2>&1; then
        status[$k]="APPLY_FAIL"; break
      fi
    done
  done
fi

echo "[generate] harnesses"
gen_kernels=()
for k in "${kernel_list[@]}"; do
  [[ -n "${status[$k]-}" ]] && continue
  if ! grep -q "func.func @$k(" "$COMPARE_DIR/new/$k.mlir" 2>/dev/null; then
    status[$k]="NO_FUNCTION"; continue
  fi
  gen_kernels+=("$k")
done
for k in "${gen_kernels[@]}"; do
  if out="$(python3 "$SCRIPT_DIR/generate_benchmarks.py" --target "$TARGET" "$k" 2>&1)"; then
    kdir[$k]="$PROJECT_ROOT/${out#"$k: "}"
  else
    { echo "================ generate $k ================"; echo "$out"; } >> "$RUN_LOG"
    echo "$out" >&2
    status[$k]="GENERATE_FAIL"
  fi
done

for k in "${kernel_list[@]}"; do
  [[ -n "${status[$k]-}" ]] && { echo "[$k] skipped: ${status[$k]}"; continue; }
  echo ""
  echo "================ $k ================" | tee -a "$RUN_LOG"
  out="$WORK_DIR/$k.out"
  "${kdir[$k]}/run_diff_benchmark.sh" "${RUN_ARGS[@]}" 2>&1 | tee "$out"
  cat "$out" >> "$RUN_LOG"
  line="$(grep '^SUMMARY ' "$out" | tail -n 1)"
  get() { sed -nE "s/.* $1=([^ ]+).*/\1/p" <<< "$line"; }
  status[$k]="$(get status)"; status[$k]="${status[$k]:-ERROR}"
  mismatched[$k]="$(get mismatched_arrays)"
  [[ "${mismatched[$k]}" == "NA" ]] && mismatched[$k]=""
done

CPU_MODEL="$(lscpu 2>/dev/null | awk -F: '/Model name:/ {gsub(/^[ \t]+/, "", $2); print $2; exit}')"
GPU_MODEL=""
if [[ "$TARGET" == "gpu_a100" || "$TARGET" == "gpu_v100" ]]; then
  GPU_MODEL="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)"
elif [[ "$TARGET" == "gpu_amd" ]]; then
  # Marketing name of the first GPU agent (rocminfo lists the CPU agents too).
  GPU_MODEL="$("${ROCM_PATH:-/opt/rocm}/bin/rocminfo" 2>/dev/null | awk -F: '
    /Marketing Name:/ { name = $2 }
    /Device Type:/ && $2 ~ /GPU/ { gsub(/^[ \t]+|[ \t]+$/, "", name); print name; exit }')"
fi
CLANGXX_VERSION="$(cd "$PROJECT_ROOT" && source "$SCRIPT_DIR/benchmark.conf" && "$CLANGXX" --version 2>/dev/null | head -n 1)"

header=()
if [[ -n "$REF" ]]; then
  header+=("pom2k differential benchmarks (old = without custom fusion pass, new = with it, $REF = native ${REF^^} reference)")
else
  header+=("pom2k differential benchmarks (old = without custom fusion pass, new = with it)")
fi
header+=("generated_at_utc: $(date -u +"%Y-%m-%dT%H:%M:%SZ")" "target: $TARGET" "size: $SIZE"
         "samples: $SAMPLES" "cpu_model: ${CPU_MODEL:-unknown}")
[[ -n "$REF" ]] && header+=("gpu_model: ${GPU_MODEL:-unknown}")
# Device index width of the MLIR kernels (see scripts/build_src/pom2k/lower_gpu_*_to_llvm.sh).
[[ -n "$REF" ]] && header+=("gpu_index_bitwidth: ${GPU_INDEX_BITWIDTH:-32}")
[[ "$TARGET" == "cpu_parallel" ]] && header+=("compiler: ${CLANGXX_VERSION:-unknown}")
[[ -n "$MEMORY" ]] && header+=("memory: $MEMORY")
header+=("log: $RUN_LOG")
header_args=()
for h in "${header[@]}"; do header_args+=(--header "$h"); done

manifest="$WORK_DIR/manifest.tsv"
: > "$manifest"
for k in "${kernel_list[@]}"; do
  out=""; [[ -f "$WORK_DIR/$k.out" ]] && out="$WORK_DIR/$k.out"
  printf '%s\t%s\t%s\t%s\n' "$k" "${status[$k]}" "${mismatched[$k]-}" "$out" >> "$manifest"
done
if ! python3 -I "$SCRIPT_DIR/lib/bench_stats.py" summary --manifest "$manifest" \
       --target "$TARGET" "${header_args[@]}" --out-txt "$SUMMARY_TXT" \
       --out-csv "$SUMMARY_CSV" --out-samples "$SAMPLES_CSV"; then
  echo "writing the summary failed" >&2
  exit 1
fi
cp "$SUMMARY_TXT" "$RESULTS_DIR/summary_latest.txt"
cp "$SUMMARY_CSV" "$RESULTS_DIR/summary_latest.csv"
cp "$SAMPLES_CSV" "$RESULTS_DIR/samples_latest.csv"

echo ""
cat "$SUMMARY_TXT"
echo ""
echo "TXT: $SUMMARY_TXT"
echo "CSV: $SUMMARY_CSV"
echo "Samples: $SAMPLES_CSV"
echo "Log: $RUN_LOG"
for k in "${kernel_list[@]}"; do
  [[ "${status[$k]}" == "PASS" || "${status[$k]}" == "NO_FUNCTION" ]] || exit 1
done
exit 0
