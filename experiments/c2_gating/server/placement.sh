#!/usr/bin/env bash
# C2 GPU 배치 비교 (GPU 3장 서버): 공유 (T5 = vLLM rank 와 같은 GPU) vs 분리 (T5 전용 GPU)
# 서버, 사용자 실행 (Claude 는 서버에 접속하지 않음). quick.sh 의 low / high 를 그대로 부른다
# (같은 집합·web/page cache·memo on·smoke gate). 기존 run id 와 겹치지 않게 _<배치>_r<반복> 접미사.
#
# 전제: vLLM 은 기존 프로필 그대로 CUDA_VISIBLE_DEVICES=0,1 (TP=2) 로 한 번 띄우고 모든 run 동안 유지.
#       gpu_memory_utilization 은 공유 run 에서 쓰던 값 그대로 (배치 외 변수 고정).
#
# 사용: bash experiments/c2_gating/server/placement.sh <step>
#   check                 GPU 수·vLLM GPU·T5 후보 GPU 의 다른 프로세스·topology·host 사양 기록   [CPU]
#   run <배치> <low|high> <반복>   배치 = shared | separated                                 [vLLM]
#   all                   반복 2회, 배치 순서 교차 (r1: shared->separated, r2: separated->shared)  [vLLM]
#   report                compare_placement.py (P5)                                            [CPU]
#   whatif                기존 공유 run 으로 grading 경합 제거 조건부 추정 (P4, sim_whatif.py)   [CPU]
set -euo pipefail
cd "$(dirname "$0")/../../.."

D=experiments/c2_gating
TAG=${TAG:-q1}
HIGH_N=${HIGH_N:-32}
SHARED_GPU=${SHARED_GPU:-1}      # vLLM rank 1 과 같은 GPU (기존 실험과 같음)
SEP_GPU=${SEP_GPU:-2}            # T5 전용
VLLM_GPUS=${VLLM_GPUS:-0,1}
REPS=${REPS:-2}
QUICK=results/c2_gating/controlled_replay/quick
OUT=results/c2_gating/placement/htmlp_${TAG}
PRICE=${PRICE_PER_GPU_HOUR:-}    # 실제 할당 단가 (GPU 1장·1시간). 비우면 GPU-시간만 보고
PROFILE_ARGS="--set t5_service.profile_host=true --set run.host_sample_ms=200"

latest_launch() { ls -t ~/crag_logs/vllm_llama2_7b_fp16_tp2_fcfs_*_launch.json 2>/dev/null | head -1; }

check() {
  mkdir -p "$OUT"
  local f="$OUT/env_check_$(date +%Y%m%d_%H%M%S).txt"
  {
    echo "# nvidia-smi -L"; nvidia-smi -L
    echo "# nvidia-smi topo -m"; nvidia-smi topo -m
    echo "# compute apps (다른 사용자 프로세스 확인)"
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
    echo "# nproc"; nproc
    echo "# free -m"; free -m
    echo "# vLLM launch"; L=$(latest_launch); echo "$L"
    python3 - "$L" "$VLLM_GPUS" "$SEP_GPU" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
cv = str(m.get("cuda_visible_devices"))
print("vllm cuda_visible_devices =", cv, "(기대", sys.argv[2] + ")")
print("gpu_memory_utilization =", ((m.get("profile") or {}).get("server") or {}).get("gpu_memory_utilization"),
      "overrides =", m.get("overrides"))
if cv != sys.argv[2]:
    sys.exit("vLLM GPU 가 기대와 다름")
if sys.argv[3] in cv.split(","):
    sys.exit("분리용 GPU 가 vLLM 에 포함됨")
EOF
  } 2>&1 | tee "$f"
  local n; n=$(nvidia-smi -L | wc -l)
  [[ $n -ge 3 ]] || { echo "GPU $n 장: 분리 배치에는 3장 필요"; exit 1; }
  echo "saved -> $f"
  echo "확인: GPU${SEP_GPU} 에 다른 프로세스가 없어야 함 (위 compute apps)."
}

run_one() {  # $1 shared|separated  $2 low|high  $3 rep
  local pl=$1 load=$2 rep=$3 gpu
  case $pl in
  shared) gpu=$SHARED_GPU ;;
  separated) gpu=$SEP_GPU ;;
  *) echo "배치: shared | separated"; exit 1 ;;
  esac
  [[ $load == low || $load == high ]] || { echo "부하: low | high"; exit 1; }
  echo "== $pl ($load, r$rep): T5 GPU $gpu, vLLM $VLLM_GPUS"
  T5_GPU=$gpu RUN_SUFFIX="_${pl}_r${rep}" HIGH_N=$HIGH_N TAG=$TAG \
    C2_EXTRA_ARGS="--placement-label $pl $PROFILE_ARGS" bash $D/server/quick.sh "$load"
}

runs_of() {  # $1 placement
  local out=()
  for r in $(seq 1 "$REPS"); do
    for id in "htmlp_${TAG}_c1_q20_$1_r$r" "htmlp_${TAG}_c16_q${HIGH_N}_$1_r$r"; do
      [[ -f "$QUICK/$id/summary.json" ]] && out+=("$QUICK/$id")
    done
  done
  echo "${out[@]}"
}

case "${1:-}" in
check) check ;;
run) run_one "${2:?배치}" "${3:?low|high}" "${4:?반복}" ;;
all)
  for r in $(seq 1 "$REPS"); do
    if (( r % 2 == 1 )); then order=(shared separated); else order=(separated shared); fi
    for load in low high; do
      for pl in "${order[@]}"; do run_one "$pl" "$load" "$r"; done
    done
  done
  ;;
report)
  sh=$(runs_of shared); sp=$(runs_of separated)
  [[ -n "$sh" && -n "$sp" ]] || { echo "shared / separated run 이 모두 있어야 함"; exit 1; }
  args=(--shared $sh --separated $sp --name "htmlp_${TAG}_placement_$(date +%H%M%S)")
  [[ -n "$PRICE" ]] && args+=(--price-per-gpu-hour "$PRICE")
  uv run python $D/compare_placement.py "${args[@]}"
  ;;
whatif)
  uv run python $D/sim_whatif.py "$QUICK/htmlp_${TAG}_c1_q20" "$QUICK/htmlp_${TAG}_c16_q${HIGH_N}" \
    --name "htmlp_${TAG}_whatif_$(date +%H%M%S)"
  ;;
*)
  sed -n '2,15p' "$0"
  exit 1
  ;;
esac
