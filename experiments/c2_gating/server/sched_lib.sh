#!/usr/bin/env bash
# sched_smoke.sh / sched_main.sh 공통 (직접 실행하지 않음, source 전용)
# 기존 html_p q1 설정·reference·web/page cache 를 그대로 쓴다 (quick.sh 와 같은 경로).
# Claude 는 서버에 접속하지 않음 — 사용자가 서버에서 실행.
# shellcheck disable=SC2034  # 변수는 source 하는 sched_smoke.sh / sched_main.sh 가 사용

cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

RUN_TAG=${RUN_TAG:-s1}            # 결과 run id 접미 (같은 TAG 재실행 = 완료분 건너뜀, 미완료분은 실패)
T5_GPU=${T5_GPU:-1}               # T5 물리 GPU
ADM_MAX=${ADM_MAX:-0.5}           # fixed-arrival admission delay 허용 최대 (초)
MODE_A_CONFIG=experiments/official_crag/configs/mode_a_llama2_7b_tp2.yaml
SCORES=results/official_crag/mode_a/score/20261126_072612
CRAG_PREDS=results/official_crag/mode_a/generate_crag/20261127_023204
D=experiments/c2_gating
X=(uv run --extra crag --extra official python)
P=(uv run python)
OVER=$D/configs/html_p.yaml
REF=results/c2_gating/mode_a_ref/s1
WEB_SMOKE=results/c2_gating/web_cache/s1_smoke/web_cache.jsonl
WEB_Q=results/c2_gating/web_cache/htmlp_q1/web_cache.jsonl
PAGES_S1=results/c2_gating/page_cache/htmlp_s1/page_cache.jsonl
PAGES_Q=results/c2_gating/page_cache/htmlp_q1/page_cache.jsonl
SMOKE_SET=results/c2_gating/workload_sets/htmlp_s1_quick/q6.txt
FIFO_SMOKE=results/c2_gating/controlled_replay/smoke/htmlp_s1_smoke  # 기존 FIFO smoke (비교 기준, 읽기 전용)
ARR=results/c2_gating/arrivals/htmlp_q1_B_c16/arrivals.json          # 32 arrivals (B/c16 trace)
FA_SMOKE_N=${FA_SMOKE_N:-6}
ARR_SMOKE_NAME=htmlp_q1_B_c16_first${FA_SMOKE_N}
ARR_SMOKE=results/c2_gating/arrivals/$ARR_SMOKE_NAME/arrivals.json
SMOKE_DIR=results/c2_gating/controlled_replay/smoke
FA_DIR=results/c2_gating/controlled_replay/arrival
ID_SMOKE_CL=htmlp_q1_sched_${RUN_TAG}_smoke_cl_hrrn_bypass
ID_SMOKE_FA=htmlp_q1_sched_${RUN_TAG}_smoke_fa${FA_SMOKE_N}_hrrn_bypass

die() { echo "ERROR: $*" >&2; exit 1; }

need_env() {
  local miss=0
  for v in "$@"; do [[ -n "${!v:-}" ]] || { echo "환경변수 $v 필요" >&2; miss=1; }; done
  [[ $miss == 0 ]] || exit 1
}

need_files() {
  for f in "$@"; do [[ -e "$f" ]] || die "필요한 파일 없음: $f"; done
}

answers() {
  need_files "$REF/ref.env"
  # shellcheck disable=SC1091
  (source "$REF/ref.env"; [[ -n "${ANSWERS:-}" ]] || exit 1; echo "$ANSWERS") \
    || die "$REF/ref.env 에 ANSWERS 없음"
}

latest_launch() {
  local l
  l=$(ls -t ~/crag_logs/vllm_llama2_7b_fp16_tp2_fcfs_*_launch.json 2>/dev/null | head -1 || true)
  [[ -n "$l" ]] || die "vLLM launch metadata 없음 (~/crag_logs/vllm_llama2_7b_fp16_tp2_fcfs_*_launch.json)"
  echo "$l"
}

vllm_up() {
  curl -sf -H "Authorization: Bearer ${VLLM_API_KEY:-}" http://127.0.0.1:8000/v1/models >/dev/null \
    || die "vLLM (127.0.0.1:8000) 응답 없음"
}

preflight() {
  need_env CRAG_EVALUATOR_PATH VLLM_API_KEY
  need_files "$MODE_A_CONFIG" "$SCORES" "$CRAG_PREDS" "$OVER" "$WEB_SMOKE" "$WEB_Q" "$PAGES_S1" \
    "$PAGES_Q"
  vllm_up
  [[ "$(git rev-parse --abbrev-ref HEAD)" == "exp/c2-gating-mode-a" ]] \
    || echo "경고: 브랜치 $(git rev-parse --abbrev-ref HEAD)" >&2
  echo "git HEAD $(git rev-parse --short HEAD)$( [[ -n "$(git status --porcelain -uno)" ]] && echo ' (dirty)')"
}

# run_c2 <purpose> <run_id> <run.py 추가 인자...>
# 이미 있는 run 폴더는 run.py (create_run_dir) 가 거부한다 -> 덮어쓰기 없음.
run_c2() {
  local purpose=$1 rid=$2; shift 2
  local L ans
  L=$(latest_launch)      # 대입문으로 분리: 실패하면 set -e 로 즉시 중단
  ans=$(answers)
  echo "== run $purpose/$rid  (vLLM launch: $L)"
  CUDA_VISIBLE_DEVICES=$T5_GPU "${X[@]}" $D/run.py --mode-a-config $MODE_A_CONFIG --overlay $OVER \
    --reference-scores $SCORES --reference-preds $CRAG_PREDS --answers "$ans" \
    --web-cache $WEB_SMOKE --web-cache $WEB_Q --page-cache $PAGES_S1 --page-cache $PAGES_Q \
    --purpose "$purpose" --run-id "$rid" --repeats 1 --vllm-launch-meta "$L" \
    --set t5_service.memo=true "$@"
}

# state <run_dir>: done (판정 PASS) | failed (판정 FAIL) | unchecked (summary 있음) | partial | none
state() {
  local rd=$1
  if [[ -f "$rd/sched_check.status" ]]; then
    if [[ "$(head -1 "$rd/sched_check.status")" == PASS ]]; then echo "done"; else echo "failed"; fi
  elif [[ -f "$rd/sched_check.json" ]]; then echo "failed"  # status 없이 json 만: 판정 중단 -> 확인 필요
  elif [[ -f "$rd/summary.json" ]]; then echo unchecked
  elif [[ -d "$rd" ]]; then echo partial
  else echo none
  fi
}

# check <run_dir> <check_sched.py 인자...>  (실패 시 exit 1)
check() {
  local rd=$1; shift
  "${P[@]}" $D/check_sched.py "$rd" --adm-max "$ADM_MAX" "$@" || die "판정 실패: $rd/sched_check.md"
}

# run_checked <purpose> <run_dir_root> <run_id> "<check 인자>" <run.py 인자...>
# 완료(PASS) 면 건너뜀, 미판정이면 판정만, 미완료 폴더면 중단 (RUN_TAG 를 바꿔 새로 실행)
run_checked() {
  local purpose=$1 root=$2 rid=$3 cargs=$4; shift 4
  local rd=$root/$rid st
  st=$(state "$rd")
  case $st in
    done) echo "== $rid: 이미 PASS -> 건너뜀"; return 0 ;;
    failed) die "$rid: 기존 판정 FAIL ($rd/sched_check.md). 원인 확인 후 RUN_TAG 를 바꿔 재실행" ;;
    partial) die "$rid: 미완료 폴더 ($rd). 덮어쓰지 않음 -> 확인 후 RUN_TAG 를 바꿔 재실행" ;;
    none) run_c2 "$purpose" "$rid" "$@" ;;
    unchecked) echo "== $rid: 결과 있음, 판정만" ;;
  esac
  # shellcheck disable=SC2086
  check "$rd" $cargs
}

require_pass() {
  for rd in "$@"; do
    [[ "$(state "$rd")" == "done" ]] || die "선행 smoke 미통과: $rd (bash $D/server/sched_smoke.sh all)"
  done
}
