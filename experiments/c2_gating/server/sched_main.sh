#!/usr/bin/env bash
# T5 정책 본실험: q32, B, Fixed-arrival scale 1.0 (서버, 사용자 실행). sched_smoke.sh all 통과 후.
#
# 사용: bash experiments/c2_gating/server/sched_main.sh <step>
#   run      5 개 run 을 순서대로 (각 run 직후 판정, 실패하면 즉시 중단):
#              fifo         FIFO, memo bypass OFF  (memo=true; 모든 run 의 판정·score·evidence·prompt 기준)
#              fifo_bypass  FIFO + memo bypass     (arrival_report 의 비교 기준)
#              sjf_bypass   Runtime SJF + bypass
#              hrrn_bypass  Runtime HRRN + bypass
#              dag_bypass   Runtime DAG (alpha 0.1) + bypass
#            같은 RUN_TAG 로 다시 실행하면 PASS 한 run 은 건너뛰고 다음부터 (미완료 폴더는 중단)
#   report   arrival_report (기준 fifo_bypass) -> results/c2_gating/analysis/htmlp_q1_sched_<TAG>_fa1_*
#   analyze  CPU 진단 (analyze_fa.py): T5 forward/점유/대기, critical path, 중첩, 최악 요청, 순서,
#            분기별·paired, 품질, FixedArrivalSim 재실행 vs 실측 -> analysis/htmlp_q1_sched_<TAG>_fa1_diag_*
#   status   run 별 판정 상태
#   collect  공유용 작은 파일 묶기 (summary / sched_check / run_meta / plan / report / analyze 결과)
# 한 run ≈ warmup + 도착 span 294s + 꼬리 (수 분). 5 run 은 tmux 안에서 실행 권장.
# 판정 (check_sched.py): 오류 0·32 요청, 누수, 선행조건, Correct external 0, 정책·bypass 기록, bypass job 성질,
#   fifo run 과 판정·score·evidence·prompt 일치, 예정 순서·시각 = arrival 파일, admission delay <= ADM_MAX,
#   원 B trace 판정과 일치. prediction 은 참고 (vLLM batching).
set -euo pipefail
# shellcheck source=sched_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/sched_lib.sh"

SCALE=1
NAMES=(fifo fifo_bypass sjf_bypass hrrn_bypass dag_bypass)
rid_of() { echo "htmlp_q1_sched_${RUN_TAG}_fa${SCALE}_$1"; }
BASE_RD=$FA_DIR/$(rid_of fifo)
TRACE=results/c2_gating/controlled_replay/quick/htmlp_q1_c16_q32  # arrival 을 뽑은 B/c16 trace

args_of() {  # <name> -> "<policy> <bypass 0|1>"
  case $1 in
    fifo) echo "fifo 0" ;;
    fifo_bypass) echo "fifo 1" ;;
    sjf_bypass) echo "sjf 1" ;;
    hrrn_bypass) echo "hrrn 1" ;;
    dag_bypass) echo "dag 1" ;;
    *) die "알 수 없는 run $1" ;;
  esac
}

step_run() {
  preflight
  require_pass "$SMOKE_DIR/$ID_SMOKE_CL" "$FA_DIR/$ID_SMOKE_FA"
  need_files "$ARR"
  local name pol byp rid cargs
  for name in "${NAMES[@]}"; do
    read -r pol byp <<<"$(args_of "$name")"
    rid=$(rid_of "$name")
    cargs="--expect-policy $pol --expect-bypass $byp --arrivals $ARR"
    [[ $name == fifo ]] || cargs="$cargs --baseline $BASE_RD"
    if [[ $name != fifo ]]; then
      [[ "$(state "$BASE_RD")" == "done" ]] || die "기준 run (fifo) 미통과: $BASE_RD"
    fi
    run_checked arrival "$FA_DIR" "$rid" "$cargs" \
      --arrival-file "$ARR" --arrival-scales "$SCALE" --modes B --order fixed \
      --set "t5_service.policy=$pol" --set "t5_service.memo_bypass=$([[ $byp == 1 ]] && echo true || echo false)" \
      --set t5_service.dag_alpha=0.1
  done
  status
  echo "본실험 5 run PASS -> bash $D/server/sched_main.sh report"
}

step_report() {
  local runs=() name
  for name in fifo_bypass fifo sjf_bypass hrrn_bypass dag_bypass; do
    [[ "$(state "$FA_DIR/$(rid_of "$name")")" == "done" ]] || die "미통과 run: $(rid_of "$name")"
    runs+=("$FA_DIR/$(rid_of "$name")")
  done
  "${P[@]}" $D/arrival_report.py "${runs[@]}" \
    --name "htmlp_q1_sched_${RUN_TAG}_fa${SCALE}_$(date +%Y%m%d_%H%M%S)"
}

step_analyze() {  # GPU 불필요, 기존 결과 읽기만
  local runs=() name tr=()
  for name in "${NAMES[@]}"; do  # 첫 run (fifo) 이 기준
    [[ "$(state "$FA_DIR/$(rid_of "$name")")" == "done" ]] || die "미통과 run: $(rid_of "$name")"
    runs+=("$FA_DIR/$(rid_of "$name")")
  done
  if [[ -f "$TRACE/summary.json" ]]; then
    tr=(--trace "$TRACE" --trace-concurrency 16)
  else
    echo "경고: trace 없음 ($TRACE) -> 시뮬레이션 비교 생략" >&2
  fi
  "${P[@]}" $D/analyze_fa.py "${runs[@]}" "${tr[@]}"     --name "htmlp_q1_sched_${RUN_TAG}_fa${SCALE}_diag_$(date +%Y%m%d_%H%M%S)"
  echo "공유: bash $D/server/sched_main.sh collect"
}

status() {
  for name in "${NAMES[@]}"; do
    printf '%-10s %s\n' "$(state "$FA_DIR/$(rid_of "$name")")" "$FA_DIR/$(rid_of "$name")"
  done
}

collect() {
  local out files
  out=results/c2_gating/share_sched_${RUN_TAG}_$(date +%Y%m%d_%H%M%S).tar.gz
  files=$(ls -d "$SMOKE_DIR/$ID_SMOKE_CL"/{summary.json,sched_check.md,sched_check.json,run_meta.json,plan.json} \
    "$FA_DIR"/htmlp_q1_sched_"${RUN_TAG}"_*/{summary.json,sched_check.md,sched_check.json,run_meta.json,plan.json} \
    "$FA_DIR"/htmlp_q1_sched_"${RUN_TAG}"_*/conds/*/summary.json \
    results/c2_gating/analysis/htmlp_q1_sched_"${RUN_TAG}"_*/* \
    "$ARR" "$ARR_SMOKE" 2>/dev/null || true)
  [[ -n "$files" ]] || die "묶을 파일 없음"
  # shellcheck disable=SC2086
  tar czf "$out" $files
  echo "$out"
}

case "${1:-}" in
  run) step_run ;;
  report) step_report ;;
  analyze) step_analyze ;;
  status) status ;;
  collect) collect ;;
  *) sed -n 2,22p "$0"; exit 1 ;;
esac
