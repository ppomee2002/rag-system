#!/usr/bin/env bash
# T5 정책 GPU smoke (서버, 사용자 실행). 본실험 (sched_main.sh) 전에 통과해야 한다.
#
# 사용: bash experiments/c2_gating/server/sched_smoke.sh <step>
#   cl      closed-loop: q6, B, concurrency 4, HRRN + memo bypass
#           판정: 오류·누수·선행조건·정책/bypass 기록·smoke_check + 기존 FIFO smoke (htmlp_s1_smoke) 와
#                 같은 문항의 판정·score·evidence·prompt 일치
#   fa-set  fixed-arrival smoke 용 arrival 부분집합 (htmlp_q1_B_c16 의 앞 FA_SMOKE_N=6 개)   [CPU]
#   fa      fixed-arrival: 위 6 요청, B, scale 0 과 1, HRRN + memo bypass
#           판정: 위 + 예정 순서·시각, admission delay <= ADM_MAX(0.5s), 원 trace 판정과 일치
#   all     cl -> fa-set -> fa (하나라도 실패하면 즉시 중단)
#   status  smoke 판정 상태
# 환경: CRAG_EVALUATOR_PATH, VLLM_API_KEY, vLLM 실행 중. 변수: RUN_TAG(s1) T5_GPU(1) ADM_MAX(0.5)
# 결과: results/c2_gating/controlled_replay/{smoke,arrival}/htmlp_q1_sched_<RUN_TAG>_smoke_*
#       각 run 의 sched_check.md (PASS/FAIL), 기존 결과는 덮어쓰지 않음.
set -euo pipefail
# shellcheck source=sched_lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/sched_lib.sh"

step_cl() {
  preflight
  need_files "$SMOKE_SET"
  local base=()
  if [[ -f "$FIFO_SMOKE/summary.json" ]]; then
    base=(--baseline "$FIFO_SMOKE")
  else
    echo "경고: 기존 FIFO smoke 없음 ($FIFO_SMOKE) -> baseline 비교 생략" >&2
  fi
  run_checked smoke "$SMOKE_DIR" "$ID_SMOKE_CL" \
    "--expect-policy hrrn --expect-bypass 1 --require-all-actions --require-smoke-check ${base[*]}" \
    --indices-file "$SMOKE_SET" --modes B --concurrency 4 --order fixed \
    --set t5_service.policy=hrrn --set t5_service.memo_bypass=true
}

step_fa_set() {
  need_files "$ARR"
  if [[ -f "$ARR_SMOKE" ]]; then
    echo "== arrival 부분집합 있음: $ARR_SMOKE"
  else
    "${P[@]}" $D/make_arrivals.py --subset-of "$ARR" --first "$FA_SMOKE_N" --name "$ARR_SMOKE_NAME"
  fi
  "${P[@]}" - "$ARR_SMOKE" "$ARR" <<'EOF'
import hashlib, json, sys
a = json.load(open(sys.argv[1]))
want = hashlib.sha256(open(sys.argv[2], "rb").read()).hexdigest()
got = a["source"].get("subset_of_sha256")
if got != want:
    sys.exit(f"부분집합의 원본 sha256 불일치 ({got} != {want}) -> FA_SMOKE_N 또는 파일 확인")
offs = [x["offset_s"] for x in a["arrivals"]]
print(f"   {a['n']} 요청, span {offs[-1]:.1f}s, index {[x['index'] for x in a['arrivals']]}")
EOF
}

step_fa() {
  preflight
  require_pass "$SMOKE_DIR/$ID_SMOKE_CL"
  need_files "$ARR_SMOKE"
  run_checked arrival "$FA_DIR" "$ID_SMOKE_FA" \
    "--expect-policy hrrn --expect-bypass 1 --arrivals $ARR_SMOKE" \
    --arrival-file "$ARR_SMOKE" --arrival-scales 0,1 --modes B --order fixed \
    --set t5_service.policy=hrrn --set t5_service.memo_bypass=true
}

status() {
  for rd in "$SMOKE_DIR/$ID_SMOKE_CL" "$FA_DIR/$ID_SMOKE_FA"; do
    printf '%-10s %s\n' "$(state "$rd")" "$rd"
  done
}

case "${1:-}" in
  cl) step_cl ;;
  fa-set) step_fa_set ;;
  fa) step_fa ;;
  all) step_cl; step_fa_set; step_fa; status; echo "smoke 전체 PASS -> bash $D/server/sched_main.sh run" ;;
  status) status ;;
  *) sed -n 2,17p "$0"; exit 1 ;;
esac
