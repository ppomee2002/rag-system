#!/usr/bin/env bash
# C2 gating — Quick Go/No-go (예비, 반복 1). smoke.sh 이후 단계. 완료된 단계 (prep/t5mem/probe/web/smoke)
# 는 다시 실행하지 않고 그 결과를 읽는다. (서버, 사용자 실행. Claude 는 서버에 접속하지 않음)
#
# 사용: bash experiments/c2_gating/server/quick.sh <step>
#   gate      smoke 두 run 의 smoke_report.json all_ok 확인 (memo 적용 조건)          [GPU 불필요]
#   sets      Mid 200 -> action 비율 유지 q20 ⊂ q64 (seed 42)                          [GPU 불필요]
#   web       q64 + warmup 후보 중 web 기록 없는 질문만 Tavily 기록 (s1_smoke 재사용)   [vLLM 실행 중]
#   estimate  실측 T5 시간 + web 문단 수 (+ smoke s1_base 보정) 로 소요 시간·차이 추정  [GPU 불필요]
#   high      B/C/Cbn x c=16, q64, memo on                                               [vLLM 실행 중]
#   low       B/C/Cbn x c=1,  q20, memo on                                               [vLLM 실행 중]
#   report    Q1~Q4 판정 리포트 (있는 run 만으로도 동작)
#   collect   공유할 작은 파일 묶기
# 권장 순서: gate -> sets -> web -> estimate -> high -> low -> report  (시간 부족 시 high 만 하고 report)
set -euo pipefail
cd "$(dirname "$0")/../../.."

TAG=${TAG:-q1}
SMOKE_TAG=${SMOKE_TAG:-s1}
MODE_A_CONFIG=experiments/official_crag/configs/mode_a_llama2_7b_tp2.yaml
SCORES=results/official_crag/mode_a/score/20261126_072612
CRAG_PREDS=results/official_crag/mode_a/generate_crag/20261127_023204
T5_GPU=1
D=experiments/c2_gating
X=(uv run --extra crag --extra official python)
REF=results/c2_gating/mode_a_ref/$SMOKE_TAG
MID=results/c2_gating/workload_sets/${SMOKE_TAG}_ratio200/mid.txt
SMOKE_DIR=results/c2_gating/controlled_replay/smoke
WEB_SMOKE=results/c2_gating/web_cache/${SMOKE_TAG}_smoke/web_cache.jsonl
WEB_Q=results/c2_gating/web_cache/${TAG}_quick/web_cache.jsonl
QS=results/c2_gating/workload_sets/${TAG}_quick
QUICK=results/c2_gating/controlled_replay/quick
HIGH_ID=${TAG}_c16_q64
LOW_ID=${TAG}_c1_q20

need_env() {
  local miss=0
  for v in "$@"; do [[ -n "${!v:-}" ]] || { echo "환경변수 $v 필요"; miss=1; }; done
  return $miss
}
answers() { source "$REF/ref.env"; echo "$ANSWERS"; }
latest_launch() { ls -t ~/crag_logs/vllm_llama2_7b_fp16_tp2_fcfs_*_launch.json 2>/dev/null | head -1; }
vllm_up() {
  curl -sf -H "Authorization: Bearer ${VLLM_API_KEY:-}" http://127.0.0.1:8000/v1/models >/dev/null \
    || { echo "vLLM (127.0.0.1:8000) 응답 없음"; exit 1; }
}
smoke_ok() {
  python3 - "$1" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1] + "/smoke_report.json"))
bad = [c["check"] for c in r["checks"] if not c["ok"]]
print(("PASS " if r["all_ok"] else "FAIL ") + sys.argv[1], *bad[:10], sep="\n  - ")
sys.exit(0 if r["all_ok"] else 1)
EOF
}
web_args() {
  local a=(--web-cache "$WEB_SMOKE")
  [[ -f "$WEB_Q" ]] && a+=(--web-cache "$WEB_Q")
  echo "${a[@]}"
}
run_quick() {  # $1 run_id  $2 indices  $3 concurrency
  need_env CRAG_EVALUATOR_PATH VLLM_API_KEY
  vllm_up
  smoke_ok "$SMOKE_DIR/${SMOKE_TAG}_base" && smoke_ok "$SMOKE_DIR/${SMOKE_TAG}_memo_verify" \
    || { echo "smoke 미통과 -> quick 실행 안 함"; exit 1; }
  L=$(latest_launch); echo "vLLM launch 기록: $L"
  CUDA_VISIBLE_DEVICES=$T5_GPU "${X[@]}" $D/run.py --mode-a-config $MODE_A_CONFIG \
    --reference-scores $SCORES --reference-preds $CRAG_PREDS --answers "$(answers)" \
    $(web_args) --indices-file "$2" --purpose quick --run-id "$1" \
    --modes B,C,Cbn --concurrency "$3" --repeats 1 --order shuffled --vllm-launch-meta "$L" \
    --set t5_service.memo=true --set t5_service.memo_verify=false
  uv run python $D/smoke_check.py "$QUICK/$1" || true   # 같은 정합성 검사 (오류·누수·precondition 등)
}

case "${1:-}" in
gate)
  smoke_ok "$SMOKE_DIR/${SMOKE_TAG}_base"; smoke_ok "$SMOKE_DIR/${SMOKE_TAG}_memo_verify"
  python3 -c "import json;s=json.load(open('$SMOKE_DIR/${SMOKE_TAG}_memo_verify/summary.json'));\
print('memo mismatch', sum(c['t5']['memo_mismatch'] for c in s['conditions'].values()))"
  ;;
sets)
  uv run python $D/make_quick_sets.py --mid "$MID" --scores $SCORES --sizes 20,64 --name "$TAG"
  ;;
web)
  need_env VLLM_API_KEY
  vllm_up
  "${X[@]}" $D/prefetch_web.py --mode-a-config $MODE_A_CONFIG --indices-file "$QS/q64.txt" \
    --skip-cache "$WEB_SMOKE" --include-warmup 10 --name "${TAG}_quick"
  ;;
estimate)
  "${X[@]}" $D/estimate_quick.py --scores $SCORES $(web_args) \
    --indices-file "$QS/q20.txt" --indices-file "$QS/q64.txt" --c16 "$QS/q64.txt" \
    --calib-run "$SMOKE_DIR/${SMOKE_TAG}_base" --out "results/c2_gating/analysis/${TAG}_estimate.json"
  ;;
high) run_quick "$HIGH_ID" "$QS/q64.txt" 16 ;;
low)  run_quick "$LOW_ID" "$QS/q20.txt" 1 ;;
report)
  runs=()
  for r in "$QUICK/$LOW_ID" "$QUICK/$HIGH_ID"; do [[ -f "$r/summary.json" ]] && runs+=("$r"); done
  [[ ${#runs[@]} -gt 0 ]] || { echo "quick run 없음"; exit 1; }
  uv run python $D/quick_report.py "${runs[@]}" --name "${TAG}_quick_$(date +%H%M%S)"
  ;;
collect)
  out=results/c2_gating/share_${TAG}_quick_$(date +%Y%m%d_%H%M%S).tar.gz
  files=$(ls -d $QS/manifest.json results/c2_gating/web_cache/${TAG}_quick/manifest.json \
    results/c2_gating/analysis/${TAG}_estimate.json results/c2_gating/analysis/${TAG}_quick_*/* \
    $QUICK/${TAG}_*/{summary.json,smoke_report.md,run_meta.json,plan.json} 2>/dev/null || true)
  tar czf "$out" $files
  echo "$out"; tar tzf "$out"
  ;;
*)
  sed -n 2,14p "$0"; exit 1 ;;
esac
