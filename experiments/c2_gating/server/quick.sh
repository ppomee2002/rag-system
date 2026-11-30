#!/usr/bin/env bash
# C2 gating — html_p (공식 test_page_loader 문단) 기준 최소 smoke + Quick Go/No-go (예비, 반복 1)
# 서버, 사용자 실행 (Claude 는 서버에 접속하지 않음). s1 (raw_lines) 결과는 읽기만 하고 덮어쓰지 않는다.
# 새 결과는 모두 htmlp_ 접두 (page_cache / diag_external / workload_sets / controlled_replay/{smoke,quick}).
#
# 사용: bash experiments/c2_gating/server/quick.sh <step>
#   pages-s1    s1 smoke web 기록 (22문항) 의 wikipedia URL -> 공식 규칙 HTML <p> 기록    [CPU, 인터넷]
#   diag        raw_lines vs html_p strip 수·중복·예상 시간 (s1_base 실측과 대조)           [CPU]
#   smoke-sets  s1 smoke 12문항 -> 판정별 2문항 (6, seed 42)                                [CPU]
#   smoke       html_p, 6문항, B/C/Cbn x c=1,4, memo on + memo_verify, smoke_check        [vLLM]
#   gate        html_p smoke 통과 확인
#   sets        Mid 200 -> action 비율 유지 중첩 집합 q20 ⊂ q32 ⊂ q48 ⊂ q64 (seed 42)      [CPU]
#   web         q64 중 web 기록 없는 질문만 Tavily 기록                                   [vLLM]
#   pages       그 web 기록의 wikipedia 페이지 기록 (이미 받은 URL 건너뜀)                 [CPU, 인터넷]
#   estimate    html_p 기준 소요 시간 추정 (HIGH_N 문항)                                   [CPU]
#   high        B/C/Cbn x c=16 x HIGH_N 문항 (기본 64)                                     [vLLM]
#   low         B/C/Cbn x c=1 x 20 문항                                                     [vLLM]
#   report      Q1~Q4 판정 (있는 run 만으로)
#   collect     공유 파일 묶기
set -euo pipefail
cd "$(dirname "$0")/../../.."

TAG=${TAG:-q1}
HIGH_N=${HIGH_N:-64}
MODE_A_CONFIG=experiments/official_crag/configs/mode_a_llama2_7b_tp2.yaml
SCORES=results/official_crag/mode_a/score/20261126_072612
CRAG_PREDS=results/official_crag/mode_a/generate_crag/20261127_023204
T5_GPU=${T5_GPU:-1}              # T5 물리 GPU (공유 = vLLM 과 같은 GPU, 분리 = 다른 GPU)
RUN_SUFFIX=${RUN_SUFFIX:-}        # quick run id 접미사 (배치·반복 분리, 기본 없음 = 기존 id)
C2_EXTRA_ARGS=${C2_EXTRA_ARGS:-}  # run.py 추가 인자 (예: --placement-label separated --set ...)
D=experiments/c2_gating
X=(uv run --extra crag --extra official python)
OVER=$D/configs/html_p.yaml
REF=results/c2_gating/mode_a_ref/s1
MID=results/c2_gating/workload_sets/s1_ratio200/mid.txt
S1_BASE=results/c2_gating/controlled_replay/smoke/s1_base       # 읽기 전용 (중단된 run)
WEB_SMOKE=results/c2_gating/web_cache/s1_smoke/web_cache.jsonl  # 읽기 전용
WEB_Q=results/c2_gating/web_cache/htmlp_${TAG}/web_cache.jsonl
PAGES_S1=results/c2_gating/page_cache/htmlp_s1/page_cache.jsonl
PAGES_Q=results/c2_gating/page_cache/htmlp_${TAG}/page_cache.jsonl
SMOKE_SET=results/c2_gating/workload_sets/htmlp_s1_quick/q6.txt
SMOKE_RUN=results/c2_gating/controlled_replay/smoke/htmlp_s1_smoke
QS=results/c2_gating/workload_sets/htmlp_${TAG}_quick
QUICK=results/c2_gating/controlled_replay/quick
HIGH_ID=htmlp_${TAG}_c16_q${HIGH_N}${RUN_SUFFIX}
LOW_ID=htmlp_${TAG}_c1_q20${RUN_SUFFIX}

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
print(("PASS " if r["all_ok"] else "FAIL ") + sys.argv[1], *bad[:20], sep="\n  - ")
sys.exit(0 if r["all_ok"] else 1)
EOF
}
web_args() {
  local a=(--web-cache "$WEB_SMOKE" --page-cache "$PAGES_S1")
  [[ -f "$WEB_Q" ]] && a+=(--web-cache "$WEB_Q")
  [[ -f "$PAGES_Q" ]] && a+=(--page-cache "$PAGES_Q")
  echo "${a[@]}"
}
run_c2() {  # $1 purpose  $2 run_id  $3 indices  $4 concurrency  $5.. 추가 인자
  need_env CRAG_EVALUATOR_PATH VLLM_API_KEY
  vllm_up
  local purpose=$1 rid=$2 idx=$3 conc=$4; shift 4
  L=$(latest_launch); echo "vLLM launch 기록: $L"
  CUDA_VISIBLE_DEVICES=$T5_GPU "${X[@]}" $D/run.py --mode-a-config $MODE_A_CONFIG --overlay $OVER \
    --reference-scores $SCORES --reference-preds $CRAG_PREDS --answers "$(answers)" \
    $(web_args) --indices-file "$idx" --purpose "$purpose" --run-id "$rid" \
    --modes B,C,Cbn --concurrency "$conc" --repeats 1 --order shuffled --vllm-launch-meta "$L" \
    --set t5_service.memo=true $C2_EXTRA_ARGS "$@"
  uv run python $D/smoke_check.py "results/c2_gating/controlled_replay/$purpose/$rid" || true
}

case "${1:-}" in
pages-s1)
  "${X[@]}" $D/prefetch_pages.py --web-cache "$WEB_SMOKE" --name htmlp_s1
  ;;
diag)
  "${X[@]}" $D/diag_external.py --web-cache "$WEB_SMOKE" --page-cache "$PAGES_S1" --scores $SCORES \
    --smoke-cond "$S1_BASE/conds/00_B_c1_r0" --name "htmlp_s1_$(date +%H%M%S)"
  ;;
smoke-sets)
  uv run python $D/make_quick_sets.py --mid "$S1_BASE/plan.json" --scores $SCORES --sizes 6 \
    --name htmlp_s1
  ;;
smoke)
  run_c2 smoke htmlp_s1_smoke "$SMOKE_SET" 1,4 --set t5_service.memo_verify=true
  ;;
gate)
  smoke_ok "$SMOKE_RUN"
  ;;
sets)
  uv run python $D/make_quick_sets.py --mid "$MID" --scores $SCORES --sizes 20,32,48,64 \
    --name "htmlp_${TAG}"
  ;;
web)
  need_env VLLM_API_KEY
  vllm_up
  "${X[@]}" $D/prefetch_web.py --mode-a-config $MODE_A_CONFIG --indices-file "$QS/q64.txt" \
    --skip-cache "$WEB_SMOKE" --include-warmup 10 --name "htmlp_${TAG}"
  ;;
pages)
  "${X[@]}" $D/prefetch_pages.py --web-cache "$WEB_Q" --skip-cache "$PAGES_S1" --name "htmlp_${TAG}"
  ;;
estimate)
  "${X[@]}" $D/estimate_quick.py --scores $SCORES --page-text html_p $(web_args) \
    --indices-file "$QS/q20.txt" --indices-file "$QS/q${HIGH_N}.txt" --c16 "$QS/q${HIGH_N}.txt" \
    --calib-run "$S1_BASE" --out "results/c2_gating/analysis/htmlp_${TAG}_estimate.json"
  ;;
high)
  smoke_ok "$SMOKE_RUN" || { echo "html_p smoke 미통과 -> 실행 안 함"; exit 1; }
  run_c2 quick "$HIGH_ID" "$QS/q${HIGH_N}.txt" 16
  ;;
low)
  smoke_ok "$SMOKE_RUN" || { echo "html_p smoke 미통과 -> 실행 안 함"; exit 1; }
  run_c2 quick "$LOW_ID" "$QS/q20.txt" 1
  ;;
report)
  runs=()
  for r in "$QUICK/$LOW_ID" "$QUICK/$HIGH_ID"; do [[ -f "$r/summary.json" ]] && runs+=("$r"); done
  [[ ${#runs[@]} -gt 0 ]] || { echo "quick run 없음"; exit 1; }
  uv run python $D/quick_report.py "${runs[@]}" --name "htmlp_${TAG}_quick_$(date +%H%M%S)"
  ;;
collect)
  out=results/c2_gating/share_htmlp_${TAG}_$(date +%Y%m%d_%H%M%S).tar.gz
  files=$(ls -d results/c2_gating/page_cache/htmlp_*/manifest.json \
    results/c2_gating/diag_external/htmlp_*/{report.md,summary.json} \
    results/c2_gating/workload_sets/htmlp_*/manifest.json \
    results/c2_gating/analysis/htmlp_${TAG}_estimate.json results/c2_gating/analysis/htmlp_${TAG}_quick_*/* \
    $SMOKE_RUN/{summary.json,smoke_report.md,run_meta.json} \
    $QUICK/htmlp_${TAG}_*/{summary.json,smoke_report.md,run_meta.json,plan.json} 2>/dev/null || true)
  tar czf "$out" $files
  echo "$out"; tar tzf "$out"
  ;;
*)
  sed -n 2,19p "$0"; exit 1 ;;
esac
