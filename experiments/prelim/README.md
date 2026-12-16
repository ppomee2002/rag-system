# 예비 실험: CRAG 최적화 vs Vanilla RAG 최적화 방향 검증 (브랜치 `exp/prelim-direction`)

목적은 새 알고리즘을 완성하는 것이 아니다. 기존 코드와 결과를 재사용해 두 방향 중 어느 쪽에 실제 개선 여지가 있는지 빠르게 확인한다.
기존 실험 코드는 수정하지 않았다. 결과는 `results/prelim/` 아래에만 쓰고, 이미 있는 폴더는 덮어쓰지 않는다.

| 파일 | 내용 | GPU |
|---|---|---|
| `fixed_k.py` | Vanilla RAG Fixed-K (K=1,3,5,10): 기존 Contriever top-10 을 재생하고 앞 K 개만 사용 | vLLM (LLaMA2-7B TP2) |
| `analyze_fixed_k.py` | K별 집계, 회귀·개선, Oracle A/B, 검색 특징 회귀 예측 (LR/RF), Adaptive-k, 그래프 1~4 | 없음 |
| `crag_cost.py` | 기존 C2 trace: T5 forward·중복·분기별 비용, memo bypass vs FIFO (sim), speculation 측정·Oracle (ideal / sim), 그래프 5~7 | 없음 |
| `analyze_fk_detail.py` | 16 패턴, K 전이 (McNemar exact, paired bootstrap), 최초 정답 K, TTFT·토큰·truncation, 점수-정답, Adaptive-k (EMNLP 2025), Oracle vs Fixed, 빈 문서 subset, 출력 품질, 첫 답변 보조평가 | 없음 |
| `policy_fk.py` | Top-5 점수 특징으로 gain/loss/unchanged 3-class OOF 예측, 효용 기반 K 선택 정책 (S={1,3,5}, {1,3,5,10}), 비용 가중 (lam 사전 고정), Random K (같은 비용), Adaptive-k, Oracle | 없음 |
| `diag_fixed_k.py` | 검색 점수 null 원인·파싱·ctxs 대조 진단 (읽기 전용) | 없음 |
| `inventory.py` | results/ 의 실측 run (T5 정책·memo) / 시뮬레이션 결과 구분 목록 (읽기 전용) | 없음 |
| `fk_common.py`, `fk_scores.py`, `prelim_plot.py` | 입력·표본·결과 병합, 점수 feature set (null 대체 없음)·첫 답변·Adaptive-k 규칙, 그래프 스타일 | - |

## 기존 코드와의 대응 (확인한 사실)

- 기존 Vanilla RAG 는 `experiments/official_crag/mode_a.py generate --method rag` 이다. 생성 모델 설정은 `configs/mode_a_llama2_7b_tp2.yaml` (LLaMA2-7B fp16, TP2, completions API, temperature 0, top_p 1, max_tokens 100, prompt `v3_2024_10`), 평가는 `official_match` 다. 기준 run 은 `results/official_crag/mode_a/generate_rag/20261126_093945` (rag 705/1399, `c2_gating/resolve_mode_a.py` DEFAULTS).
- 검색 결과는 `third_party/CRAG/data/popqa/test_popqa.txt` 의 질문당 10문서 (Self-RAG Contriever ctxs[:10]) 다. **이 파일에는 문서 ID 와 점수가 없다.** `fixed_k.py` 는 정답 파일 (`popqa_longtail_w_gs.jsonl`) 행에 `ctxs` 가 있고 본문이 test_popqa 문서와 맞을 때만 id/score 를 기록한다. 그렇지 않으면 null 로 남긴다 (`run_meta.json` 의 `doc_id_score_available`).
- Fixed-K 는 K 마다 `rag_paragraph(passages, n_docs=K)` 를 쓴다. 기존 함수와 같고, K=10 이면 기존 RAG prompt 와 같다.
- Internal refinement 중복의 원인 (코드 확인): 공식 `selection` 모드에서는 `extract_strips(psg) == [psg]` 이다. 따라서 internal refinement 는 grading 과 **같은 10문서**를 다시 채점한다. 이것은 공식 알고리즘의 의미이며 구현 오류가 아니다. 입력 차이는 두 가지다. (1) grading 은 `normalize_passage` + truncation 없음, (2) refinement 는 `[sep]` 분할 + truncation=True + 4단어 미만 규칙이다. 512 토큰을 넘는 문서는 truncation 때문에 텐서가 달라진다. 수치 확인은 `check_memo.py` 결과로 한다 (`crag_cost.py --check-memo`).

## 서버 실행 순서

```bash
git fetch && git checkout exp/prelim-direction && git pull
source results/c2_gating/mode_a_ref/<run>/ref.env          # ANSWERS (resolve_mode_a 결과)

# [GPU] 1. Fixed-K (vLLM LLaMA2-7B TP2 를 먼저 띄운다)
CUDA_VISIBLE_DEVICES=0,1 python scripts/server/launch_vllm.py \
  --profile experiments/official_crag/configs/mode_a_llama2_7b_tp2.yaml
uv run python experiments/prelim/fixed_k.py --smoke --answers $ANSWERS          # 20 요청
uv run python experiments/prelim/fixed_k.py --answers $ANSWERS --n 100 --ks 1,3,5,10 --run-id fk100
#   중단 시: --resume results/prelim/fixed_k/fk100   (실패 행도 다시 시도)
#   표본 확대: --n 300 --run-id fk300 (같은 seed 면 질문 집합이 다름. 100 과 겹치게 하려면 별도 run 으로 비교)

# [CPU] 2. Fixed-K 분석
uv run python experiments/prelim/analyze_fixed_k.py results/prelim/fixed_k/fk100 --name fk100

# [CPU] 3. 기존 CRAG trace 분석 (기존 run 폴더 그대로. conds/ 가 있는 run 폴더들)
uv run python experiments/prelim/crag_cost.py \
  --runs results/c2_gating/controlled_replay/quick/<memo on run 들> \
  [--runs-alt memo_off=<memo off run 들,쉼표>] \
  [--check-memo results/c2_gating/check_memo/<ts>] --name crag_cost
```

- 한 `--runs` 묶음 안에서는 (mode, concurrency) 셀이 겹치면 안 된다 (`quick_report.load_cells` 규칙). 반복 run 은 따로 분석한다.
- 묶음 안의 run 들은 `t5_service` 설정 (memo, batch_size) 이 같아야 한다.

## 기존 fk500 결과 분석 (GPU 없음, 결과 파일 수정 없음)

```bash
git pull
R=results/prelim/fixed_k/fk500
uv run python experiments/prelim/diag_fixed_k.py $R --answers $ANSWERS --name fk500_diag      # 점수 null 원인·파싱 대조
uv run python experiments/prelim/analyze_fixed_k.py $R --name fk500_v2                      # 기존 이름과 겹치면 실패 (덮어쓰지 않음)
uv run python experiments/prelim/analyze_fk_detail.py $R --name fk500_detail
uv run python experiments/prelim/policy_fk.py $R --name fk500_policy
```

검색 점수 null 처리: 앞에서부터 연속 유효 점수 m 개 (m=1,3,5,10) 가 있는 질문만 해당 feature set 에 쓴다. null 은 대체하지 않고 제외 사유 (`score_null_at_rank<r>_<empty_doc|nonempty_doc>`) 와 함께 보고한다.
`run_meta.doc_id_score_available` 은 문서 ID 존재만 센 값이라 점수 null 을 반영하지 않는다 (실행 코드는 수정하지 않음; `diag_fixed_k.py` S2 를 볼 것).

## CRAG trace (기존 결과)

```bash
uv run python experiments/prelim/inventory.py --find 284,517,163,616,165,562,313.5       # 실측 / 시뮬레이션 구분
uv run python experiments/prelim/crag_cost.py --runs <conds/ 가 있는 run> [--runs-alt memo_off=<run>]   [--check-memo results/c2_gating/check_memo/<ts>] --name crag_cost
```

## 예상 실행 시간 (추정, 실측 아님)

| 단계 | 추정 | 근거 |
|---|---|---|
| Fixed-K smoke | 2~5분 | 20 요청 + warmup, vLLM 이미 실행 중일 때 |
| Fixed-K 100 x 4K | 15~40분 | 요청당 2~6초로 가정 (A2 TP2, 입력 최대 약 3.5k 토큰, 출력 ≤100). smoke 의 `gen=` 값으로 다시 계산 |
| analyze_fixed_k | < 2분 | RF 300 trees x 5-fold x 3 task |
| crag_cost | 셀당 수 초 | sim_sched 2~4 회 / 셀 |

## 결과 형식

- `results/prelim/fixed_k/<run>/rows.jsonl`: (질문, K) 단위. `retrieval_latency=null`, `e2e_includes_retrieval=false` 로, 검색 재생이라 retrieval 시간이 빠져 있음을 표시한다. `ttft` 는 stream 일 때만 측정된다 (`--no-stream` 이면 null). `input_tokens` / `output_tokens` 는 vLLM usage 값이다. `prompt_truncated_client=false` 이고 `exceeds_context` 는 서버 max_model_len 기준이다.
- `k10_check.json`: K=10 행과 기존 Vanilla RAG run 을 같은 질문끼리 비교한다 (prediction / prompt token / llm 설정).
- `results/prelim/analysis/<name>/`: `report.md`, `summary.json` 또는 `cost.json`, CSV, `fig*.png`.
- 결과가 없는 항목은 그래프를 만들지 않는다. 예를 들어 검색 점수가 없으면 예측 분석은 `no_features` 로만 보고한다.

## 해석 규칙

- Oracle A/B 는 정답을 보고 고른 사후 기준이므로 배포할 수 없다. Oracle latency 는 고른 K 의 측정값을 재조합한 추정 (동시 1) 이며, 동시 요청 환경의 성능이 아니다.
- `crag_cost` 의 표기: [측정] = trace 값, [sim] = sim_sched (T5 queue 만 모델링, vLLM 경합 미반영), [추정] = 재조합. Oracle speculation 은 경합을 무시한 ideal 계산과 sim 을 따로 보고한다.
- 예측 분석에서 소수 클래스가 8 미만이면 모델을 학습하지 않고 표본 수와 불균형만 보고한다.
