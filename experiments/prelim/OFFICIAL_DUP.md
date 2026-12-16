# 공식 CRAG selection 모드: Grading 과 Internal Refinement 의 중복 연산 검증

기준 저장소는 `HuskyInSalt/CRAG` commit `de7c2961ae624a1483a138c5798e1f6d0c4fb0e0` (`rag.crag_official.source.OFFICIAL_COMMIT`) 이다.
원본은 이 레포에 복사하지 않았다 (라이선스 없음). 서버의 `third_party/CRAG` 에 `fetch_official.py` 로 받아 둔다.
아래 줄 번호는 2026-12-16 에 raw 파일을 직접 읽어 센 값이다. ±1 줄 오차가 있을 수 있으니 서버에서 아래 "검증 명령" 으로 다시 확인한다.

## 1. 원본 코드 위치

| 역할 | 파일 | 함수 / 줄 | 핵심 |
|---|---|---|---|
| 데이터 생성 | `scripts/data_process.py` | popqa 분기 L89-105 (L95) | 문서 = `c["text"]`, 줄바꿈·탭은 공백으로 바꾼다. 질문-문서 쌍 파일 (`test_popqa.txt`) 과 `retrieved_psgs` (`' [sep] '` 결합) 가 **같은 문자열**에서 만들어진다 |
| Grading | `scripts/CRAG_Inference.py` | `inference()` L151-172 | L159-162: `... [SEP]` 로 끝나는 빈 문서는 모델 없이 -1.0. L165: `tokenizer(c, return_tensors="pt", padding="max_length", max_length=512)` 로 **truncation 인자가 없다**. L166-170: forward 후 logit |
| 판정 | 같은 파일 | `process_flag()` L174-196 | 문서별 flag 를 계산하고, 질문 단위로 2 가 있으면 correct, 1 이 있으면 ambiguous, 아니면 incorrect |
| Strip 분해 | `scripts/internal_knowledge_preparation.py` | `extract_strips_from_psg()` L11-56 | **L55-56: `selection` 이면 `[psg]`** (문서 하나가 그대로 strip 하나) |
| Internal refinement | 같은 파일 | `knowledge_refinement()` L58-88 | L61: selection 이면 `top_n = 3`. L72-79: `select_relevants(...)` 호출. L96-97: `--decompose_mode` 기본값 `selection` |
| Strip 채점 | `scripts/utils.py` | `select_relevants()` L273-298 | L278-280: 4단어 미만은 -1.0 (모델 없음). L282: `query + " [SEP] " + p`. L283: `tokenizer(..., padding="max_length", truncation=True, max_length=512)`. L284-290: forward, 예외가 나면 -1.0. L293-298: 점수 내림차순 상위 top_n 을 `'; '` 로 결합 |
| 사용 | `scripts/CRAG_Inference.py` | `main()` L245-258 | 저자가 미리 만든 `ref/correct` 등의 같은 줄을 판정에 따라 고른다 |

관찰: `scripts/` 에 `.sh` 파일이 없다 (raw URL 이 404). 기존 문서가 인용한 `run_crag_inference.sh` 는 저장소의 다른 위치에 있을 수 있으니 서버에서 `find third_party/CRAG -name "*.sh"` 로 확인한다.

## 2. 현재 구현과의 대응

| 공식 | 현재 구현 | 차이 |
|---|---|---|
| `inference()` grading | `rag.crag_official.t5_service.OfficialRules.submit_documents` (`normalize_passage` 후 `truncation=False`, 빈 문서 -1.0) | 없음 (테스트로 대조: `test_rules_match_official_evaluator`) |
| `extract_strips_from_psg(selection)` | `rag.crag_official.refinement.extract_strips` (`selection` -> `[psg]`) | 없음 |
| `select_relevants` | `refinement.select_relevants` + `OfficialRules.submit_strips` (`truncation=True`, 4단어 미만 -1.0, 오류 -1.0) | 없음 |
| refinement 입력 문서 | `official_passages_from_line(retrieved_psgs_line(passages))` (`[sep]` 분할, 앞뒤 공백 유지) | 공식과 같다 |
| **실행 구조** | 공식은 **오프라인 스크립트 두 개**다. refinement 는 1,399문항 **전부**에 대해 미리 계산해 `ref/correct` 로 저장하고, grading 은 별도 프로세스 (`CRAG_Inference.py`) 에서 한다 | 온라인 구현 (C2) 은 판정 뒤 **Correct / Ambiguous 에서만** refinement 를 실행한다. 공식 오프라인 비용은 질문당 grading 10 + refinement 10 forward. 온라인에서는 Correct·Ambiguous 만 두 번 계산한다 |
| 모델 로딩 | 공식은 두 프로세스에서 각각 로드한다 (refinement 는 `output_hidden_states=True`, 기본 device 는 `cuda:0` vs `cuda`) | C2 는 같은 프로세스에서 runner 하나 (같은 가중치·dtype·device) 를 쓴다. `output_hidden_states` 는 logit 을 바꾸지 않는다 |

**결론:** 중복은 공식 알고리즘의 의미 (selection = 문서 단위 재채점) 그대로이며 구현 오류가 아니다. knowledge strip 분할 때문에 생긴 것도 아니다 (selection 은 분할하지 않는다).

## 3. 같은 입력이 생기는 정확한 조건 (문서 d, 같은 요청)

다음을 모두 만족하면 grading 쌍과 refinement 쌍의 **input_ids (padding 포함) 가 같다**.
1. grading 에서 모델이 채점한다: 빈 문서가 아니다.
2. refinement 에서 모델이 채점한다: `len(p.split()) >= 4`.
3. **토큰 길이가 512 이하다.** 이 경우 grading (truncation 없음) 과 refinement (truncation=True) 가 같은 512 padding 텐서가 된다.
4. 두 문자열의 차이가 공백뿐이다: grading 은 `normalize_passage` 로 앞뒤 공백을 없애고, refinement 는 `[sep]` 분할로 앞뒤 공백 1칸이 남는다. 같은 T5 SentencePiece 정규화가 연속·앞뒤 공백을 접으므로 ids 가 같다.
   서버 검증 값은 `check_memo.py` 의 `same_tensor` (`same_text` 와는 구분) 다.

attention mask 는 ids 가 정한다 (오른쪽 padding, 앞 `n_tokens` 개가 1, `T5PairRunner.forward`). ids 가 같고 모델·dtype·device·batch 구성 (batch_size=1, 또는 같은 512 길이끼리 묶음) 이 같으면 forward 입력 전체가 같다.

## 4. 재사용할 수 없는 경우

| 조건 | 이유 | 비용 |
|---|---|---|
| 토큰 > 512 | grading 텐서는 길이 >512 (padding 만, 자르지 않음). refinement 는 512 로 잘린다. 입력과 점수가 다르다 | 두 번 모두 forward |
| 빈 문서 | 양쪽 다 규칙 -1.0 | forward 없음 (중복 비용 0) |
| 1~3 단어 문서 | grading 만 forward 하고 refinement 는 규칙 -1.0 | 중복 아님 |
| refinement forward 예외 | 공식은 -1.0 (bare except) | 드묾 |
| Incorrect 판정 | internal refinement 를 실행하지 않는다 (온라인) | - |
| 다른 요청 | memo 범위가 요청 단위다 (`T5Service._memo[request_id]`) | 같은 문서라도 재사용하지 않는다 |
| batch_size > 1 | 같은 ids 라도 batch 구성이 다르면 부동소수 결과가 비트 단위로 다를 수 있다 | `memo_verify` 로 확인 |

## 5. 캐싱 (memo) 시 기존 결과 보존

- 같은 ids 면 같은 점수다 (같은 runner, 결정적 forward). `select_relevants` 는 점수 내림차순 안정 정렬이므로 순위와 refinement 텍스트가 같다.
  검증 방법은 `check_memo.py --forward` 다. 판정 규칙은 same_tensor 문서 점수 비트 일치, `memo_mismatch=0`, memo 적용 refinement 텍스트·순위가 전 문항에서 일치해야 한다 (`memo_decision`).
- **C2 Controlled Replay 에서는 refinement 결과가 generation 입력에 들어가지 않는다** (저자 `ref/*` 를 사용, `c2_gating/README.md` 표). 따라서 memo 는 정확도에 영향이 없고 비용에만 영향을 준다. Runtime E2E 에서는 evidence 에 들어가므로 위 검증이 필요하다.
- MODE A 공식 재현 정확도 (705 / 769) 는 저자 `ref/*` 파일을 쓰므로 memo 와 무관하다.
- 주의: `memo_verify=true` run 은 hit 도 다시 forward 한다 (`n_forward` 에 포함). 이 run 의 시간은 memo 절감이 아니다.

## 6. 서버 검증 명령 (읽기 전용)

```bash
cd third_party/CRAG && git rev-parse HEAD        # de7c2961ae624a1483a138c5798e1f6d0c4fb0e0 인지
grep -n 'selection\|def extract_strips_from_psg\|top_n\|select_relevants\|decompose_mode' scripts/internal_knowledge_preparation.py
grep -n 'def select_relevants\|split()) < 4\|\[SEP\]\|truncation\|max_length\|except' scripts/utils.py
grep -n 'def inference\|endswith(.\[SEP\].)\|tokenizer(c\|max_length\|def process_flag' scripts/CRAG_Inference.py
grep -n 'popqa\|replace(.\\n.\|\[sep\]\|\[SEP\]' scripts/data_process.py
find . -name "*.sh" | xargs grep -n "decompose_mode\|threshold\|ndocs" 2>/dev/null
cd -
# 수치 검증 (기존 결과): 같은 텐서 비율·원인·forward 비트 일치
ls results/c2_gating/check_memo/
python -c "import json,sys; s=json.load(open(sys.argv[1])); print(json.dumps({k:s[k] for k in ('tokenization','forward','memo_decision') if k in s}, indent=1, ensure_ascii=False))" results/c2_gating/check_memo/<ts>/summary.json
```

`check_memo` 결과가 없으면 다음을 실행한다 (토큰화만 하므로 GPU 가 필요 없다. `--forward` 를 붙일 때만 T5 GPU 를 쓴다):
`uv run --extra crag --extra official python experiments/c2_gating/check_memo.py --mode-a-config experiments/official_crag/configs/mode_a_popqa.yaml`
