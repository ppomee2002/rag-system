"""Fixed-K 예비 실험 공통: 입력 (MODE A 와 같은 PopQA 1,399 + Contriever top-10), 표본, 결과 읽기.

입력은 MODE A generate --method rag 와 같은 파일·같은 함수를 쓴다.
  질문·문서     third_party/CRAG/data/popqa/test_popqa.txt (load_official_queries, 질문당 10줄)
  문단          rag.crag_official.generation.rag_paragraph(passages, n_docs=K)  (K=10 == 기존 RAG)
  정답          Self-RAG popqa_longtail_w_gs.jsonl (attach_answers, 위치+질문 문자열 일치)
  문서 ID/점수  test_popqa.txt 에는 없다. 정답 파일 행에 `ctxs` (Self-RAG Contriever 결과) 가 있으면
                앞 10개의 id / score 를 쓰고, 문서 본문이 test_popqa 의 passage 와 맞는지 질문마다
                검사해 `ctx_alignment` 로 남긴다. 없거나 맞지 않으면 null (임의로 만들지 않는다).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from rag.crag_official import source
from rag.crag_official.official_data import load_official_queries

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPO = ROOT / "third_party" / "CRAG"
RESULTS_SUB = "prelim/fixed_k"
# resolve_mode_a.py DEFAULTS 와 같은 기준 run (LLaMA2-7B TP2, v3 prompt, rag 705 / 1399)
REFERENCE_RAG_PREDS = "results/official_crag/mode_a/generate_rag/20261126_093945"
REFERENCE_CONFIG = "experiments/official_crag/configs/mode_a_llama2_7b_tp2.yaml"


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _norm(s: str) -> str:
    return " ".join((s or "").split())


def ctx_alignment(passage: str, ctx: dict) -> str:
    """test_popqa passage 와 Self-RAG ctx 본문 비교 결과."""
    p, t = _norm(passage), _norm(ctx.get("text", ""))
    title = _norm(ctx.get("title", ""))
    if not p and not t:
        return "empty_both"
    if p == t:
        return "exact"
    if title and p == _norm(f"{title} {t}"):
        return "title_text"
    if p and t and (p in t or t in p):
        return "contains"
    return "mismatch"


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_inputs(repo: str | Path, answers: str | Path) -> list[dict]:
    """질문별 입력 + 정답 + (있으면) 문서 id / 점수.

    정답 파일은 위치·질문 문자열이 모두 같아야 한다."""
    d = Path(repo) / "data" / "popqa"
    queries = load_official_queries(d / "test_popqa.txt", source.OFFICIAL_NDOCS, d / "sources")
    rows = read_jsonl(answers)
    if len(rows) != len(queries):
        raise ValueError(f"정답 파일 {len(rows)} 행 != 질문 {len(queries)}")
    out = []
    for q, r in zip(queries, rows, strict=True):
        if r.get("question") != q.question:
            raise ValueError(f"정답 파일 질문 불일치 index {q.index}")
        ans = r.get("answers")
        if ans is None and "possible_answers" in r:
            ans = r["possible_answers"]
            ans = json.loads(ans) if isinstance(ans, str) else ans
        if isinstance(ans, str):
            ans = [ans]
        ctxs = (r.get("ctxs") or [])[: source.OFFICIAL_NDOCS]
        if len(ctxs) == len(q.passages):
            align = [ctx_alignment(p, c) for p, c in zip(q.passages, ctxs, strict=True)]
            ok = all(a != "mismatch" for a in align)
            ids = [str(c.get("id")) if c.get("id") is not None else None for c in ctxs]
            scores = [_float(c.get("score")) for c in ctxs]
        else:
            align, ok, ids, scores = None, False, None, None
        out.append(
            {
                "index": q.index,
                "question_id": str(r["id"]) if "id" in r else str(q.index),
                "question": q.question,
                "answers": [str(a) for a in (ans or [])],
                "passages": q.passages,
                "doc_sha1": [hashlib.sha1(p.encode("utf-8")).hexdigest()[:12] for p in q.passages],
                # ctx 가 test_popqa 문서와 모두 맞을 때만 id / 점수를 쓴다
                "doc_ids": ids if ok else None,
                "retrieval_scores": scores if ok else None,
                "ctx_alignment": align,
                "ctx_source": "answers_file.ctxs" if ok else None,
            }
        )
    return out


def sample_indices(n_total: int, n: int, seed: int) -> list[int]:
    """seed 고정 비복원 추출 (정렬). 같은 (n, seed) 면 항상 같은 질문."""
    n = min(n, n_total)
    return sorted(random.Random(seed).sample(range(n_total), n))


def build_order(indices: list[int], ks: list[int], order: str, seed: int) -> list[tuple[int, int]]:
    """실행 순서. sequential: 질문 순 x K 순 / shuffled: (질문, K) 쌍 전체를 seed 로 섞음 /
    shuffled_k: 질문 순서는 유지하고 질문 안의 K 순서만 섞음."""
    rng = random.Random(seed * 1009 + 17)
    if order == "sequential":
        return [(i, k) for i in indices for k in ks]
    if order == "shuffled":
        pairs = [(i, k) for i in indices for k in ks]
        rng.shuffle(pairs)
        return pairs
    if order == "shuffled_k":
        out = []
        for i in indices:
            kk = list(ks)
            rng.shuffle(kk)
            out += [(i, k) for k in kk]
        return out
    raise ValueError(f"order: sequential | shuffled | shuffled_k (got {order})")


def warmup_indices(n_total: int, exclude: list[int], n: int, seed: int) -> list[int]:
    ex = set(exclude)
    perm = list(range(n_total))
    random.Random(seed * 31 + 7).shuffle(perm)
    return [i for i in perm if i not in ex][:n]


def final_rows(run_dir: str | Path) -> list[dict]:
    """rows.jsonl 의 (question_index, K) 별 최종 행.

    성공 행이 있으면 마지막 성공 행, 없으면 마지막 행."""
    best: dict[tuple[int, int], dict] = {}
    for r in read_jsonl(Path(run_dir) / "rows.jsonl"):
        key = (r["question_index"], r["K"])
        prev = best.get(key)
        if prev is None or r.get("error") is None or prev.get("error") is not None:
            best[key] = r
    return [best[k] for k in sorted(best)]


def done_keys(run_dir: str | Path) -> set[tuple[int, int]]:
    p = Path(run_dir) / "rows.jsonl"
    if not p.exists():
        return set()
    return {(r["question_index"], r["K"]) for r in final_rows(run_dir) if r.get("error") is None}
