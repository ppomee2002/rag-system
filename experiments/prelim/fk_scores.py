# ruff: noqa: E501
"""Fixed-K 분석용 검색 점수 / 출력 보조 함수 (실행 코드 fixed_k.py 와 결과 파일은 바꾸지 않는다).

점수 null 처리 원칙: null 을 0 이나 다른 값으로 대체하지 않는다. feature set 은 앞에서부터 연속으로 유효한
점수 개수 (valid prefix) 가 m 이상인 질문만 쓴다 (m = 1, 3, 5, 10). 제외 사유를 질문별로 남긴다.
"""

from __future__ import annotations

import math
import re

import numpy as np

from rag.crag_official import source
from rag.crag_official.generation import official_match

FEATURE_SETS = (1, 3, 5, 10)


def _valid(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def valid_prefix(scores) -> int:
    if not scores:
        return 0
    n = 0
    for x in scores:
        if not _valid(x):
            break
        n += 1
    return n


def score_reason(q: dict, m: int) -> str | None:
    """feature set top-m 을 만들 수 없는 이유 (가능하면 None)."""
    s = q.get("retrieval_scores")
    if s is None:
        return "no_scores (ctx 정렬 실패 또는 ctxs 없음)"
    p = valid_prefix(s)
    if p >= m:
        return None
    words = q.get("doc_words") or []
    empty = p < len(words) and words[p] == 0
    return f"score_null_at_rank{p + 1}_" + ("empty_doc" if empty else "nonempty_doc")


def features_prefix(q: dict, m: int) -> dict | None:
    """앞 m 개 유효 점수만 쓰는 특징 (null 대체 없음). 불가능하면 None."""
    if score_reason(q, m) is not None:
        return None
    s = [float(x) for x in q["retrieval_scores"][:m]]
    a = np.array(s)
    f = {"top1": s[0]}
    for j in (2, 3, 5, 10):
        if j <= m:
            f[f"top1_top{j}"] = s[0] - s[j - 1]
    if m >= 2:
        gaps = [s[i] - s[i + 1] for i in range(m - 1)]
        g = int(np.argmax(gaps))
        z = a - a.max()
        p = np.exp(z) / np.exp(z).sum()
        f.update(
            score_mean=float(a.mean()),
            score_std=float(a.std()),
            score_min=float(a.min()),
            max_adj_gap=gaps[g],
            max_adj_gap_pos=g + 1,
            score_entropy=float(-(p * np.log(p + 1e-300)).sum()),
        )
    dw = np.array(q.get("doc_words") or [0], dtype=float)
    f.update(
        question_words=q.get("question_words") or 0,
        doc_words_mean=float(dw.mean()),
        doc_words_std=float(dw.std()),
        top1_doc_words=float(dw[0]),
        n_empty_docs=int((dw == 0).sum()),
    )
    return f


def availability(qinfo: dict, qs: list[int]) -> dict:
    """질문 집합의 feature set 별 유효 수와 제외 사유."""
    out = {}
    for m in FEATURE_SETS:
        reasons: dict[str, int] = {}
        for i in qs:
            r = score_reason(qinfo.get(i, {}), m)
            if r:
                reasons[r] = reasons.get(r, 0) + 1
        out[f"top{m}"] = {
            "n_total": len(qs),
            "n_valid": len(qs) - sum(reasons.values()),
            "excluded": reasons,
        }
    return out


# ---------------------------------------------------------------- output quality / first answer
JUNK_PATTERNS = {
    "comment": re.compile(r"\bcomment", re.I),
    "question_marker": re.compile(r"\bquestion\s*:", re.I),
    "instruction_marker": re.compile(r"\binstruction\s*:", re.I),
    "documents_marker": re.compile(r"\bdocuments?\s*:", re.I),
    "answer_marker": re.compile(r"\banswer\s*:", re.I),
    "note_marker": re.compile(r"\bnote\s*:", re.I),
    "hash_header": re.compile(r"#{2,}"),
}


def _clean(raw: str) -> str:
    for t in source.CONTROL_TOKENS:
        raw = raw.replace(t, "")
    return raw.replace("</s>", "").replace("<|endoftext|>", "")


def first_answer(raw: str | None) -> str:
    """원 출력의 첫 번째 비어 있지 않은 줄 (보조 평가용; 공식 postprocess 는 줄바꿈을 지우고 전체를 이어 붙임)."""
    for line in _clean(raw or "").split("\n"):
        if line.strip():
            return line.strip()
    return ""


def output_flags(raw: str | None) -> dict:
    t = _clean(raw or "")
    lines = [x for x in t.split("\n") if x.strip()]
    flags = {k: bool(p.search(t)) for k, p in JUNK_PATTERNS.items()}
    flags["multi_line"] = len(lines) > 1
    flags["empty"] = not lines
    return flags


def aux_match(raw: str | None, gold: list[str]) -> int:
    return official_match(first_answer(raw), gold)


# ---------------------------------------------------------------- Adaptive-k (Taguchi et al., EMNLP 2025)
def adaptive_k(scores: list[float], buffer: int = 5, tail: float = 0.1) -> dict:
    """공식 retriever.py (largest_gap) 와 같은 규칙. 반환 count = 넣을 문서 수."""
    s = sorted(scores, reverse=True)  # find_threshold 는 내림차순 입력을 요구 (오름차순이면 뒤집음)
    n = len(s)
    gaps = [s[k] - s[k + 1] for k in range(n - 1)]
    cut_tail = int((n - 1) * tail)
    cand = gaps[: len(gaps) - cut_tail] if cut_tail else gaps
    j = max(
        range(len(cand)), key=lambda k: (cand[k], -k)
    )  # 첫 번째 최대 (torch.argmin(diff) 와 같음)
    return {
        "gap_index": j,
        "above_gap": j + 1,
        "count": min(n, j + 1 + buffer),
        "tail_cut": cut_tail,
    }
