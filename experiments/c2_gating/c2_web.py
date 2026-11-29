"""MODE A 용 web 기록 재생 (같은 web evidence + 기록된 지연, 취소 가능).

기록 (`prefetch_web.py`): rag.retrieval.web_cache.RecordingWebSearch 의 web_cache.v2 행
(query_id = MODE A index, Tavily include_raw_content=True -> raw_response 에 페이지 원문).

재생: query_id 로 찾는다 (이번 실행의 rewrite 출력이 기록과 달라도 같은 질문은 같은 결과 ->
조건 간 web evidence 동일, 일치 여부는 rewrite_matched 로 기록). 지연은 `cancel.wait(latency)` 로
흉내내므로 speculative web 을 취소하면 즉시 끝난다 (실제 외부 호출을 중간에 끊는 것과 같은 효과로
간주. 외부 API 비용은 이미 발생했다고 보고 '낭비 web 시간' 에 기록).

외부 refinement 입력 (공식 external_knowledge_preparation.py): 검색 상위 5개 결과 중 wikipedia
페이지의 문단 ("제목: 문단", 10자 초과). `page_text` 로 고른다:
  raw_lines  Tavily raw_content 를 줄 단위로 나눔 (s1 smoke 까지의 기존 동작). 공식과 다름: 목록·표·
             참고문헌·내비게이션 줄이 모두 strip 이 된다.
  html_p     공식 test_page_loader 와 같은 규칙 (HTML h1 제목 + len(p.text) > 10 인 <p>, 개수 제한
             없음) 으로 기록한 strip (prefetch_pages.py -> --page-cache). page_latency=recorded 면
             기록된 page fetch 지연 합을 web 지연 뒤에 더한다 (공식은 페이지를 순서대로 방문).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

from rag.retrieval.web_cache import read_jsonl
from rag.types import Document

PAGE_TEXT = ("raw_lines", "html_p")


@dataclass
class WebResult:
    status: str  # ok | empty | miss | cancelled
    docs: list[Document] = field(default_factory=list)  # 문단 소스 (페이지)
    snippet_docs: list[Document] = field(default_factory=list)  # 문단이 없을 때 공식 fallback
    latency: float = 0.0
    recorded_query: str | None = None
    rewrite_matched: bool | None = None
    n_results: int = 0
    n_kept: int = 0


class WebReplay:
    def __init__(
        self,
        paths: list[str | Path],
        latency_mode: str = "recorded",
        wikipedia_only: bool = True,
        top_k: int = 5,
        latency_scale: float = 1.0,
        page_text: str = "raw_lines",
        page_cache: list[str | Path] | None = None,
        page_latency: str = "recorded",
    ):
        if latency_mode not in ("recorded", "zero"):
            raise ValueError("web.latency_mode: recorded | zero")
        if page_text not in PAGE_TEXT:
            raise ValueError(f"web.page_text: {PAGE_TEXT}")
        if page_latency not in ("recorded", "zero"):
            raise ValueError("web.page_latency: recorded | zero")
        if page_text == "html_p" and not page_cache:
            raise ValueError("page_text=html_p 에는 --page-cache (prefetch_pages.py 결과) 필요")
        self.latency_mode = latency_mode
        self.wikipedia_only = wikipedia_only
        self.top_k = top_k
        self.latency_scale = latency_scale
        self.page_text = page_text
        self.page_latency = page_latency
        self.paths = [str(p) for p in paths]
        self.page_paths = [str(p) for p in page_cache or []]
        self.rows: dict[str, dict] = {}
        for p in self.paths:
            for r in read_jsonl(p):
                if r.get("query_id") is not None:
                    self.rows.setdefault(str(r["query_id"]), r)  # 첫 기록
        self.pages: dict[str, dict] = {}
        for p in self.page_paths:
            for r in read_jsonl(p):
                self.pages.setdefault(r["url"], r)
        self.lock = threading.Lock()
        self.hits = 0
        self.misses: list[str] = []

    def describe(self) -> dict:
        return {
            "paths": self.paths,
            "n_records": len(self.rows),
            "latency_mode": self.latency_mode,
            "latency_scale": self.latency_scale,
            "wikipedia_only": self.wikipedia_only,
            "top_k": self.top_k,
            "key": "query_id (MODE A index)",
            "page_text": self.page_text,
            "page_cache": self.page_paths,
            "n_pages_cached": len(self.pages),
            "page_latency": self.page_latency,
        }

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": len(self.misses), "miss_ids": self.misses[:50]}

    def recorded_latency(self, query_id: str) -> float | None:
        r = self.rows.get(str(query_id))
        return None if r is None else float(r["latency"])

    def missing_pages(self, query_id: str) -> list[str]:
        """html_p 에서 page cache 에 없는 wikipedia URL (실행 전 점검)."""
        row = self.rows.get(str(query_id))
        if row is None or self.page_text != "html_p":
            return []
        return [u for u in wiki_urls(row, self.top_k) if u not in self.pages]

    def docs_for(self, query_id: str):
        """(페이지 문서, snippet 문서, 결과 수, page fetch 지연 합). 기록 없으면 None."""
        row = self.rows.get(str(query_id))
        if row is None:
            return None
        cache = self.pages if self.page_text == "html_p" else None
        return page_docs(row, self.top_k, self.wikipedia_only, cache)

    def lookup(self, query_id: str, query: str, cancel: threading.Event) -> WebResult:
        row = self.rows.get(str(query_id))
        if row is None:
            with self.lock:
                self.misses.append(str(query_id))
            return WebResult("miss")
        with self.lock:
            self.hits += 1
        docs, snippets, n, page_s = self.docs_for(query_id)
        latency = float(row["latency"])
        if self.page_latency == "recorded":
            latency += page_s
        latency *= self.latency_scale
        if self.latency_mode == "recorded" and latency > 0 and cancel.wait(latency):
            return WebResult("cancelled", latency=latency)
        if cancel.is_set():
            return WebResult("cancelled", latency=latency)
        return WebResult(
            "ok" if (docs or snippets) else "empty",
            docs,
            snippets,
            latency,
            row.get("query"),
            (row.get("query") or "").strip() == query.strip(),
            n,
            len(docs),
        )


def raw_results(row: dict, top_k: int) -> list[dict]:
    raw = (row.get("raw_response") or {}).get("results")
    if raw is None:  # raw_response 없는 기록: docs (content) 만
        raw = [
            {
                "url": d["id"],
                "title": (d.get("metadata") or {}).get("title", ""),
                "content": d["text"],
            }
            for d in row.get("docs") or []
        ]
    return raw[:top_k]


def wiki_urls(row: dict, top_k: int = 5) -> list[str]:
    """공식 visit_pages: 상위 5개 결과 중 wikipedia 링크 (순서 유지)."""
    return [
        r.get("url") or ""
        for r in raw_results(row, top_k)
        if "wikipedia.org" in (r.get("url") or "")
    ]


def page_docs(row: dict, top_k: int, wikipedia_only: bool, pages_cache: dict | None = None):
    """web_cache.v2 행 -> (페이지 문서, snippet 문서, 결과 수, page fetch 지연 합).

    pages_cache (html_p) 가 주어지면 페이지 문서는 공식 test_page_loader strip 을 metadata
    `official_strips` 로 갖는다 (fetch 실패·h1 없음 = strip 0 = 공식 return [])."""
    raw = raw_results(row, top_k)
    pages, snippets, page_s = [], [], 0.0
    for r in raw:
        url = r.get("url") or ""
        meta = {"title": r.get("title") or "", "url": url, "source": "web"}
        snippets.append(Document(url, r.get("content") or "", meta))
        if wikipedia_only and "wikipedia.org" not in url:
            continue
        if pages_cache is not None:
            pc = pages_cache.get(url)
            if pc is None:
                raise KeyError(f"page cache 에 없는 URL: {url}")
            page_s += float(pc.get("latency") or 0.0)
            strips = list(pc.get("strips") or [])
            if strips:
                pages.append(
                    Document(
                        url,
                        "\n".join(strips),
                        {**meta, "official_strips": strips, "page_status": pc.get("status")},
                    )
                )
            continue
        body = r.get("raw_content") or r.get("content") or ""
        if body:
            pages.append(Document(url, body, meta))
    return pages, snippets, len(raw), page_s
