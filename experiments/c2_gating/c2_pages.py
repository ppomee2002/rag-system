"""공식 CRAG external 페이지 문단 (test_page_loader) 재현 + 기록.

공식 (third_party/CRAG/scripts/external_knowledge_preparation.py, de7c296):
  visit_pages      검색 결과 상위 5개 ([:5]) 중 mode=wiki 면 link 에 "wikipedia" 가 있는 페이지만
  test_page_loader requests.get(url) -> BeautifulSoup(html, 'html.parser')
                   h1 이 없으면 [] / title = h1.text
                   모든 <p> 중 len(p.text) > 10 인 것 -> title + ': ' + p.text  (개수 제한 없음)
                   요청 실패 3회 -> []
  strips 가 모두 비면 snippet '; ' 결합 (T5 없음)
여기서는 같은 규칙으로 HTML 을 한 번 받아 문단 strip 을 기록하고 (page_cache.jsonl), 실행 때는
기록을 재생한다 (B/C/Cbn 이 같은 문단). 차이: 검색 엔진 (serper -> Tavily), 페이지 시점 (현재
Wikipedia), User-Agent (Wikimedia 정책상 필요, 내용에는 영향 없음).
"""

from __future__ import annotations

import hashlib
import os
import time

import requests

DEFAULT_UA = "c2-gating-replay-cache/0.1 (research; python-requests)"


def official_page_strips(html: str) -> tuple[list[str] | None, dict]:
    """공식 test_page_loader 의 파싱 부분. 반환 (strips, info). h1 없으면 ([], ...)."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    ps = soup.find_all("p")
    if h1 is None:
        return [], {"reason": "no_h1", "n_p": len(ps)}
    title = h1.text
    strips = [title + ": " + p.text for p in ps if len(p.text) > 10]
    return strips, {"title": title, "n_p": len(ps), "n_p_kept": len(strips)}


def fetch_official(url: str, timeout: float = 180.0, tries: int = 3, session=None) -> dict:
    """공식처럼 최대 3회 시도. 실패하면 strips=[] (공식 return [])."""
    s = session or requests.Session()
    ua = os.environ.get("WIKI_USER_AGENT", DEFAULT_UA)
    t0 = time.perf_counter()
    err, resp = None, None
    for _ in range(tries):
        try:
            resp = s.get(url, timeout=timeout, headers={"User-Agent": ua})
            break
        except (requests.exceptions.RequestException, ValueError) as e:
            err = f"{type(e).__name__}: {e}"[:300]
    latency = time.perf_counter() - t0
    row = {"url": url, "latency": latency, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if resp is None:
        return {**row, "status": "fetch_failed", "error": err, "strips": []}
    row["http_status"] = resp.status_code
    html = resp.text
    row["html_sha16"] = hashlib.sha256(html.encode("utf-8", "replace")).hexdigest()[:16]
    strips, info = official_page_strips(html)
    # 공식은 HTTP 상태를 보지 않는다 (오류 페이지도 h1/<p> 가 있으면 문단). 그대로 두고 상태만 기록
    return {**row, "status": "ok", **info, "strips": strips}
