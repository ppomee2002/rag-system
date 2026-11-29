"""web 기록 (prefetch_web.py) 의 Wikipedia 결과 페이지를 공식 test_page_loader 규칙으로
한 번 받아 기록.

    uv run --extra crag --extra official python experiments/c2_gating/prefetch_pages.py \
        --web-cache results/c2_gating/web_cache/s1_smoke/web_cache.jsonl --name s1_pages
-> results/c2_gating/page_cache/<name>/{page_cache.jsonl, manifest.json}
페이지 선택은 c2_web.page_docs 와 같다 (상위 top_k=5, wikipedia_only). 이미 기록된 URL 은
--skip-cache 로 건너뛴다. 실행 때 web.page_text=html_p + --page-cache 로 재생.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import read_jsonl  # noqa: E402
from c2_pages import DEFAULT_UA, fetch_official  # noqa: E402
from c2_web import wiki_urls  # noqa: E402

from rag.telemetry.run_meta import JsonlWriter, create_run_dir, git_info, write_new  # noqa: E402


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-cache", action="append", required=True)
    ap.add_argument("--skip-cache", action="append", default=[])
    ap.add_argument("--name", required=True)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--sleep", type=float, default=0.2, help="요청 간 간격 (Wikipedia 부하 배려)")
    a = ap.parse_args(argv)
    urls: dict[str, list[str]] = {}
    for p in a.web_cache:
        for r in read_jsonl(p):
            for u in wiki_urls(r, a.top_k):
                urls.setdefault(u, []).append(str(r.get("query_id")))
    done = {r["url"] for p in a.skip_cache for r in read_jsonl(p)}
    todo = [u for u in urls if u not in done]
    d = create_run_dir("c2_gating/page_cache", "results", a.name)
    w = JsonlWriter(d / "page_cache.jsonl")
    sess = requests.Session()
    stats = {"ok": 0, "fetch_failed": 0, "no_h1": 0, "n_strips": 0}
    t0 = time.perf_counter()
    for k, u in enumerate(todo):
        row = fetch_official(u, session=sess)
        row["query_ids"] = urls[u]
        w.write(row)
        stats[row["status"]] = stats.get(row["status"], 0) + 1
        stats["no_h1"] += row.get("reason") == "no_h1"
        stats["n_strips"] += len(row["strips"])
        if k % 20 == 0:
            print(f"{k + 1}/{len(todo)} {u} -> {len(row['strips'])} strips", flush=True)
        time.sleep(a.sleep)
    manifest = {
        "rule": "공식 test_page_loader: h1 title + <p> (len(p.text) > 10), 제한 없음",
        "web_cache": a.web_cache,
        "n_urls": len(urls),
        "n_fetched": len(todo),
        "skipped": len(urls) - len(todo),
        "stats": stats,
        "user_agent": DEFAULT_UA + " (WIKI_USER_AGENT 로 교체 가능)",
        "wall_seconds": time.perf_counter() - t0,
        "git": git_info(),
    }
    write_new(d / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
