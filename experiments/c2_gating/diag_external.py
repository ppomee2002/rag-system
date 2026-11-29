"""External refinement workload 진단 (CPU, GPU·vLLM 불필요).

기록된 web 질문마다 두 방식의 strip 수를 나란히 센다.
  raw_lines  s1 까지의 방식 (Tavily raw_content 줄, 10자 초과)
  html_p     공식 test_page_loader (HTML h1 + len(p.text)>10 인 <p>), prefetch_pages.py 기록
T5 에 실제로 들어가는 pair = 4단어 이상 strip (공식: 4단어 미만은 -1, forward 없음). memo (같은 요청
안 같은 텐서) 를 켜면 같은 문자열은 한 번만 -> unique 도 센다. smoke run 의 cond 폴더를 주면 실제
external_refine job 의 n_pairs 와 대조한다 (raw_lines 계산이 실측과 맞는지).

    uv run --extra crag --extra official python experiments/c2_gating/diag_external.py \
        --web-cache results/c2_gating/web_cache/s1_smoke/web_cache.jsonl \
        --page-cache results/c2_gating/page_cache/htmlp_s1/page_cache.jsonl \
        --scores results/official_crag/mode_a/score/20261126_072612 \
        --smoke-cond results/c2_gating/controlled_replay/smoke/s1_base/conds/00_B_c1_r0 \
        --name htmlp_s1
-> results/c2_gating/diag_external/<name>/{report.md, per_query.jsonl, summary.json}
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import read_jsonl, reference_actions  # noqa: E402
from c2_metrics import pct  # noqa: E402
from c2_web import WebReplay, wiki_urls  # noqa: E402

from rag.crag_official import source  # noqa: E402
from rag.crag_official.refinement import web_strips  # noqa: E402
from rag.telemetry.run_meta import JsonlWriter, create_run_dir, write_new  # noqa: E402

# 사용자 보고 실측 (서버, 2026-11-29). 추정에만 사용
PAIR_S = 0.462  # refinement pair 당 (memo 검증 403.15s / 872)
GRADING_S = 4.305  # s1_base B c1 요청당 grading busy
INTERNAL_S_MEMO = 403.15 / 100  # memo 적용 internal refinement 요청당
SLOWDOWN = 1.505  # probe: generator 와 동시 실행 시 T5
MID = {"correct": 0.55, "ambiguous": 59 / 200, "incorrect": 31 / 200}

LINE_KIND = (
    ("heading", re.compile(r"^\s*#")),
    ("table", re.compile(r"^\s*\|")),
    ("list", re.compile(r"^\s*([-*•+]|\d+[.)])\s")),
    ("image_or_link", re.compile(r"^\s*!?\[")),
    ("citation", re.compile(r"^\s*(\^|\[\d+\]|Retrieved |Archived from)")),
)


def line_kind(line: str) -> str:
    for k, rx in LINE_KIND:
        if rx.search(line):
            return k
    return "other"


def counts(strips: list[str]) -> dict:
    elig = [s for s in strips if len(s.split()) >= source.SHORT_STRIP_MIN_WORDS]
    return {
        "strips": len(strips),
        "pairs": len(elig),
        "pairs_unique": len(set(elig)),
        "duplicates": len(elig) - len(set(elig)),
    }


def dist(xs) -> dict:
    xs = [x for x in xs if x is not None]
    return {
        "n": len(xs),
        "mean": sum(xs) / len(xs) if xs else None,
        "p50": pct(xs, 0.5),
        "p95": pct(xs, 0.95),
        "max": max(xs) if xs else None,
        "sum": sum(xs) if xs else 0,
    }


def quick_estimate(mean_pairs_nc: float, sizes=(32, 48, 64)) -> dict:
    """Mid 비율, c=16, T5-bound 가정의 조건당·3조건 시간 (추정)."""
    x = mean_pairs_nc * PAIR_S
    w = GRADING_S + (MID["correct"] + MID["ambiguous"]) * INTERNAL_S_MEMO + (1 - MID["correct"]) * x
    out = {"t5_per_request_s": w, "ext_per_noncorrect_s": x, "c16": {}}
    for n in sizes:
        lo, hi = n * w, n * w * SLOWDOWN
        out["c16"][n] = {
            "per_condition_min": [lo / 60, hi / 60],
            "three_min": [3 * lo / 60, 3 * hi / 60],
        }
    c1 = (
        GRADING_S
        + (MID["correct"] + MID["ambiguous"]) * INTERNAL_S_MEMO
        + (1 - MID["correct"]) * (x + 3)
        + 3
    )
    out["c1_20q_three_min"] = (
        3 * (20 + 3) * c1 / 60
    )  # 측정 20 + warmup 3, rewrite·web 3s, gen 3s 가정
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-cache", action="append", required=True)
    ap.add_argument("--page-cache", action="append", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--smoke-cond", default=None, help="s1 smoke cond 폴더 (실제 job 과 대조)")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--name", required=True)
    ap.add_argument("--output-dir", default="results")
    a = ap.parse_args(argv)
    ref = reference_actions(a.scores)
    raw = WebReplay(a.web_cache, page_text="raw_lines", top_k=a.top_k)
    html = WebReplay(a.web_cache, page_text="html_p", page_cache=a.page_cache, top_k=a.top_k)
    actual = {}
    if a.smoke_cond:
        for j in read_jsonl(Path(a.smoke_cond) / "t5_jobs.jsonl"):
            if j["kind"] == "external_refine":
                actual[j["request_id"]] = actual.get(j["request_id"], 0) + j["n_pairs"]
    d = create_run_dir("c2_gating/diag_external", a.output_dir, a.name)
    w = JsonlWriter(d / "per_query.jsonl")
    rows, kinds = [], Counter()
    page_status = Counter()
    for qid in sorted(raw.rows, key=lambda x: int(x)):
        row = raw.rows[qid]
        urls = wiki_urls(row, a.top_k)
        rp, _, n_res, _ = raw.docs_for(qid)
        rs, _ = web_strips(rp)
        for p in rp:
            for line in p.text.split("\n"):
                if len(line) > 10:
                    kinds[line_kind(line)] += 1
        miss = html.missing_pages(qid)
        if miss:
            hc, page_s, st = None, None, ["not_fetched"] * len(miss)
        else:
            hp, _, _, page_s = html.docs_for(qid)
            hs, _ = web_strips(hp)
            hc = counts(hs)
            st = []
            for u in urls:
                pc = html.pages[u]
                st.append(
                    "fetch_failed"
                    if pc["status"] != "ok"
                    else "no_h1"
                    if pc.get("reason") == "no_h1"
                    else "empty_p"
                    if not pc["strips"]
                    else "ok"
                )
        page_status.update(st)
        idx = int(qid)
        r = {
            "index": idx,
            "action": (ref.get(idx) or {}).get("action"),
            "n_results": n_res,
            "n_wiki_pages": len(urls),
            "raw_lines": counts(rs),
            "html_p": hc,
            "page_status": st,
            "page_fetch_s": page_s,
            "smoke_actual_pairs": actual.get(f"q{idx}"),
        }
        w.write(r)
        rows.append(r)

    def col(method, key, only_nc=False):
        return [
            (r[method] or {}).get(key)
            for r in rows
            if r[method] is not None and (not only_nc or r["action"] != "correct")
        ]

    match = [
        r["smoke_actual_pairs"] == r["raw_lines"]["pairs"]
        for r in rows
        if r["smoke_actual_pairs"] is not None
    ]
    summ = {
        "n_queries": len(rows),
        "page_status": dict(page_status),
        "raw_line_kinds": dict(kinds),
        "raw_lines": {
            k: dist(col("raw_lines", k)) for k in ("strips", "pairs", "pairs_unique", "duplicates")
        },
        "html_p": {
            k: dist(col("html_p", k)) for k in ("strips", "pairs", "pairs_unique", "duplicates")
        },
        "raw_lines_noncorrect_pairs_unique": dist(col("raw_lines", "pairs_unique", True)),
        "html_p_noncorrect_pairs_unique": dist(col("html_p", "pairs_unique", True)),
        "page_fetch_s": dist([r["page_fetch_s"] for r in rows]),
        "smoke_actual_vs_raw_pairs": {"n": len(match), "equal": sum(match)},
        "assumptions": {
            "pair_s": PAIR_S,
            "grading_s": GRADING_S,
            "internal_s_memo": INTERNAL_S_MEMO,
            "slowdown": SLOWDOWN,
            "mid_ratio": MID,
        },
    }
    nc = summ["html_p_noncorrect_pairs_unique"]["mean"]
    summ["quick_estimate_html_p"] = quick_estimate(nc) if nc is not None else None
    summ["ext_time_per_request_s"] = {
        m: {
            k: (v * PAIR_S if v is not None else None)
            for k, v in summ[f"{m}_noncorrect_pairs_unique"].items()
            if k in ("mean", "p50", "p95", "max")
        }
        for m in ("raw_lines", "html_p")
    }
    write_new(d / "summary.json", json.dumps(summ, indent=2, ensure_ascii=False))
    text = render(rows, summ, a.name)
    write_new(d / "report.md", text)
    print(text)
    print(f"saved -> {d}")
    return d


def f(x, nd=1):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render(rows, s, name) -> str:
    L = [
        f"# External refinement workload 진단 — {name}",
        "",
        "pairs = T5 forward 대상 (4단어 이상 strip), unique = memo 적용 시. 시간 = pairs x "
        f"{PAIR_S}s (추정).",
        "",
        "| index | action | wiki pages | page 상태 | raw strips | raw pairs (uniq) | "
        "html_p strips | "
        "html_p pairs (uniq) | smoke 실제 pairs |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        rl, hp = r["raw_lines"], r["html_p"] or {}
        L.append(
            f"| q{r['index']} | {r['action']} | {r['n_wiki_pages']} | "
            f"{','.join(r['page_status']) or '-'} | "
            f"{rl['strips']} | {rl['pairs']} ({rl['pairs_unique']}) | {f(hp.get('strips'))} | "
            f"{f(hp.get('pairs'))} ({f(hp.get('pairs_unique'))}) | {f(r['smoke_actual_pairs'])} |"
        )
    L += [
        "",
        "## 분포 (전체 질문)",
        "",
        "| 방식 | 지표 | mean | p50 | p95 | max | 합 |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in ("raw_lines", "html_p"):
        for k, v in s[m].items():
            L.append(
                f"| {m} | {k} | {f(v['mean'])} | {f(v['p50'])} | {f(v['p95'])} | "
                f"{f(v['max'])} | {f(v['sum'])} |"
            )
    L += ["", "## Ambiguous/Incorrect 요청당 external T5 (unique pairs x pair_s, 추정 s)", ""]
    for m, v in s["ext_time_per_request_s"].items():
        L.append(
            f"- {m}: mean {f(v['mean'])} / p50 {f(v['p50'])} / p95 {f(v['p95'])} / "
            f"max {f(v['max'])}"
        )
    L += [
        "",
        f"- page 상태: {s['page_status']}",
        f"- page fetch 지연 (질문당 합): mean {f(s['page_fetch_s']['mean'], 2)}s, "
        f"max {f(s['page_fetch_s']['max'], 2)}s",
        f"- raw_lines 줄 종류 (10자 초과): {s['raw_line_kinds']}",
        f"- smoke 실제 external pairs 와 raw_lines 계산 일치: {s['smoke_actual_vs_raw_pairs']}",
        "",
    ]
    q = s["quick_estimate_html_p"]
    if q:
        L += [
            "## Quick 예상 (html_p, Mid 비율, 추정)",
            "",
            f"요청당 T5 {f(q['t5_per_request_s'])}s "
            f"(Ambiguous/Incorrect external {f(q['ext_per_noncorrect_s'])}s)",
            "",
            "| c=16 문항 | 조건당 (분) | B/C/Cbn 3조건 (분) |",
            "|---|---|---|",
        ]
        for n, v in q["c16"].items():
            L.append(
                f"| {n} | {f(v['per_condition_min'][0])}~{f(v['per_condition_min'][1])} | "
                f"{f(v['three_min'][0])}~{f(v['three_min'][1])} |"
            )
        L += ["", f"c=1 x 20문항 3조건: 약 {f(q['c1_20q_three_min'])} 분", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
