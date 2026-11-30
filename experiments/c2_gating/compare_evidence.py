"""Evidence 출처별 정확도 비교 (P1, CPU 전용): A = 저자 사전 생성 evidence (Controlled Replay) vs
B = Runtime 에서 직접 rewrite / web / refinement 로 만든 evidence (Runtime E2E).

    uv run python experiments/c2_gating/compare_evidence.py \
        --a results/c2_gating/controlled_replay/quick/htmlp_q1_c1_q20 \
        --b results/c2_gating/runtime_e2e/quick/htmlp_q1_rt_c1_q20 \
        --name htmlp_q1_evidence [--repo third_party/CRAG]
-> results/c2_gating/analysis/<name>/{evidence_report.md, evidence.json, evidence_cases.csv}

같은 질문 (index) 끼리 짝지어:
  - 조건 동일성 점검: llm 블록, evaluator, prompt, memo, web 설정, vLLM 프로필, 질문별 T5 점수
  - Official Match / Normalized Accuracy (acc): 전체·분기 (판정) 별, 맞음→틀림 (loss) / 틀림→맞음
  (gain)
  - 질문별 유형: evidence 같음/다름 x 답 같음/다름 (evidence 같은데 답이 다르면 비결정성 표시)
  - Runtime 쪽 근거: internal 지식 == ref/correct 여부, rewrite 검색어 == 기록 검색어 여부, web 상태
  - 검색 출처: 기록 재생 (cached_replay) / 실시간 (live, 아직 미구현) 을 run_meta 에서 읽어 표시
B run 에 mode 가 여럿이면 (예: B, Cbn) 각각 A 와 비교하고, B run 안의 mode 끼리 답 일치도 본다.
20문항 규모는 예비 점검용: 유의성 판정 대신 개수·사례를 본다 (exact binomial p 는 참고).
evidence 원문은 B 의 gating.record_texts=true 일 때 B 쪽, --repo 를 주면 A 쪽 (ref 파일) 을 붙인다.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_metrics import mean  # noqa: E402
from quick_report import ACTS, load_cells  # noqa: E402

ROOT = HERE.parents[1]
SAME_KEYS = (  # (설명, config 경로)
    ("generator (llm 블록)", ("llm",)),
    ("T5 evaluator", ("evaluator",)),
    ("prompt_version", ("gating", "prompt_version")),
    ("internal_refinement", ("gating", "internal_refinement")),
    ("decompose_mode", ("refinement", "decompose_mode")),
    ("rewrite_max_tokens", ("gating", "rewrite_max_tokens")),
    ("wiki_prefix", ("gating", "wiki_prefix")),
    ("t5 batch / memo", ("t5_service",)),
    ("web 설정", ("web",)),
)


def _get(d: dict, path: tuple):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def load_run(run: str) -> dict:
    p = Path(run)
    cfg = yaml.safe_load((p / "config.yaml").read_text(encoding="utf-8")) or {}
    meta = json.loads((p / "run_meta.json").read_text(encoding="utf-8"))
    return {"dir": str(p), "cfg": cfg, "meta": meta, "cells": load_cells([run])}


def search_source(run: dict) -> dict:
    """검색 출처: 현재 구현은 기록 재생뿐 (WebReplay).

    이후 live 모드가 생기면 web.source 로 구분."""
    w = run["meta"].get("web") or {}  # WebReplay.describe() (run_meta 최상위)
    src = w.get("source") or ("cached_replay" if "n_records" in w else "unknown")
    return {
        "source": src,
        "latency_mode": _get(run["cfg"], ("web", "latency_mode")),
        "page_text": _get(run["cfg"], ("web", "page_text")),
        "web_caches": w.get("paths"),
        "page_caches": w.get("page_cache"),
    }


def same_conditions(a: dict, b: dict) -> list[dict]:
    out = []
    for name, path in SAME_KEYS:
        va, vb = _get(a["cfg"], path), _get(b["cfg"], path)
        out.append({"item": name, "same": va == vb, "a": va, "b": vb})
    la = a["meta"].get("vllm_launch") or {}
    lb = b["meta"].get("vllm_launch") or {}
    for k in ("profile", "profile_sha256", "gpu_memory_utilization", "tensor_parallel_size"):
        out.append(
            {"item": f"vLLM {k}", "same": la.get(k) == lb.get(k), "a": la.get(k), "b": lb.get(k)}
        )
    ea = _get(a["cfg"], ("gating", "experiment_mode"))
    eb = _get(b["cfg"], ("gating", "experiment_mode"))
    out.append(
        {
            "item": "experiment_mode (달라야 함)",
            "same": ea == "controlled_replay" and eb == "runtime_e2e",
            "a": ea,
            "b": eb,
        }
    )
    return out


def binom_p(k: int, n: int) -> float | None:
    """exact two-sided sign test (McNemar exact), 참고용."""
    if n == 0:
        return None
    m = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(m + 1)) / 2**n
    return min(1.0, 2 * p)


def ref_texts(repo: str | None, answers: str | None):
    if not repo:
        return None
    from c2_data import load_items

    items, _ = load_items(repo, answers)
    return {it.index: it.ref for it in items}


def flip(x, y) -> str:
    if x is None or y is None:
        return "na"
    if x and y:
        return "both_ok"
    if not x and not y:
        return "both_wrong"
    return "gain" if y else "loss"


def compare_cell(ca: dict, cb: dict, refs: dict | None) -> dict:
    ra = {r["index"]: r for r in ca["rows"] if not r.get("error")}
    rb = {r["index"]: r for r in cb["rows"] if not r.get("error")}
    chains = {c["request_id"]: c for c in cb.get("chains") or []}
    common = sorted(set(ra) & set(rb))
    cases = []
    for i in common:
        a, b = ra[i], rb[i]
        ch = chains.get(b["request_id"]) or {}
        web = ch.get("web") or {}
        ev_same = a.get("evidence_sha16") == b.get("evidence_sha16")
        pred_same = a.get("prediction") == b.get("prediction")
        sa, sb = a.get("scores") or [], b.get("scores") or []
        case = {
            "index": i,
            "action_a": a["action"],
            "action_b": b["action"],
            "action_same": a["action"] == b["action"],
            "score_max_abs_diff": max(
                (abs(x - y) for x, y in zip(sa, sb, strict=False)), default=None
            )
            if len(sa) == len(sb)
            else None,
            "evidence_same": ev_same,
            "evidence_id_b": b.get("evidence_id"),
            "internal_matches_ref_correct": b.get("internal_matches_ref_correct"),
            "rewrite_query_b": ch.get("query"),
            "rewrite_matches_recorded": web.get("rewrite_matched"),
            "web_status": web.get("status"),
            "web_n_pages": web.get("n_pages"),
            "pred_a": a.get("prediction"),
            "pred_b": b.get("prediction"),
            "pred_same": pred_same,
            "om_a": a.get("official_match"),
            "om_b": b.get("official_match"),
            "acc_a": a.get("acc"),
            "acc_b": b.get("acc"),
            "flip_om": flip(a.get("official_match"), b.get("official_match")),
            "flip_acc": flip(a.get("acc"), b.get("acc")),
            "category": ("same_evidence" if ev_same else "diff_evidence")
            + ("_same_answer" if pred_same else "_diff_answer"),
            "nondeterminism_suspect": ev_same and not pred_same,
            "evidence_chars_b": len(b["paragraph"]) if b.get("paragraph") is not None else None,
        }
        if refs is not None and i in refs:
            case["evidence_a"] = refs[i][a["action"]]
        if b.get("paragraph") is not None:
            case["evidence_b"] = b["paragraph"]
        cases.append(case)
    return {"n": len(common), "cases": cases, "agg": aggregate(cases)}


def _acc_block(cs: list[dict]) -> dict:
    out = {"n": len(cs)}
    for m in ("om", "acc"):
        xa = [c[f"{m}_a"] for c in cs if c[f"{m}_a"] is not None]
        xb = [c[f"{m}_b"] for c in cs if c[f"{m}_b"] is not None]
        fl = [c[f"flip_{m}"] for c in cs]
        g, lo = fl.count("gain"), fl.count("loss")
        out[m] = {
            "a": mean([float(x) for x in xa]),
            "b": mean([float(x) for x in xb]),
            "n_correct_a": sum(bool(x) for x in xa),
            "n_correct_b": sum(bool(x) for x in xb),
            "gain": g,
            "loss": lo,
            "exact_p_ref": binom_p(g, g + lo),
        }
    out["evidence_same"] = sum(c["evidence_same"] for c in cs)
    out["pred_same"] = sum(c["pred_same"] for c in cs)
    return out


def aggregate(cases: list[dict]) -> dict:
    cat: dict[str, int] = {}
    for c in cases:
        cat[c["category"]] = cat.get(c["category"], 0) + 1
    rw = [c["rewrite_matches_recorded"] for c in cases if c["rewrite_matches_recorded"] is not None]
    im = [
        c["internal_matches_ref_correct"]
        for c in cases
        if c["internal_matches_ref_correct"] is not None
    ]
    return {
        "all": _acc_block(cases),
        "by_branch": {a: _acc_block([c for c in cases if c["action_a"] == a]) for a in ACTS},
        "action_mismatch": [c["index"] for c in cases if not c["action_same"]],
        "categories": cat,
        "nondeterminism_suspects": [c["index"] for c in cases if c["nondeterminism_suspect"]],
        "rewrite_matches_recorded": {"n": len(rw), "true": sum(bool(x) for x in rw)},
        "internal_matches_ref_correct": {"n": len(im), "true": sum(bool(x) for x in im)},
    }


def within_b(cells_b: dict, c: int) -> dict:
    """B run 안의 mode 끼리 (B vs Cbn 등) 답·evidence 일치: 정책은 시점만 바꿔야 한다."""
    ms = sorted(m for m, cc in cells_b if cc == c)
    out = {}
    for x in ms:
        for y in ms:
            if x >= y:
                continue
            rx = {r["index"]: r for r in cells_b[(x, c)]["rows"] if not r.get("error")}
            ry = {r["index"]: r for r in cells_b[(y, c)]["rows"] if not r.get("error")}
            com = sorted(set(rx) & set(ry))
            out[f"{x}~{y}"] = {
                "n": len(com),
                "pred_same": sum(rx[i].get("prediction") == ry[i].get("prediction") for i in com),
                "evidence_same": sum(
                    rx[i].get("evidence_sha16") == ry[i].get("evidence_sha16") for i in com
                ),
                "diff_indices": [
                    i for i in com if rx[i].get("prediction") != ry[i].get("prediction")
                ][:20],
            }
    return out


# ---------------------------------------------------------------- render
def f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "✓" if x else "✗"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def short(s, n=160):
    if s is None:
        return "-"
    s = " ".join(str(s).split()).replace("|", "\\|")
    return s if len(s) <= n else s[: n - 1] + "…"


def render(name: str, data: dict) -> str:
    L = [
        f"# Evidence 출처별 정확도 비교 {name}",
        "",
        "**측정값 비교 (예비, 소규모)**. A = 저자 사전 생성 evidence (Controlled Replay), "
        "B = Runtime 생성 evidence (Runtime E2E). 같은 질문 짝. 정확도 보존을 확정하는 용도가 "
        "아님.",
        "",
        f"- A: `{data['a']}`",
        f"- B: `{data['b']}`",
        f"- B 검색 출처: **{data['search_b']['source']}** (latency_mode "
        f"{data['search_b']['latency_mode']}, "
        f"page_text {data['search_b']['page_text']}). cached_replay = 질문당 1회 기록한 결과를 "
        "query_id "
        "로 재생 (실행 중 rewrite 검색어가 기록과 다를 수 있음 -> 아래 '검색어 일치').",
        "",
        "## 조건 동일성 점검",
        "",
        "| 항목 | 같음 | A | B |",
        "|---|---|---|---|",
    ]
    for r in data["same_conditions"]:
        L.append(f"| {r['item']} | {f(r['same'])} | {short(r['a'], 80)} | {short(r['b'], 80)} |")
    for key, cd in data["pairs"].items():
        ag = cd["agg"]
        L += ["", f"## {key} (n={cd['n']})", ""]
        L += [
            "| 범위 | n | OM A | OM B | OM 맞음 A/B | OM gain/loss | acc A | acc B | acc "
            "gain/loss | "
            "evidence 같음 | 답 같음 |",
            "|" + "---|" * 11,
        ]
        for lab, blk in [("전체", ag["all"])] + [(a, ag["by_branch"][a]) for a in ACTS]:
            if not blk["n"]:
                L.append(f"| {lab} | 0 |" + " - |" * 9)
                continue
            om, ac = blk["om"], blk["acc"]
            L.append(
                f"| {lab} | {blk['n']} | {f(om['a'])} | {f(om['b'])} | "
                f"{om['n_correct_a']}/{om['n_correct_b']} | {om['gain']}/{om['loss']} | "
                f"{f(ac['a'])} | {f(ac['b'])} | {ac['gain']}/{ac['loss']} | "
                f"{blk['evidence_same']} | {blk['pred_same']} |"
            )
        rw, im = ag["rewrite_matches_recorded"], ag["internal_matches_ref_correct"]
        L += [
            "",
            f"- 분기는 A 의 판정. 판정 불일치: {ag['action_mismatch'] or '없음'} "
            "(T5·검색 결과가 같으면 0 이어야 함).",
            f"- 유형: {json.dumps(ag['categories'], ensure_ascii=False)}",
            "- evidence 같은데 답이 다름 (비결정성 의심): "
            f"{ag['nondeterminism_suspects'] or '없음'}",
            f"- B internal 지식 == ref/correct: {im['true']}/{im['n']}",
            f"- B rewrite 검색어 == 기록 검색어: {rw['true']}/{rw['n']} "
            "(다르면 기록 검색어의 결과가 재생됨 -> 실시간 검색이면 결과가 달라질 수 있음)",
            f"- exact p (참고, OM): {f(ag['all']['om']['exact_p_ref'])}",
            "",
            "### 불일치 사례 (evidence 또는 답이 다른 질문)",
            "",
            "| index | 분기 A/B | evidence | 답 A | 답 B | OM A/B | acc A/B | 검색어 일치 | "
            "internal==ref | evidence A | evidence B |",
            "|" + "---|" * 11,
        ]
        for c in cd["cases"]:
            if c["evidence_same"] and c["pred_same"]:
                continue
            L.append(
                f"| {c['index']} | {c['action_a']}/{c['action_b']} | "
                f"{'같음' if c['evidence_same'] else '다름'} | {short(c['pred_a'], 60)} | "
                f"{short(c['pred_b'], 60)} | {f(c['om_a'])}/{f(c['om_b'])} | "
                f"{f(c['acc_a'])}/{f(c['acc_b'])} | {f(c['rewrite_matches_recorded'])} | "
                f"{f(c['internal_matches_ref_correct'])} | {short(c.get('evidence_a'))} | "
                f"{short(c.get('evidence_b'))} |"
            )
    if data["within_b"]:
        L += ["", "## B run 안의 정책 간 일치 (정책은 시점만 바꿔야 함)", ""]
        for k, v in data["within_b"].items():
            L.append(
                f"- {k}: 답 같음 {v['pred_same']}/{v['n']}, evidence 같음 "
                f"{v['evidence_same']}/{v['n']}"
                + (f", 다른 index {v['diff_indices']}" if v["diff_indices"] else "")
            )
    L.append("")
    return "\n".join(L)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="Controlled Replay run (저자 evidence)")
    ap.add_argument("--b", required=True, help="Runtime E2E run (runtime evidence)")
    ap.add_argument("--mode-a", default="B", help="A run 에서 쓸 mode")
    ap.add_argument("--modes-b", default=None, help="B run 에서 비교할 mode (기본: 전부)")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--repo", default=None, help="third_party/CRAG (A evidence 원문, 선택)")
    ap.add_argument("--answers", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "c2_gating" / "analysis"))
    a = ap.parse_args(argv)
    A, B = load_run(a.a), load_run(a.b)
    c = a.concurrency
    ca = A["cells"].get((a.mode_a, c))
    if ca is None:
        raise SystemExit(f"A run 에 ({a.mode_a}, c={c}) 셀 없음: {sorted(A['cells'])}")
    modes_b = a.modes_b.split(",") if a.modes_b else sorted(m for m, cc in B["cells"] if cc == c)
    refs = ref_texts(a.repo, a.answers)
    data = {
        "a": a.a,
        "b": a.b,
        "concurrency": c,
        "search_a": search_source(A),
        "search_b": search_source(B),
        "same_conditions": same_conditions(A, B),
        "pairs": {},
        "within_b": within_b(B["cells"], c),
    }
    for m in modes_b:
        cb = B["cells"].get((m, c))
        if cb is None:
            raise SystemExit(f"B run 에 ({m}, c={c}) 셀 없음")
        data["pairs"][f"A:{a.mode_a} vs B:{m} (c={c})"] = compare_cell(ca, cb, refs)
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    (d / "evidence.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    rows = [{"pair": k, **c_} for k, v in data["pairs"].items() for c_ in v["cases"]]
    keys = sorted({k for r in rows for k in r})
    with open(d / "evidence_cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    text = render(a.name, data)
    (d / "evidence_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
