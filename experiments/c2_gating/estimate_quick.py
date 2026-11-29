"""Quick Go/No-go 사전 추정 (GPU 불필요): 실측 T5 처리 시간 + web 기록의 external 문단 수로
조건별 소요 시간과 B / C / Cbn 의 예상 차이를 계산한다.

**추정이다** (실측이 아님). 실행 전 소요 시간 판단과, 실측 결과가 모델과 어긋날 때 원인을 찾기 위한
기준선. Cbn 을 낙관하지 않도록 T5 경합 (probe slowdown) 을 두 방식으로 넣는다:
  overlap   rewrite 와 겹친 구간만 느려짐: grading' = g + (1 - 1/s) * min(rewrite, g)
  full      probe 평균 slowdown 을 grading 전체에 적용: grading' = g * s   (비관)

요청 하나 (c=1, T5 단일 worker FIFO, job 단위) — c2_pipeline 의 실제 순서:
  B   correct   g + I + gen
      ambiguous g + max(I, rw + web) + X + gen      (판정 후 internal ∥ rewrite->web, T5 직렬)
      incorrect g + rw + web + X + gen
  Cbn correct   g' + I + gen                        (speculative rewrite 의 경합 비용만)
      ambiguous max(g' + I, rw + web) + X + gen      (rw + web < g' 이면 이득 0, 경합 손해만)
      incorrect max(g', rw + web) + X + gen
  C   = Cbn + (correct 에서 web 이 grading 보다 먼저 끝나면, grading 직후 worker 가 그 ext job 을
        먼저 꺼내는 경합 -> 최대 1 pair 낭비). 자기 grading job 이 항상 queue 앞에
        있으므로 그 이상은
        구조적으로 낭비되지 않는다 (c=16 에서는 사이에 다른 job 이 끼어 거의 0).
  c=16  T5-bound: makespan ~= N * W * s16 + tail, W = 요청당 T5 작업 (g + I + X), s16 in [1, s].
        B / C / Cbn 의 T5 작업량은 (C 의 경합 낭비를 빼면) 같다 -> 차이는 낭비 rewrite 가 늘리는 GPU
        경합에서만 생긴다 (이 모델로는 예측 불가, 실측으로 판정).

    uv run --extra crag --extra official python experiments/c2_gating/estimate_quick.py \
        --scores <score run> --web-cache <...> --indices-file q20.txt --indices-file q64.txt \
        [--calib-run results/c2_gating/controlled_replay/smoke/s1_base]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import ACTIONS, load_items, read_jsonl, reference_actions  # noqa: E402
from c2_web import WebReplay  # noqa: E402

from rag.crag_official import source  # noqa: E402
from rag.crag_official.evaluator import normalize_passage  # noqa: E402
from rag.crag_official.refinement import web_strips  # noqa: E402

ROOT = HERE.parents[1]

# 사용자 보고 실측 (2026-11-29, 서버 t5mem / memo 검증 / probe)
MEASURED = {
    "grading_s_10docs": 4.012,  # probe T5 solo (grading 10문서)
    "pair_s_refine": 403.15 / 872,  # memo 검증 refinement busy / forward pairs
    "internal_forward_pairs": 872 / 100,  # memo 적용 후 질문당 internal forward
    "slowdown": 1.505,  # probe T5 with generator / solo
}


def ext_pairs(web: WebReplay, qid: str, memo: bool) -> int | None:
    got = web.docs_for(qid)
    if got is None or web.missing_pages(qid):
        return None
    pages = got[0]
    strips, _ = web_strips(pages)
    todo = [s for s in strips if len(s.split()) >= source.SHORT_STRIP_MIN_WORDS]
    return len(set(todo)) if memo else len(todo)


def calibrate(run_dir: Path) -> dict:
    """smoke run (memo off 권장) 에서 실측 per-pair 시간, c=1 rewrite / generation wall."""
    per_pair = defaultdict(list)
    rw, gen = [], []
    for d in sorted((run_dir / "conds").iterdir()):
        if not (d / "summary.json").exists():  # 중단된 조건 (job 기록 없음)
            continue
        for j in read_jsonl(d / "t5_jobs.jsonl"):
            if j.get("n_batches") and j.get("forward_s"):
                per_pair[j["kind"]].append(j["forward_s"] / j["n_batches"])
        if not d.name.split("_")[2] == "c1":
            continue
        for q in read_jsonl(d / "queries.jsonl"):
            if q.get("warmup"):
                continue
            gen += [c["wall"] for c in q.get("calls") or [] if c["kind"] == "generate"]
        for c in read_jsonl(d / "chains.jsonl"):
            rw += [x["wall"] for x in c.get("calls") or [] if x["kind"] == "rewrite"]

    def m(x):
        return sum(x) / len(x) if x else None

    return {
        "run": str(run_dir),
        "pair_s": {k: m(v) for k, v in per_pair.items()},
        "n_pairs": {k: len(v) for k, v in per_pair.items()},
        "rewrite_wall_c1_mean": m(rw),
        "generate_wall_c1_mean": m(gen),
        "n_rewrite": len(rw),
        "n_generate": len(gen),
    }


def per_request(p: dict, action: str, mode: str, slow: str) -> float:
    g, i_, x, rw, web, gen, s = (p[k] for k in ("g", "I", "X", "rw", "web", "gen", "s"))
    if mode == "B":
        g2 = g
    else:
        g2 = g * s if slow == "full" else g + (1 - 1 / s) * min(rw, g)
    if mode == "B":
        post = {
            "correct": i_,
            "ambiguous": max(i_, rw + web) + x,
            "incorrect": rw + web + x,
        }[action]
        return g2 + post + gen
    t = {
        "correct": g2 + i_,
        "ambiguous": max(g2 + i_, rw + web) + x,
        "incorrect": max(g2, rw + web) + x,
    }[action]
    if mode == "C" and action == "correct" and rw + web < g2:
        t += p["pair"]  # 경합 낭비 최대 1 pair
    return t + gen


def estimate(qs: list[dict], prm: dict, n_warm: int, c16: bool) -> dict:
    out = {}
    for slow in ("overlap", "full"):
        cell = {}
        for mode in ("B", "C", "Cbn"):
            e2e = [per_request({**prm, **q}, q["action"], mode, slow) for q in qs]
            by_a = defaultdict(list)
            for q, e in zip(qs, e2e, strict=True):
                by_a[q["action"]].append(e)
            cell[mode] = {
                "c1_e2e_mean": sum(e2e) / len(e2e),
                "c1_e2e_by_action": {a: sum(v) / len(v) for a, v in by_a.items()},
                "c1_makespan_s": sum(e2e),
            }
        out[slow] = cell
    b_mean = out["overlap"]["B"]["c1_e2e_mean"]
    warm = n_warm * b_mean
    w = [q["g"] + q["I"] + q["X"] for q in qs]
    w_mean = sum(w) / len(w)
    res = {
        "n": len(qs),
        "action_counts": {a: sum(q["action"] == a for q in qs) for a in ACTIONS},
        "ext_pairs_mean_non_correct": _mean([q["X_pairs"] for q in qs if q["action"] != "correct"]),
        "t5_work_per_request_s": w_mean,
        "c1": out,
        "c1_wall_per_condition_s": {
            k: warm + out["overlap"][k]["c1_makespan_s"] for k in ("B", "C", "Cbn")
        },
    }
    if c16:
        lo = len(qs) * w_mean + b_mean
        hi = len(qs) * w_mean * prm["s"] + b_mean * prm["s"]
        res["c16"] = {
            "throughput_rps_range": [1 / (w_mean * prm["s"]), 1 / w_mean],
            "makespan_s_range": [lo, hi],
            "wall_per_condition_s_range": [warm + lo, warm + hi],
            "note": "T5-bound 가정. B/C/Cbn 같은 T5 작업량 -> 예측상 throughput 차이 없음",
        }
    return res


def _mean(x):
    x = [v for v in x if v is not None]
    return sum(x) / len(x) if x else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--web-cache", action="append", required=True)
    ap.add_argument("--page-cache", action="append", default=[], help="html_p 기록")
    ap.add_argument("--page-text", default="raw_lines", choices=["raw_lines", "html_p"])
    ap.add_argument("--indices-file", action="append", required=True)
    ap.add_argument("--c16", action="append", default=[], help="c=16 로 돌릴 indices 파일")
    ap.add_argument("--repo", default=str(ROOT / "third_party" / "CRAG"))
    ap.add_argument("--calib-run", default=None, help="smoke run (memo off) 으로 실측 보정")
    ap.add_argument("--rewrite-s", type=float, default=None)
    ap.add_argument("--gen-s", type=float, default=None)
    ap.add_argument("--memo", action="store_true", default=True)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    items, _ = load_items(a.repo)
    ref = reference_actions(a.scores)
    web = WebReplay(a.web_cache, page_text=a.page_text, page_cache=a.page_cache, top_k=a.top_k)
    rows = web.rows
    cal = calibrate(Path(a.calib_run)) if a.calib_run else None
    pair = MEASURED["pair_s_refine"]
    g_pair = MEASURED["grading_s_10docs"] / 10
    if cal:
        pair = cal["pair_s"].get("internal_refine") or pair
        g_pair = cal["pair_s"].get("grading") or g_pair
        ext_pair = cal["pair_s"].get("external_refine") or pair
    else:
        ext_pair = pair
    rw = a.rewrite_s or (cal or {}).get("rewrite_wall_c1_mean")
    gen = a.gen_s or (cal or {}).get("generate_wall_c1_mean")
    assumed = []
    if rw is None:
        rw = 1.5
        assumed.append("rewrite_s=1.5 (가정: --calib-run 또는 --rewrite-s 로 교체)")
    if gen is None:
        gen = 3.0
        assumed.append("gen_s=3.0 (가정: --calib-run 또는 --gen-s 로 교체)")
    prm = {
        "rw": rw,
        "gen": gen,
        "s": MEASURED["slowdown"],
        "pair": ext_pair,
        "I_corr": MEASURED["internal_forward_pairs"] * pair,
    }
    report = {
        "kind": "estimate (실측 아님)",
        "measured_inputs": MEASURED,
        "calibration": cal,
        "params": {**prm, "grading_pair_s": g_pair, "ext_pair_s": ext_pair},
        "assumed": assumed,
        "sets": {},
    }
    missing_all = []
    for f in a.indices_file:
        idx = [int(x) for x in Path(f).read_text(encoding="utf-8").split()]
        qs, missing = [], []
        for i in idx:
            act = ref[i]["action"]
            row = rows.get(str(i))
            xp = ext_pairs(web, str(i), a.memo)
            if xp is None:
                missing.append(i)
                xp = 0
            n_doc = sum(1 for p in items[i].passages if normalize_passage(p).strip())
            qs.append(
                {
                    "index": i,
                    "action": act,
                    "g": n_doc * g_pair,
                    "I": prm["I_corr"] if act != "incorrect" else 0.0,
                    "X_pairs": xp,
                    "X": xp * ext_pair if act != "correct" else 0.0,
                    "web": (float(row["latency"]) + (web.docs_for(str(i)) or [0, 0, 0, 0])[3])
                    if row and xp is not None and not web.missing_pages(str(i))
                    else (float(row["latency"]) if row else 0.0),
                }
            )
        est = estimate(qs, prm, a.warmup, f in a.c16)
        est["web_missing"] = missing
        missing_all += missing
        report["sets"][Path(f).name] = est
    total = 0.0
    for f in a.indices_file:
        e = report["sets"][Path(f).name]
        if "c16" in e:
            total += 3 * e["c16"]["wall_per_condition_s_range"][1]
        else:
            total += sum(e["c1_wall_per_condition_s"].values())
    report["total_wall_upper_s"] = total + 60 * len(a.indices_file)  # run 당 T5 load·누수 점검
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    for name, e in report["sets"].items():
        print(
            f"\n== {name}: n={e['n']} {e['action_counts']} ext pairs(non-correct) "
            f"mean={_fmt(e['ext_pairs_mean_non_correct'])} T5/req={e['t5_work_per_request_s']:.1f}s"
        )
        for slow in ("overlap", "full"):
            c = e["c1"][slow]
            print(
                f"  c1 [{slow}] E2E mean B={c['B']['c1_e2e_mean']:.2f}"
                f" C={c['C']['c1_e2e_mean']:.2f}"
                f" Cbn={c['Cbn']['c1_e2e_mean']:.2f}  Cbn-B by action: "
                + ", ".join(
                    f"{k}={c['Cbn']['c1_e2e_by_action'][k] - c['B']['c1_e2e_by_action'][k]:+.2f}"
                    for k in c["B"]["c1_e2e_by_action"]
                )
            )
        if "c16" in e:
            lo, hi = e["c16"]["wall_per_condition_s_range"]
            print(
                f"  c16 wall/조건 {lo / 60:.1f}~{hi / 60:.1f} min, thr "
                f"{e['c16']['throughput_rps_range'][0]:.4f}~{e['c16']['throughput_rps_range'][1]:.4f}/s"
            )
        else:
            print(f"  c1 wall/조건 {max(e['c1_wall_per_condition_s'].values()) / 60:.1f} min")
    print(f"\n총 상한 {report['total_wall_upper_s'] / 60:.0f} min. 가정: {assumed or '없음'}")
    if missing_all:
        print(f"web 기록 없는 질문 {len(missing_all)} (prefetch 필요): {missing_all[:10]}")
    return report


def _fmt(v):
    return "-" if v is None else f"{v:.1f}"


if __name__ == "__main__":
    main()
