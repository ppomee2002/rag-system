"""기존 run 의 query / T5 job / chain 기록만으로 B/C/Cbn 지연 원인을 분해 (CPU 전용, 재실행 없음).

    uv run python experiments/c2_gating/analyze_trace.py \
        results/c2_gating/controlled_replay/quick/htmlp_q1_c16_q32 --name htmlp_q1_trace
-> results/c2_gating/analysis/<name>/{trace_report.md, trace.json, requests.csv, jobs.csv}

A1 Correct 요청: 판정 -> 취소 요청 -> (자기 external job 처리) -> internal submit -> internal 시작
   -> internal 끝 -> generation 시작. wait_correction 을 (submit 지연, queue 대기, T5 실행,
   generation 전 대기) 로 나누고, internal 이 기다리는 동안 T5 가 무엇을 처리했는지 (앞선 작업)
   kind / 소유 요청 판정 / '판정 전에 submit 된 external' 로 나눈다.
A2 T5 queue: job 별 submit/start/end, HOL (짧은 job 대기 중 실행된 external), queue backlog
   (대기 작업량의 시간 평균 = 포화 정도) vs 대기 분배 (누가 기다리는가).
A3 같은 질문 짝 비교 (E2E / 구성요소), P95 민감도 (상위 요청 제외).
A4 T5 실행 구간과 vLLM 호출 (rewrite / generate) 의 실행 중첩, pair 당 forward 시간 증가분 vs
   queue 대기.
A5 makespan / admission / 완료 / 실제 동시성 (Little: 평균 동시 요청 = sum E2E / makespan),
   T5 일 총량 (forward pair 수) 이 조건 간 같은지.
시각은 모두 조건 t0 기준 초. 추정 (인과) 은 리포트에 쓰지 않고 측정값만 낸다.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_metrics import mean, pct  # noqa: E402
from quick_report import (  # noqa: E402
    ACTS,
    components,
    covered,
    load_cells,
    paired,
    steady_thr,
    union,
)

ROOT = HERE.parents[1]
SHORT = ("grading", "internal_refine")


def med(xs):
    return pct(xs, 0.5)


# ---------------------------------------------------------------- job index
class Trace:
    def __init__(self, cell: dict):
        self.cell = cell
        self.rows = {r["request_id"]: r for r in cell["rows"] if not r.get("error")}
        self.action = {k: r["action"] for k, r in self.rows.items()}
        self.decided = {k: r["decided_at"] for k, r in self.rows.items()}
        self.jobs = cell["jobs"]
        self.by_id = {j["job_id"]: j for j in self.jobs}
        self.chain = {c["request_id"]: c for c in cell["chains"]}
        self.ran = sorted(
            (
                j
                for j in self.jobs
                if j.get("t_start") is not None
                and j.get("t_end") is not None
                and not j.get("bypassed")  # memo bypass: caller thread 에서 끝남 (T5 점유 아님)
            ),
            key=lambda j: j["t_start"],
        )
        self.makespan = cell["summary"]["makespan_s"]

    def cat(self, j: dict) -> str:
        """앞선 작업 분류: kind + external 은 소유 요청 판정 전 submit 여부."""
        if j["kind"] != "external_refine":
            return j["kind"]
        dec = self.decided.get(j["request_id"])
        early = dec is not None and j["t_submit"] < dec
        return "external_early" if early else "external_after_decision"

    def ahead(self, j: dict) -> dict:
        """j 가 queue 에서 기다린 [t_submit, t_start) 동안 T5 가 실행한 시간 (분류별)."""
        out: dict[str, float] = defaultdict(float)
        a, b = j["t_submit"], j.get("t_start")
        if b is None:
            return {}
        for k in self.ran:
            if k["t_start"] >= b:
                break
            if k is j:
                continue
            ov = max(0.0, min(b, k["t_end"]) - max(a, k["t_start"]))
            if ov > 0:
                out[self.cat(k)] += ov
                out["n_" + self.cat(k)] += 1
        return dict(out)


def jobs_of(tr: Trace, ids) -> list[dict]:
    return [tr.by_id[i] for i in ids or [] if i in tr.by_id]


def span(js: list[dict]):
    if not js:
        return None
    return (
        min(j["t_submit"] for j in js),
        min((j["t_start"] for j in js if j.get("t_start") is not None), default=None),
        max((j["t_end"] for j in js if j.get("t_end") is not None), default=None),
        sum(j.get("busy_s") or 0.0 for j in js),
    )


# ---------------------------------------------------------------- A1 / A3 per request
def request_rows(tr: Trace, mode: str) -> list[dict]:
    out = []
    for rid, r in tr.rows.items():
        pre = r.get("generation_precondition") or {}
        gs, dec = pre.get("t_generation_start"), r["decided_at"]
        g = tr.by_id.get(r.get("grading_job"))
        ints = jobs_of(tr, r.get("internal_refine_jobs"))
        ch = tr.chain.get(rid)
        exts = jobs_of(tr, (ch or {}).get("external_refine_jobs"))
        row = {
            "mode": mode,
            "request_id": rid,
            "index": r["index"],
            "action": r["action"],
            "t_admit": r["t_start"],
            "t_end": r["t_end"],
            "e2e": r["e2e_latency"],
            "grading_submit": g["t_submit"] if g else None,
            "grading_qwait": g.get("queue_wait_s") if g else None,
            "grading_busy": g.get("busy_s") if g else None,
            "decided_at": dec,
            "grading_wall": r.get("grading_wall"),
            "t_generation_start": gs,
            "wait_correction": (gs - dec) if gs is not None else None,
            "generation": components(r)["generation"],
        }
        if ch is not None:
            st = ch.get("steps") or {}
            row.update(
                chain_speculative=ch.get("speculative"),
                chain_status=ch.get("status"),
                t_cancel=ch.get("t_cancel"),
                cancel_lag=(ch["t_cancel"] - dec) if ch.get("t_cancel") is not None else None,
                rewrite_start=(st.get("rewrite") or {}).get("t_start"),
                rewrite_end=(st.get("rewrite") or {}).get("t_end"),
                web_end=(st.get("web_search") or {}).get("t_end"),
                gate_wait=(st.get("gate_wait") or {}).get("wall"),
            )
        if ints:
            s, a, e, busy = span(ints)
            row.update(
                int_submit=s,
                int_start=a,
                int_end=e,
                int_busy=busy,
                int_pre_submit=s - dec,
                int_qwait=(a - s) if a is not None else None,
                int_exec=(e - a) if a is not None and e is not None else None,
            )
            for k, v in tr.ahead(min(ints, key=lambda j: j["t_submit"])).items():
                row[f"int_ahead_{k}"] = v
        if exts:
            s, a, e, busy = span(exts)
            row.update(
                ext_submit=s,
                ext_submit_rel_decision=s - dec,
                ext_start=a,
                ext_end=e,
                ext_busy=busy,
                ext_qwait=(a - s) if a is not None else None,
                ext_status=",".join(sorted({j["status"] for j in exts})),
                ext_cancel_effect=",".join(sorted({j.get("cancel_effect") or "" for j in exts})),
                ext_forward=sum(j.get("n_forward") or 0 for j in exts),
            )
        ends = [x for x in (row.get("int_end"), row.get("ext_end")) if x is not None]
        if r["action"] != "correct" and row.get("ext_end") is None and ch is not None:
            ends.append(row.get("web_end"))  # 문단 없음 -> snippet (T5 없음)
        ends = [x for x in ends if x is not None]
        if ends and gs is not None:
            row["post_correction_wait"] = gs - max(ends)
            if r["action"] == "ambiguous" and row.get("int_end") is not None:
                last_ext = row.get("ext_end") or row.get("web_end") or 0.0
                row["critical"] = "internal" if row["int_end"] >= last_ext else "external"
            elif r["action"] == "correct":
                row["critical"] = "internal"
            else:
                row["critical"] = "external"
        out.append(row)
    return sorted(out, key=lambda x: x["index"])


def summarize_correct(reqs: list[dict]) -> dict:
    cs = [r for r in reqs if r["action"] == "correct"]
    keys = [
        "grading_wall",
        "wait_correction",
        "int_pre_submit",
        "int_qwait",
        "int_exec",
        "post_correction_wait",
        "cancel_lag",
        "ext_submit_rel_decision",
        "generation",
        "e2e",
    ]
    out = {
        k: {
            "mean": mean([r.get(k) for r in cs]),
            "max": max([r[k] for r in cs if r.get(k) is not None], default=None),
        }
        for k in keys
    }
    ah = defaultdict(list)
    for r in cs:
        for k in ("external_early", "external_after_decision", "grading", "internal_refine"):
            ah[k].append(r.get(f"int_ahead_{k}", 0.0))
    out["int_ahead_mean_s"] = {k: mean(v) for k, v in ah.items()}
    out["ext_status"] = _count(r.get("ext_status") for r in cs if r.get("ext_status"))
    out["ext_cancel_effect"] = _count(r.get("ext_cancel_effect") for r in cs if r.get("ext_status"))
    out["ext_forward_pairs"] = sum(r.get("ext_forward") or 0 for r in cs)
    out["n"] = len(cs)
    return out


def by_action(reqs: list[dict], keys) -> dict:
    out = {}
    for a in ACTS:
        rs = [r for r in reqs if r["action"] == a]
        out[a] = {"n": len(rs)} | {k: mean([r.get(k) for r in rs]) for k in keys}
        out[a]["critical"] = _count(r.get("critical") for r in rs)
    return out


# ---------------------------------------------------------------- A2 queue
def queue_stats(tr: Trace) -> dict:
    ran = [j for j in tr.ran if j.get("queue_wait_s") is not None]
    # backlog: 시각 t 에 submit 됐고 아직 시작 안 한 job 의 실행 시간 합 (시간 평균)
    ev = []
    for j in ran:
        ev.append((j["t_submit"], j["busy_s"] or 0.0, 1))
        ev.append((j["t_start"], -(j["busy_s"] or 0.0), -1))
    ev.sort()
    area_w = area_n = 0.0
    w = n = 0.0
    last = 0.0
    peak_w = 0.0
    for t, dw, dn in ev:
        area_w += w * (t - last)
        area_n += n * (t - last)
        w += dw
        n += dn
        peak_w = max(peak_w, w)
        last = t
    T = tr.makespan or 1.0
    busy_iv = union([(j["t_start"], j["t_end"]) for j in tr.ran])
    busy_union = sum(b - a for a, b in busy_iv)
    t5_end = max((b for _, b in busy_iv), default=0.0)
    per_kind = {}
    for k in ("grading", "internal_refine", "external_refine"):
        js = [j for j in ran if j["kind"] == k]
        per_kind[k] = {
            "n": len(js),
            "qwait_mean": mean([j["queue_wait_s"] for j in js]),
            "qwait_p95": pct([j["queue_wait_s"] for j in js], 0.95),
            "qwait_sum": sum(j["queue_wait_s"] for j in js),
            "busy_mean": mean([j["busy_s"] for j in js]),
            "busy_p50": med([j["busy_s"] for j in js]),
            "busy_max": max((j["busy_s"] for j in js), default=None),
            "busy_sum": sum(j["busy_s"] or 0.0 for j in js),
            "pairs_sum": sum(j.get("n_forward") or 0 for j in js),
        }
    # HOL: 짧은 job (grading / internal) 이 기다리는 동안 실행된 external
    short_busy = med([j["busy_s"] for j in ran if j["kind"] in SHORT]) or 0.0
    hol = {"n_short_jobs": 0, "n_waited": 0, "n_blocked_by_ext": 0, "n_events": 0}
    sums: dict[str, float] = defaultdict(float)
    for j in ran:
        if j["kind"] not in SHORT:
            continue
        hol["n_short_jobs"] += 1
        if j["queue_wait_s"] > 1e-3:
            hol["n_waited"] += 1
        ah = tr.ahead(j)
        sums["wait"] += j["queue_wait_s"]
        for k in ("external_early", "external_after_decision", "grading", "internal_refine"):
            sums[k] += ah.get(k, 0.0)
        ne = ah.get("n_external_early", 0) + ah.get("n_external_after_decision", 0)
        hol["n_events"] += int(ne)
        hol["n_blocked_by_ext"] += ne > 0
    hol["short_job_busy_p50"] = short_busy
    hol["wait_sum"] = sums["wait"]
    hol["ahead_sum"] = {k: v for k, v in sums.items() if k != "wait"}
    hol["ext_share_of_wait"] = (
        (sums["external_early"] + sums["external_after_decision"]) / sums["wait"]
        if sums["wait"]
        else None
    )
    long_ext = [
        j for j in ran if j["kind"] == "external_refine" and (j["busy_s"] or 0) > 3 * short_busy
    ]
    hol["n_ext_longer_than_3x_short"] = len(long_ext)
    return {
        "backlog_work_mean_s": area_w / T,
        "backlog_work_peak_s": peak_w,
        "queue_len_mean": area_n / T,
        "t5_busy_union_s": busy_union,
        "t5_utilization": busy_union / T,
        "t5_idle_s": T - busy_union,
        "t5_last_end": t5_end,
        "tail_after_t5_s": T - t5_end,
        "per_kind": per_kind,
        "hol": hol,
        "cancel_effects": _count(j.get("cancel_effect") for j in tr.jobs if j.get("cancel_effect")),
    }


# ---------------------------------------------------------------- A4 overlap
def vllm_iv(cell: dict, kind: str | None) -> list[tuple[float, float]]:
    calls = [c for r in cell["rows"] for c in r.get("calls") or []]
    calls += [c for ch in cell["chains"] for c in ch.get("calls") or []]
    return union(
        [
            (c["t_start"], c["t_end"])
            for c in calls
            if c.get("t_start") is not None
            and c.get("t_end") is not None
            and (kind is None or c["kind"] == kind)
        ]
    )


def overlap_stats(tr: Trace) -> dict:
    cell = tr.cell
    iv = {k: vllm_iv(cell, k) for k in ("rewrite", "generate")}
    iv["any"] = vllm_iv(cell, None)
    bins = {"none": (0, 1e-9), "partial": (1e-9, 0.5), "mostly": (0.5, 1.01)}
    per: dict = defaultdict(lambda: defaultdict(list))
    infl = defaultdict(float)
    exec_ov = defaultdict(float)
    for j in tr.ran:
        nb = j.get("n_batches") or 0
        if not nb or not j.get("forward_s"):
            continue
        dur = max(j["t_end"] - j["t_start"], 1e-9)
        frac = covered(j["t_start"], j["t_end"], iv["any"]) / dur
        for k in ("rewrite", "generate", "any"):
            exec_ov[k] += covered(j["t_start"], j["t_end"], iv[k])
        b = next(n for n, (lo, hi) in bins.items() if lo <= frac < hi)
        per[j["kind"]][b].append(j["forward_s"] / nb)
    out = {"per_pair_forward_s": {}, "t5_exec_overlap_s": dict(exec_ov)}
    for k, d in per.items():
        solo = med(d["none"])
        out["per_pair_forward_s"][k] = {
            b: {"n": len(v), "p50": med(v), "mean": mean(v)} for b, v in d.items()
        } | {"solo_p50": solo}
        if solo:
            for v in d.values():
                infl[k] += sum(x - solo for x in v)
    out["busy_inflation_vs_solo_s"] = dict(infl)
    # 정의 대조: stage overlap (grading 대기 포함) vs exec overlap (grading 실행 x 자기 rewrite)
    st, ex = [], []
    for rid, r in tr.rows.items():
        ch = tr.chain.get(rid)
        if not ch or not ch.get("speculative"):
            continue
        s = ch.get("steps") or {}
        g0 = r["decided_at"] - r["grading_wall"]
        c0 = (s.get("rewrite") or {}).get("t_start")
        c1 = ((s.get("web_search") or s.get("rewrite")) or {}).get("t_end")
        if c0 is not None and c1 is not None:
            st.append(max(0.0, min(r["decided_at"], c1) - max(g0, c0)))
        gj = tr.by_id.get(r.get("grading_job"))
        rw = next((c for c in ch.get("calls") or [] if c["kind"] == "rewrite"), None)
        if gj and rw and gj.get("t_start") is not None:
            ex.append(max(0.0, min(gj["t_end"], rw["t_end"]) - max(gj["t_start"], rw["t_start"])))
    out["definition_check"] = {
        "n_speculative": len(st),
        "stage_overlap_mean_s": mean(st),
        "stage_overlap_frac_gt0": (sum(x > 0 for x in st) / len(st)) if st else None,
        "exec_overlap_own_rewrite_mean_s": mean(ex),
        "exec_overlap_own_rewrite_frac_gt0": (sum(x > 0 for x in ex) / len(ex)) if ex else None,
    }
    # 버린 rewrite (correct 의 speculative rewrite) 가 vLLM 에 쓴 시간
    wr = [
        c
        for rid, ch in tr.chain.items()
        if ch.get("speculative") and tr.action.get(rid) == "correct"
        for c in ch.get("calls") or []
        if c["kind"] == "rewrite"
    ]
    out["wasted_rewrite"] = {
        "n": len(wr),
        "wall_sum_s": sum(c.get("wall") or 0.0 for c in wr),
        "out_tokens": sum(c.get("out_tokens") or 0 for c in wr),
    }
    return out


# ---------------------------------------------------------------- A5 system
def system_stats(tr: Trace, c: int) -> dict:
    rows = list(tr.rows.values())
    T = tr.makespan
    admits = sorted(r["t_start"] for r in rows)
    ends = sorted(r["t_end"] for r in rows)
    ev = sorted([(a, 1) for a in admits] + [(e, -1) for e in ends])
    n = 0
    last = 0.0
    full = 0.0
    for t, d in ev:
        if n >= c:
            full += t - last
        n += d
        last = t
    sum_e2e = sum(r["e2e_latency"] for r in rows)
    return {
        "n": len(rows),
        "makespan_s": T,
        "throughput_rps": len(rows) / T if T else None,
        "steady_throughput_rps": steady_thr(rows, c),
        "steady_defined": len(rows) > 2 * c + 1,
        "sum_e2e_s": sum_e2e,
        "mean_in_flight": sum_e2e / T if T else None,
        "time_at_full_concurrency_s": full,
        "first_end": ends[0] if ends else None,
        "last_admit": admits[-1] if admits else None,
        "tail_after_last_admit_s": (T - admits[-1]) if admits else None,
        "end_times": ends,
        "n_forward_pairs_total": sum(j.get("n_forward") or 0 for j in tr.jobs),
        "t5_busy_total_s": sum(j.get("busy_s") or 0.0 for j in tr.jobs),
        "action_counts": _count(tr.action.values()),
    }


def p95_sensitivity(reqs: list[dict]) -> dict:
    xs = sorted(r["e2e"] for r in reqs)
    top = sorted(reqs, key=lambda r: -r["e2e"])[:3]
    return {
        "p95": pct(xs, 0.95),
        "p95_drop_top1": pct(xs[:-1], 0.95),
        "p95_drop_top2": pct(xs[:-2], 0.95),
        "p95_rank_note": f"n={len(xs)}: p95 = 정렬 {(len(xs) - 1) * 0.95:.2f} 번째 (0부터) 보간",
        "top3": [{"index": r["index"], "action": r["action"], "e2e": r["e2e"]} for r in top],
    }


# ---------------------------------------------------------------- render
def f(x, nd=1):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def ci(x) -> str:
    return "-" if not x else f"[{x[0]:.1f}, {x[1]:.1f}]"


def table(head: list[str], rows: list[list]) -> list[str]:
    return [
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
        *("| " + " | ".join(f(x) if not isinstance(x, str) else x for x in r) + " |" for r in rows),
    ]


def render(name: str, data: dict) -> str:
    L = [f"# Trace 분석 {name} (측정값만, 해석은 별도)", ""]
    for ck, cd in data["cells"].items():
        modes = list(cd["modes"])
        L += [f"## {ck}", "", "### A5 시스템 지표", ""]
        L += table(
            [
                "mode",
                "n",
                "makespan",
                "thr",
                "steady thr",
                "sum E2E",
                "평균 동시",
                "c 개 유지 s",
                "마지막 admit 후",
                "T5 busy",
                "T5 idle",
                "forward pairs",
            ],
            [
                [
                    m,
                    s["n"],
                    s["makespan_s"],
                    f(s["throughput_rps"], 4),
                    f(s["steady_throughput_rps"], 4) if s["steady_defined"] else "정의 안 됨",
                    s["sum_e2e_s"],
                    f(s["mean_in_flight"], 2),
                    s["time_at_full_concurrency_s"],
                    s["tail_after_last_admit_s"],
                    cd["modes"][m]["queue"]["t5_busy_union_s"],
                    cd["modes"][m]["queue"]["t5_idle_s"],
                    s["n_forward_pairs_total"],
                ]
                for m in modes
                for s in [cd["modes"][m]["system"]]
            ],
        )
        L += ["", "### A1 Correct 요청 분해 (평균 s)", ""]
        keys = [
            "grading_wall",
            "wait_correction",
            "int_pre_submit",
            "int_qwait",
            "int_exec",
            "post_correction_wait",
            "cancel_lag",
            "ext_submit_rel_decision",
            "generation",
            "e2e",
        ]
        L += table(
            ["mode", "n", *keys],
            [
                [
                    m,
                    cd["modes"][m]["correct"]["n"],
                    *[cd["modes"][m]["correct"][k]["mean"] for k in keys],
                ]
                for m in modes
            ],
        )
        L += ["", "internal 이 queue 에서 기다리는 동안 T5 가 실행한 작업 (Correct 평균 s):", ""]
        ak = ["external_early", "external_after_decision", "grading", "internal_refine"]
        L += table(
            ["mode", *ak, "자기 ext status", "cancel_effect", "ext forward"],
            [
                [
                    m,
                    *[cd["modes"][m]["correct"]["int_ahead_mean_s"].get(k) for k in ak],
                    json.dumps(cd["modes"][m]["correct"]["ext_status"]),
                    json.dumps(cd["modes"][m]["correct"]["ext_cancel_effect"]),
                    cd["modes"][m]["correct"]["ext_forward_pairs"],
                ]
                for m in modes
            ],
        )
        L += ["", "### A2 T5 queue", ""]
        L += table(
            [
                "mode",
                "kind",
                "n",
                "qwait mean",
                "qwait p95",
                "qwait sum",
                "busy mean",
                "busy p50",
                "busy max",
                "pairs",
            ],
            [
                [
                    m,
                    k,
                    v["n"],
                    v["qwait_mean"],
                    v["qwait_p95"],
                    v["qwait_sum"],
                    f(v["busy_mean"], 2),
                    f(v["busy_p50"], 2),
                    f(v["busy_max"], 2),
                    v["pairs_sum"],
                ]
                for m in modes
                for k, v in cd["modes"][m]["queue"]["per_kind"].items()
            ],
        )
        L += ["", "포화 (backlog) vs HOL:", ""]
        L += table(
            [
                "mode",
                "backlog 평균 s",
                "backlog peak s",
                "queue len 평균",
                "짧은 job",
                "ext 에 막힘",
                "HOL 횟수",
                "짧은 job 대기 합",
                "ext(판정 전)",
                "ext(판정 후)",
                "grading",
                "internal",
                "ext 비중",
            ],
            [
                [
                    m,
                    q["backlog_work_mean_s"],
                    q["backlog_work_peak_s"],
                    f(q["queue_len_mean"], 2),
                    h["n_short_jobs"],
                    h["n_blocked_by_ext"],
                    h["n_events"],
                    h["wait_sum"],
                    h["ahead_sum"].get("external_early"),
                    h["ahead_sum"].get("external_after_decision"),
                    h["ahead_sum"].get("grading"),
                    h["ahead_sum"].get("internal_refine"),
                    f(h["ext_share_of_wait"], 3),
                ]
                for m in modes
                for q in [cd["modes"][m]["queue"]]
                for h in [q["hol"]]
            ],
        )
        L += ["", "### A3 판정별 (평균 s) / 짝 비교", ""]
        bk = [
            "e2e",
            "grading_wall",
            "wait_correction",
            "int_qwait",
            "ext_qwait",
            "ext_submit_rel_decision",
            "post_correction_wait",
        ]
        L += table(
            ["mode", "action", "n", *bk, "critical"],
            [
                [m, a, v["n"], *[v[k] for k in bk], json.dumps(v["critical"])]
                for m in modes
                for a, v in cd["modes"][m]["by_action"].items()
            ],
        )
        for mm, p in (cd.get("paired") or {}).items():
            if not p:
                continue
            L += ["", f"{mm} - B 짝 차이 (n={p['n']}, 평균 / 95% CI):", ""]
            L += table(
                ["구성", *["all", *ACTS]],
                [
                    [
                        k,
                        *[f"{f(p[k][a]['mean'])} {ci(p[k][a]['ci95'])}" for a in ("all", *ACTS)],
                    ]
                    for k in ("e2e", "grading", "wait_correction", "generation")
                ],
            )
        L += ["", "P95 민감도:", ""]
        L += table(
            ["mode", "p95", "상위1 제외", "상위2 제외", "상위 3 (index/action/E2E)"],
            [
                [
                    m,
                    s["p95"],
                    s["p95_drop_top1"],
                    s["p95_drop_top2"],
                    ", ".join(f"{t['index']}/{t['action'][:3]}/{t['e2e']:.0f}" for t in s["top3"]),
                ]
                for m in modes
                for s in [cd["modes"][m]["p95"]]
            ],
        )
        L += ["", "### A4 실행 중첩 (T5 실행 구간 x vLLM 호출)", ""]
        rows = []
        for m in modes:
            o = cd["modes"][m]["overlap"]
            for k, d in o["per_pair_forward_s"].items():
                rows.append(
                    [
                        m,
                        k,
                        *[
                            f"{f(d.get(b, {}).get('p50'), 3)} ({d.get(b, {}).get('n', 0)})"
                            for b in ("none", "partial", "mostly")
                        ],
                        f(o["busy_inflation_vs_solo_s"].get(k)),
                        f(o["t5_exec_overlap_s"].get("rewrite")),
                        f(o["t5_exec_overlap_s"].get("generate")),
                    ]
                )
        L += table(
            [
                "mode",
                "kind",
                "pair s 무중첩",
                "부분 (<50%)",
                "대부분 (>=50%)",
                "busy 증가 (vs 무중첩 p50) s",
                "T5 x rewrite s",
                "T5 x generate s",
            ],
            rows,
        )
        L += ["", "정의 대조 (speculative 요청):", ""]
        L += table(
            [
                "mode",
                "n",
                "stage overlap mean s",
                "stage >0 비율",
                "exec (자기 rewrite) mean s",
                "exec >0 비율",
                "버린 rewrite n",
                "버린 rewrite wall s",
            ],
            [
                [
                    m,
                    d["n_speculative"],
                    d["stage_overlap_mean_s"],
                    f(d["stage_overlap_frac_gt0"], 2),
                    d["exec_overlap_own_rewrite_mean_s"],
                    f(d["exec_overlap_own_rewrite_frac_gt0"], 2),
                    o["wasted_rewrite"]["n"],
                    o["wasted_rewrite"]["wall_sum_s"],
                ]
                for m in modes
                for o in [cd["modes"][m]["overlap"]]
                for d in [o["definition_check"]]
            ],
        )
        L += [""]
    L += [
        "정의: stage overlap = [grading submit, 판정] x [rewrite 시작, web 끝] (queue 대기 포함). "
        "exec overlap = grading job 실제 실행 [t_start, t_end] x 자기 rewrite 호출. "
        "ahead = 그 job 의 queue 대기 구간에 T5 가 실행한 다른 job 시간 (FIFO 면 합 ≈ 대기). "
        "external_early = 소유 요청 판정 전에 submit 된 external job (C 만 가능). "
        "backlog = 대기 중 job 의 실행 시간 합의 시간 평균 (포화 정도). "
        "평균 동시 = sum E2E / makespan (Little)."
    ]
    return "\n".join(L)


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: str(kv[0])))


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "c2_gating" / "analysis"))
    a = ap.parse_args(argv)
    cells = load_cells(a.runs)
    data: dict = {"runs": a.runs, "cells": {}}
    all_req, all_jobs = [], []
    for c in sorted({c for _, c in cells}):
        cd: dict = {"modes": {}, "paired": {}}
        for m in ("B", "C", "Cbn"):
            cell = cells.get((m, c))
            if not cell:
                continue
            tr = Trace(cell)
            reqs = request_rows(tr, m)
            all_req += [{"concurrency": c, **r} for r in reqs]
            all_jobs += [
                {
                    "mode": m,
                    "concurrency": c,
                    "owner_action": tr.action.get(j["request_id"]),
                    "category": tr.cat(j),
                    **{k: v for k, v in j.items() if k != "n_tokens"},
                }
                for j in tr.jobs
            ]
            cd["modes"][m] = {
                "system": system_stats(tr, c),
                "correct": summarize_correct(reqs),
                "by_action": by_action(
                    reqs,
                    [
                        "e2e",
                        "grading_wall",
                        "wait_correction",
                        "int_qwait",
                        "ext_qwait",
                        "ext_submit_rel_decision",
                        "post_correction_wait",
                    ],
                ),
                "queue": queue_stats(tr),
                "overlap": overlap_stats(tr),
                "p95": p95_sensitivity(reqs),
            }
        cd["paired"] = {m: paired(cells, c, m) for m in ("C", "Cbn") if (m, c) in cells}
        data["cells"][f"c{c}"] = cd
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    (d / "trace.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    for fname, rows in (("requests.csv", all_req), ("jobs.csv", all_jobs)):
        keys = sorted({k for r in rows for k in r})
        with open(d / fname, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    text = render(a.name, data)
    (d / "trace_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
