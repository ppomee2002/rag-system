"""Quick Go/No-go 판정 리포트 (예비 실험, 반복 1 — 논문용 결과 아님).

입력: run.py 결과 폴더 하나 이상 (보통 c=1 / 20문항 run 과 c=16 / 64문항 run). 기존 조건 summary 에
더해 query / job / chain 행에서 다음을 계산한다.
  - 같은 질문끼리 짝지은 E2E 차이 (C-B, Cbn-B) 전체·action 별, bootstrap 95% CI (요청 재표집)
  - c=1 분해: grading wall (경합 비용) / 판정 -> generation 시작 (correction 대기, 숨김 이득) /
    generation
  - T5 경합: job 별 pair 당 forward 시간 vs 그 job 실행 구간이 vLLM 호출 (rewrite+generate, 모든
    요청) 과 겹친 비율
  - steady throughput: 처음·마지막 c 개 완료를 뺀 구간 (closed loop ramp-up/tail 제외)
판정 (기준은 예비 — 반복 1 이므로 CI 가 0 을 포함하면 '판정 불가'):
  Q1 c=1 Cbn E2E < B (짝 차이 CI 상한 < 0)
  Q2 c=16 C 의 B 대비 throughput 손실이 noise (--thr-noise) 를 넘고, Cbn 손실이 그보다 작음.
     C 손실이 noise 이내면 '완화할 손실 없음' (가설 전제 불성립)
  Q3 Cbn 의 Correct external T5 forward 0, 판정 전 external submit 0
  Q4 c=1: Cbn grading 증가분 합 / correction 대기 감소분 합 (>= 1 이면 경합이 이득을 모두 상쇄)

    uv run python experiments/c2_gating/quick_report.py <run_c1> <run_c16> --name q1
-> results/c2_gating/analysis/<name>/{quick_report.md, quick.json}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import read_jsonl  # noqa: E402
from c2_metrics import mean  # noqa: E402

ROOT = HERE.parents[1]
ACTS = ("correct", "ambiguous", "incorrect")


# ---------------------------------------------------------------- load
def load_cells(run_dirs: list[str]) -> dict[tuple[str, int], dict]:
    cells = {}
    for rd in run_dirs:
        for d in sorted((Path(rd) / "conds").iterdir()):
            s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            if s["cond"].get("arrival_scale") is not None:
                raise SystemExit(
                    f"{d}: fixed-arrival 조건 (closed-loop 전용 도구). arrival_report.py 사용"
                )
            key = (s["cond"]["mode"], int(s["cond"]["concurrency"]))
            if key in cells:
                raise SystemExit(f"같은 셀 중복 {key}: 반복 1 전용 리포트")
            cells[key] = {
                "dir": str(d),
                "summary": s,
                "rows": [r for r in read_jsonl(d / "queries.jsonl") if not r.get("warmup")],
                "jobs": read_jsonl(d / "t5_jobs.jsonl"),
                "chains": read_jsonl(d / "chains.jsonl"),
            }
    return cells


# ---------------------------------------------------------------- helpers
def boot_ci(xs: list[float], n: int = 2000, seed: int = 0) -> tuple | None:
    if len(xs) < 2:
        return None
    rng = random.Random(seed)
    ms = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def union(iv: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def covered(a: float, b: float, u: list[tuple[float, float]]) -> float:
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in u)


def vllm_intervals(cell: dict) -> list[tuple[float, float]]:
    iv = [
        (c["t_start"], c["t_end"])
        for r in cell["rows"]
        for c in r.get("calls") or []
        if c.get("t_start") is not None and c.get("t_end") is not None
    ]
    iv += [
        (c["t_start"], c["t_end"])
        for ch in cell["chains"]
        for c in ch.get("calls") or []
        if c.get("t_start") is not None and c.get("t_end") is not None
    ]
    return union(iv)


def steady_thr(rows: list[dict], c: int) -> float | None:
    ends = sorted(r["t_end"] for r in rows if not r.get("error"))
    if c <= 1 or len(ends) <= 2 * c + 1:
        return None
    a, b = ends[c - 1], ends[len(ends) - c - 1]
    return (len(ends) - 2 * c) / (b - a) if b > a else None


def ok_rows(cell) -> dict[int, dict]:
    return {r["index"]: r for r in cell["rows"] if not r.get("error")}


def gen_wall(r: dict) -> float | None:
    g = [c["wall"] for c in r.get("calls") or [] if c["kind"] == "generate"]
    return g[0] if g else None


def components(r: dict) -> dict:
    pre = r.get("generation_precondition") or {}
    gs = pre.get("t_generation_start")
    return {
        "e2e": r["e2e_latency"],
        "grading": r.get("grading_wall"),
        "wait_correction": (gs - r["decided_at"]) if gs is not None else None,
        "generation": gen_wall(r),
    }


# ---------------------------------------------------------------- analysis
def cell_table(cells: dict) -> dict:
    out = {}
    for (m, c), cell in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        s = cell["summary"]
        t5 = s["t5"]
        bp = t5["busy_per_request_mean_s"]
        jobs = cell["jobs"]
        act = {r["request_id"]: r.get("action") for r in cell["rows"] if not r.get("error")}
        wasted = [
            j
            for j in jobs
            if j["kind"] == "external_refine" and act.get(j["request_id"]) == "correct"
        ]
        qw = t5["queue_wait_s"]
        out[f"{m}@c{c}"] = {
            "mode": m,
            "concurrency": c,
            "n_ok": s["n_ok"],
            "n_errors": s["n_errors"],
            "throughput_rps": s["throughput_rps"],
            "steady_throughput_rps": steady_thr(cell["rows"], c),
            "e2e_mean": s["e2e"]["mean"],
            "e2e_p95": s["e2e"]["p95"],
            "e2e_by_action": {a: (s["e2e_by_action"].get(a) or {}).get("mean") for a in ACTS},
            "t5_busy_grading": bp.get("grading"),
            "t5_busy_valid_refine": (bp.get("internal_refine") or 0)
            + (bp.get("external_required") or 0),
            "t5_busy_internal": bp.get("internal_refine"),
            "t5_busy_ext_required": bp.get("external_required"),
            "t5_busy_wasted_ext": bp.get("external_wasted"),
            "t5_utilization": t5["utilization"],
            "qwait": {k: {"mean": v.get("mean"), "p95": v.get("p95")} for k, v in qw.items()},
            "wasted_ext_jobs_submitted": len(wasted),
            "wasted_ext_forward_pairs": sum(j["n_forward"] for j in wasted),
            "wasted_ext_cancel_effects": _count(j.get("cancel_effect") for j in wasted),
            "ext_submit_before_decision": s["external_submit_before_decision"],
            "waste_rewrite_n": s["waste"]["n_rewrite"],
            "waste_rewrite_s": s["waste"]["rewrite_s"],
            "precondition_violations": s["generation_precondition"]["n_violations"],
            "leak_ok": s["leak"]["ok"],
            "action_counts": s["action_counts"],
        }
    return out


def paired(cells: dict, c: int, mode: str) -> dict | None:
    B, X = cells.get(("B", c)), cells.get((mode, c))
    if not B or not X:
        return None
    rb, rx = ok_rows(B), ok_rows(X)
    common = sorted(set(rb) & set(rx))
    out = {"n": len(common)}
    for key in ("e2e", "grading", "wait_correction", "generation"):
        per = {"all": []} | {a: [] for a in ACTS}
        for i in common:
            vb, vx = components(rb[i])[key], components(rx[i])[key]
            if vb is None or vx is None:
                continue
            per["all"].append(vx - vb)
            per[rb[i]["action"]].append(vx - vb)
        out[key] = {
            k: {"n": len(v), "mean": mean(v), "sum": sum(v) if v else None, "ci95": boot_ci(v)}
            for k, v in per.items()
        }
    return out


def contention(cells: dict) -> dict:
    out = {}
    for (m, c), cell in sorted(cells.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        u = vllm_intervals(cell)
        per = defaultdict(lambda: {"no_overlap": [], "overlap": []})
        for j in cell["jobs"]:
            if not j.get("n_batches") or not j.get("forward_s") or j.get("t_start") is None:
                continue
            dur = (j["t_end"] - j["t_start"]) or 1e-9
            frac = covered(j["t_start"], j["t_end"], u) / dur
            pp = j["forward_s"] / j["n_batches"]
            per[j["kind"]]["overlap" if frac >= 0.5 else "no_overlap"].append(pp)
            per["all"]["overlap" if frac >= 0.5 else "no_overlap"].append(pp)
        cell_out = {}
        for k, v in per.items():
            a, b = mean(v["no_overlap"]), mean(v["overlap"])
            cell_out[k] = {
                "pair_s_no_overlap": a,
                "pair_s_overlap": b,
                "n_no": len(v["no_overlap"]),
                "n_ov": len(v["overlap"]),
                "slowdown": (b / a) if a and b else None,
            }
        out[f"{m}@c{c}"] = cell_out
    return out


def verdicts(tab: dict, pr: dict, thr_noise: float) -> dict:
    v = {}
    # Q1
    p = (pr.get("c1") or {}).get("Cbn")
    if p:
        e = p["e2e"]["all"]
        ci = e["ci95"]
        v["Q1"] = {
            "cbn_minus_b_mean_s": e["mean"],
            "ci95": ci,
            "by_action": {a: p["e2e"][a]["mean"] for a in ACTS},
            "verdict": (
                "판정 불가 (n 부족)"
                if ci is None
                else "YES (Cbn 이 빠름)"
                if ci[1] < 0
                else "NO (Cbn 이 느림)"
                if ci[0] > 0
                else "판정 불가 (CI 가 0 포함)"
            ),
        }
    # Q2
    B, C, N = (tab.get(f"{m}@c16") for m in ("B", "C", "Cbn"))
    if B and C and N:

        def loss(x, k):
            return None if not (x[k] and B[k]) else 1 - x[k] / B[k]

        lc, ln = loss(C, "throughput_rps"), loss(N, "throughput_rps")
        lcs, lns = loss(C, "steady_throughput_rps"), loss(N, "steady_throughput_rps")
        if lc is None or ln is None:
            verdict = "판정 불가"
        elif lc <= thr_noise:
            verdict = f"전제 불성립: C 손실 {lc:+.1%} <= noise {thr_noise:.0%} (완화할 손실 없음)"
        elif ln < lc - thr_noise:
            verdict = "YES (Cbn 손실이 C 보다 작음)"
        else:
            verdict = "NO (Cbn 이 C 손실을 완화하지 못함)"
        v["Q2"] = {
            "C_thr_loss": lc,
            "Cbn_thr_loss": ln,
            "C_steady_thr_loss": lcs,
            "Cbn_steady_thr_loss": lns,
            "C_wasted_ext_pairs": C["wasted_ext_forward_pairs"],
            "thr_noise": thr_noise,
            "verdict": verdict,
        }
    # Q3
    q3 = {}
    for k, t in tab.items():
        if t["mode"] == "Cbn":
            q3[k] = {
                "wasted_ext_forward_pairs": t["wasted_ext_forward_pairs"],
                "wasted_ext_jobs_submitted": t["wasted_ext_jobs_submitted"],
                "ext_submit_before_decision": t["ext_submit_before_decision"],
            }
    if q3:
        ok = all(
            x["wasted_ext_forward_pairs"] == 0
            and x["wasted_ext_jobs_submitted"] == 0
            and x["ext_submit_before_decision"] == 0
            for x in q3.values()
        )
        cpairs = {k: t["wasted_ext_forward_pairs"] for k, t in tab.items() if t["mode"] == "C"}
        v["Q3"] = {"cells": q3, "C_wasted_ext_pairs": cpairs, "verdict": "YES" if ok else "NO"}
    # Q4
    if p:
        cost = p["grading"]["all"]["sum"] or 0.0
        gain = -(p["wait_correction"]["all"]["sum"] or 0.0)
        ratio = (cost / gain) if gain > 0 else None
        v["Q4"] = {
            "c1_grading_increase_sum_s": cost,
            "c1_correction_wait_reduction_sum_s": gain,
            "c1_grading_increase_by_action_mean_s": {a: p["grading"][a]["mean"] for a in ACTS},
            "c1_wait_reduction_by_action_mean_s": {
                a: None
                if p["wait_correction"][a]["mean"] is None
                else -p["wait_correction"][a]["mean"]
                for a in ACTS
            },
            "offset_ratio": ratio,
            "verdict": (
                "숨김 이득 없음 (correction 대기 감소 <= 0)"
                if ratio is None
                else f"YES: 경합이 이득을 모두 상쇄 (비 {ratio:.2f})"
                if ratio >= 1
                else f"부분 상쇄 (비 {ratio:.2f})"
                if ratio >= 0.25
                else f"NO: 경합 비용 작음 (비 {ratio:.2f})"
            ),
        }
        p16 = (pr.get("c16") or {}).get("Cbn")
        if p16:
            v["Q4"]["c16_grading_wall_delta_mean_s"] = p16["grading"]["all"]["mean"]
    return v


# ---------------------------------------------------------------- report
def f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    if isinstance(x, tuple | list) and len(x) == 2:
        return f"[{f(x[0], nd)}, {f(x[1], nd)}]"
    return str(x)


def render(name, tab, pr, cont, ver, ident) -> str:
    L = [
        f"# C2 Quick Go/No-go — {name}",
        "",
        "> 예비 실험 (반복 1, 20/64문항, Controlled Replay). 논문용 결과 아님. "
        "CI 는 요청 bootstrap.",
        "",
        "## 판정",
        "",
    ]
    for q, title in (
        ("Q1", "저부하 (c=1) 에서 Cbn 이 B 보다 빠른가"),
        ("Q2", "고부하 (c=16) 에서 Cbn 이 C 의 throughput 손실을 완화하는가"),
        ("Q3", "Cbn 의 불필요한 external refinement T5 연산이 0 인가"),
        ("Q4", "T5-rewrite GPU 경합이 Cbn 이득을 상쇄하는가"),
    ):
        x = ver.get(q)
        L.append(f"- **{q}** {title}: **{x['verdict'] if x else '데이터 없음'}**")
    q1, q2, q4 = ver.get("Q1"), ver.get("Q2"), ver.get("Q4")
    if q1:
        L.append(
            f"  - Q1: Cbn-B {f(q1['cbn_minus_b_mean_s'])}s CI {f(q1['ci95'])}, action 별 "
            + ", ".join(f"{a} {f(b)}" for a, b in q1["by_action"].items())
        )
    if q2:
        L.append(
            f"  - Q2: thr 손실 C {f(q2['C_thr_loss'])} / Cbn {f(q2['Cbn_thr_loss'])}, steady C "
            f"{f(q2['C_steady_thr_loss'])} / Cbn {f(q2['Cbn_steady_thr_loss'])}, C 낭비 ext pair "
            f"{q2['C_wasted_ext_pairs']}"
        )
    if q4:
        L.append(
            f"  - Q4: c=1 grading 증가 합 {f(q4['c1_grading_increase_sum_s'])}s vs correction 대기 "
            f"감소 합 {f(q4['c1_correction_wait_reduction_sum_s'])}s"
        )
    L += [
        "",
        "## 1. 조건별",
        "",
        "| 셀 | n | thr | steady thr | E2E mean | P95 | correct | ambiguous | incorrect | 오류 "
        "| precond 위반 | 누수 OK |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, t in tab.items():
        ea = t["e2e_by_action"]
        L.append(
            f"| {k} | {t['n_ok']} | {f(t['throughput_rps'], 4)} | "
            f"{f(t['steady_throughput_rps'], 4)} | {f(t['e2e_mean'])} | {f(t['e2e_p95'])} | "
            f"{f(ea['correct'])} | {f(ea['ambiguous'])} | {f(ea['incorrect'])} | "
            f"{t['n_errors']} | {t['precondition_violations']} | {t['leak_ok']} |"
        )
    L += [
        "",
        "## 2. T5 (요청당 busy s, queue wait s)",
        "",
        "| 셀 | grading | 유효 refine (int+ext) | 낭비 ext | util | qwait grading mean/p95 | "
        "qwait internal | qwait ext | 낭비 ext job/pair | 판정 전 ext submit | 낭비 rewrite n/s |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, t in tab.items():
        q = t["qwait"]

        def qm(name, q=q):
            x = q.get(name) or {}
            return f"{f(x.get('mean'))}/{f(x.get('p95'))}"

        L.append(
            f"| {k} | {f(t['t5_busy_grading'])} | {f(t['t5_busy_valid_refine'])} | "
            f"{f(t['t5_busy_wasted_ext'])} | {f(t['t5_utilization'])} | {qm('grading')} | "
            f"{qm('internal_refine')} | {qm('external_required')} | "
            f"{t['wasted_ext_jobs_submitted']}/{t['wasted_ext_forward_pairs']} | "
            f"{t['ext_submit_before_decision']} | {t['waste_rewrite_n']}/"
            f"{f(t['waste_rewrite_s'], 1)} |"
        )
    L += ["", "## 3. B 대비 짝 차이 (X - B, s, 평균 [95% CI])", ""]
    for c, per in pr.items():
        for m, p in per.items():
            if not p:
                continue
            L += [
                f"### {m} vs B @ {c} (n={p['n']})",
                "",
                "| 구성 | 전체 | correct | ambiguous | incorrect |",
                "|---|---|---|---|---|",
            ]
            for key in ("e2e", "grading", "wait_correction", "generation"):
                cells_ = [f"{f(p[key][a]['mean'])} {f(p[key][a]['ci95'])}" for a in ("all", *ACTS)]
                L.append(f"| {key} | " + " | ".join(cells_) + " |")
            L.append("")
    L += [
        "grading = 판정까지 wall (경합 비용), wait_correction = 판정 -> generation 시작 "
        "(correction 대기, 음수 = 숨김 이득).",
        "",
        "## 4. T5 경합 (pair 당 forward s: vLLM 호출과 겹침 < 50% vs >= 50%)",
        "",
        "| 셀 | kind | 겹침 없음 (n) | 겹침 (n) | slowdown |",
        "|---|---|---|---|---|",
    ]
    for k, per in cont.items():
        for kind, x in sorted(per.items()):
            L.append(
                f"| {k} | {kind} | {f(x['pair_s_no_overlap'], 4)} ({x['n_no']}) | "
                f"{f(x['pair_s_overlap'], 4)} ({x['n_ov']}) | {f(x['slowdown'])} |"
            )
    L += ["", "## 5. 동일성 (run 별, 조건 간 같은 질문)", ""]
    for rd, idn in ident.items():
        L.append(f"- `{rd}`: n_mismatch {idn.get('n_mismatch')}")
    L.append("")
    return "\n".join(L)


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--thr-noise", type=float, default=0.05, help="throughput 손실 noise (예비)")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "c2_gating" / "analysis"))
    a = ap.parse_args(argv)
    cells = load_cells(a.runs)
    tab = cell_table(cells)
    concs = sorted({c for _, c in cells})
    pr = {f"c{c}": {m: paired(cells, c, m) for m in ("C", "Cbn")} for c in concs}
    cont = contention(cells)
    ver = verdicts(tab, pr, a.thr_noise)
    ident = {}
    for rd in a.runs:
        s = json.loads((Path(rd) / "summary.json").read_text(encoding="utf-8"))
        ident[rd] = s.get("identity", {})
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    data = {"cells": tab, "paired": pr, "contention": cont, "verdicts": ver, "identity": ident}
    (d / "quick.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    text = render(a.name, tab, pr, cont, ver, ident)
    (d / "quick_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
