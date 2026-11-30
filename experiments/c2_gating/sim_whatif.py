"""GPU 경합 제거 가정 시뮬레이션 (P4, CPU 전용) — **조건부 추정이며 성능 입증 실험이 아니다.**

    uv run python experiments/c2_gating/sim_whatif.py \
        results/c2_gating/controlled_replay/quick/htmlp_q1_c1_q20 \
        results/c2_gating/controlled_replay/quick/htmlp_q1_c16_q32 --name htmlp_q1_whatif
-> results/c2_gating/analysis/<name>/{whatif_report.md, whatif.json, requests_whatif.csv}

질문: "T5 와 vLLM 이 GPU 를 공유해서 생긴 초과 시간 중 r (0/25/50/75/100%) 이 사라진다면
(GPU 분리 가정)
B / C / Cbn 의 E2E·분기별 지연·throughput 은 어떻게 되는가? 그 변화는 scheduling 정책 효과와 어떻게
다른가?" r=0 은 같은 시뮬레이터의 현재 상태 (측정 trace 재현).

경합 초과 시간 [추정] (측정 trace 에서 계산한 값, 모두 '겹침이 없던 측정' 을 clean 기준으로 쓴다):
  T5 job   excess = n_forward x max(0, 측정 forward pair 시간 - clean forward pair 시간)
           clean: grading = 같은 질문의 B c=1 grading (판정 전이라 vLLM 과 겹치지 않음, 같은 입력
           텐서),
                  없으면 / internal·external = c=1 셀에서 vLLM 호출과 거의 겹치지 않은 (<10%) job 의
                  kind 별 forward pair 시간 중앙값 (입력이 512 토큰으로 padding 되어 pair 비용이
                  비슷).
           토큰화 (CPU) 는 바꾸지 않는다 (forward 만 GPU 경합).
  vLLM 호출 (rewrite / generate)  excess = wall x (T5 실행과 겹친 비율) x (1 - 1/s)
           s = c=1 셀에서 T5 와 많이 겹친 (>=50%) 호출 / 거의 안 겹친 (<10%) 호출의 출력 토큰당 시간
           중앙값 비. 표본이 적거나 s <= 1 이면 s = 1 (변화 없음). generation 은 요청의 gen 시간,
           rewrite
           는 chain 의 web 완료 시각에서 뺀다.
시나리오 (제거 대상):
  grading      grading job 의 T5 초과만 (Cbn 의 판정 지연 증가가 경합 때문인지에 대한 가정)
  t5_all       모든 T5 job (B 의 internal refinement 등이 rewrite / generation 과 겹친 경합 포함
  -> B 도 빨라짐)
  t5_all+vllm  t5_all + T5 가 vLLM 을 늦춘 부분 (rewrite / generation)
DAG 재계산: sim_sched.Sim 으로 요청 DAG·T5 queue 를 다시 돈다. grading 이 짧아지면 판정이 앞당겨져
  B 는 correction 경로 전체가 앞당겨지고, C / Cbn 은 판정 전에 시작한 rewrite -> web 을 더 오래
  기다릴 수
  있어 (correction overlap 감소) correction 대기 감소분이 줄 수 있다. c16 에서는 job 이 짧아져 queue
  대기도 다시 계산된다.
GPU 효과 vs scheduling 효과 (기준 = 같은 mode 의 sim FIFO, r=0). scheduling 정책은 분해를 위한
탐색용
  비교군이며 최종 정책이 아니다 (sim2 에서 확장 정책 모두 B 실측 대비 P95 개선 실패):
  GPU 효과 = sim(FIFO, r) - 기준,  scheduling 효과 = sim(정책, 0) - 기준,
  결합 = sim(정책, r) - 기준,       교호작용 = 결합 - GPU 효과 - scheduling 효과.
반영하지 않는 것 (한계): host (CPU / GIL / 토큰화) 병목은 그대로라고 가정, excess 전부를 GPU
경합으로
  가정 (실제 분리에서 일부만 사라질 수 있음 -> r 민감도), c16 vLLM 내부 batching 경합은 T5 와
  무관해 유지,
  시뮬레이터 오차 (r=0 재현 오차 표 참고) -> 측정값이 아니라 같은 시뮬레이터의 r=0 대비 변화로
  읽는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_metrics import mean, pct  # noqa: E402
from quick_report import ACTS, boot_ci, covered, load_cells, union, vllm_intervals  # noqa: E402
from sim_sched import Sim, build_specs, metrics, validation  # noqa: E402

ROOT = HERE.parents[1]
KINDS = ("grading", "internal_refine", "external_refine")
FIELD = {"grading": "grading", "internal_refine": "internal", "external_refine": "ext"}
SCENARIOS = {
    "grading": {"t5": ("grading",), "vllm": False},
    "t5_all": {"t5": KINDS, "vllm": False},
    "t5_all+vllm": {"t5": KINDS, "vllm": True},
}
NO_OV, OV = 0.10, 0.50


# ---------------------------------------------------------------- references
def t5_intervals(cell: dict) -> list[tuple[float, float]]:
    return union(
        [
            (j["t_start"], j["t_end"])
            for j in cell["jobs"]
            if j.get("t_start") is not None and j.get("t_end") and (j.get("n_forward") or 0) > 0
        ]
    )


def fwd_pp(j: dict) -> float | None:
    n = j.get("n_forward") or 0
    return j["forward_s"] / n if n and j.get("forward_s") else None


def _calls(cell: dict):
    for r in cell["rows"]:
        for c in r.get("calls") or []:
            yield r["request_id"], c
    for ch in cell["chains"]:
        for c in ch.get("calls") or []:
            yield ch["request_id"], c


def references(cells: dict) -> dict:
    """c=1 셀들에서 clean T5 pair 시간·vLLM 감속비를 추정."""
    c1 = [cell for (m, c), cell in cells.items() if c == 1]
    grading_b = {}
    if ("B", 1) in cells:
        cell = cells[("B", 1)]
        jobs = {j["job_id"]: j for j in cell["jobs"]}
        for r in cell["rows"]:
            j = jobs.get(r.get("grading_job"))
            if j and fwd_pp(j):
                grading_b[r["index"]] = fwd_pp(j)
    kind_pp: dict = defaultdict(list)
    tpt: dict = defaultdict(lambda: {"no": [], "ov": []})
    for cell in c1:
        vu, tu = vllm_intervals(cell), t5_intervals(cell)
        for j in cell["jobs"]:
            pp = fwd_pp(j)
            if pp is None or j.get("t_start") is None:
                continue
            dur = max(j["t_end"] - j["t_start"], 1e-9)
            if covered(j["t_start"], j["t_end"], vu) / dur < NO_OV:
                kind_pp[j["kind"]].append(pp)
        for _, c in _calls(cell):
            if c.get("t_start") is None or not c.get("out_tokens") or not c.get("wall"):
                continue
            frac = covered(c["t_start"], c["t_end"], tu) / max(c["wall"], 1e-9)
            g = "no" if frac < NO_OV else ("ov" if frac >= OV else None)
            if g:
                tpt[c["kind"]][g].append(c["wall"] / c["out_tokens"])
    slow = {}
    for k in ("rewrite", "generate"):
        a, b = tpt[k]["no"], tpt[k]["ov"]
        s = (pct(b, 0.5) / pct(a, 0.5)) if len(a) >= 3 and len(b) >= 3 and pct(a, 0.5) else None
        slow[k] = {
            "n_no_overlap": len(a),
            "n_overlap": len(b),
            "s_raw": s,
            "s_used": s if s and s > 1 else 1.0,
        }
    return {
        "grading_b_c1": grading_b,
        "kind_clean_pp": {k: pct(v, 0.5) for k, v in kind_pp.items()},
        "kind_clean_n": {k: len(v) for k, v in kind_pp.items()},
        "vllm_slowdown": slow,
    }


def cell_excess(cell: dict, ref: dict) -> dict:
    """질문별 초과 시간 (s): t5[(index, kind)], gen[index], rewrite[index] + 요약."""
    jobs = {j["job_id"]: j for j in cell["jobs"]}
    chains = {c["request_id"]: c for c in cell["chains"]}
    idx = {r["request_id"]: r["index"] for r in cell["rows"] if not r.get("error")}
    t5: dict = defaultdict(float)
    info = {
        k: {"n_jobs": 0, "fallback_kind_median": 0, "excess_s": 0.0, "raw_s": 0.0} for k in KINDS
    }
    owner: dict = {}
    for r in cell["rows"]:
        if r.get("error"):
            continue
        for jid in [r.get("grading_job"), *(r.get("internal_refine_jobs") or [])]:
            owner[jid] = r["index"]
    for rid, ch in chains.items():
        for jid in ch.get("external_refine_jobs") or []:
            if rid in idx:
                owner[jid] = idx[rid]
    for jid, i in owner.items():
        j = jobs.get(jid)
        pp = fwd_pp(j) if j else None
        if pp is None or j["kind"] not in KINDS:
            continue
        k = j["kind"]
        ref_pp = ref["grading_b_c1"].get(i) if k == "grading" else None
        if ref_pp is None:
            ref_pp = ref["kind_clean_pp"].get(k)
            info[k]["fallback_kind_median"] += 1
        if ref_pp is None:
            continue
        d = (pp - ref_pp) * j["n_forward"]
        info[k]["n_jobs"] += 1
        info[k]["raw_s"] += d
        info[k]["excess_s"] += max(0.0, d)
        t5[(i, k)] += max(0.0, d)
    tu = t5_intervals(cell)
    gen: dict = defaultdict(float)
    rw: dict = defaultdict(float)
    for rid, c in _calls(cell):
        k = c.get("kind")
        s = ref["vllm_slowdown"].get(k, {}).get("s_used", 1.0)
        if rid not in idx or s <= 1 or c.get("t_start") is None or not c.get("wall"):
            continue
        frac = covered(c["t_start"], c["t_end"], tu) / max(c["wall"], 1e-9)
        e = c["wall"] * min(1.0, frac) * (1 - 1 / s)
        (gen if k == "generate" else rw)[idx[rid]] += e
    info["vllm_generate_excess_s"] = sum(gen.values())
    info["vllm_rewrite_excess_s"] = sum(rw.values())
    return {"t5": dict(t5), "gen": dict(gen), "rewrite": dict(rw), "info": info}


def apply(specs, ex: dict, r: float, scen: dict):
    new = []
    for s in specs:
        ch = {}
        for k in scen["t5"]:
            js = getattr(s, FIELD[k])
            e = ex["t5"].get((s.index, k), 0.0)
            if js is None or e <= 0:
                continue
            pp = max(0.0, js.per_pair - r * e / js.n_pairs)
            ch[FIELD[k]] = replace(js, per_pair=pp, cpu_s=pp * js.n_pairs)
        if scen["vllm"]:
            g = ex["gen"].get(s.index, 0.0)
            if g > 0:
                ch["gen"] = max(0.0, s.gen - r * g)
            w = ex["rewrite"].get(s.index, 0.0)
            if w > 0 and s.chain is not None:
                ch["chain"] = {**s.chain, "to_web": max(0.0, s.chain["to_web"] - r * w)}
        new.append(replace(s, **ch) if ch else s)
    return new


# ---------------------------------------------------------------- metrics
def full_metrics(res: dict, c: int) -> dict:
    v = metrics(res, c)
    per = list(res["per"].values())
    v["grading_wall_mean"] = mean([x["grading_wall"] for x in per])
    v["wait_correction_mean"] = mean([x["wait_correction"] for x in per])
    for a in ACTS:
        v[f"p95_{a}"] = pct([x["e2e"] for x in per if x["action"] == a], 0.95)
    return v


def paired(res: dict, base: dict) -> dict:
    com = sorted(set(res["per"]) & set(base["per"]))
    out = {"n": len(com)}
    for key in ("e2e", "grading_wall", "wait_correction"):
        d = [res["per"][i][key] - base["per"][i][key] for i in com]
        out[key] = {"mean": mean(d), "sum": sum(d) if d else None, "ci95": boot_ci(d)}
    b = mean([base["per"][i]["e2e"] for i in com])
    out["e2e_rate"] = out["e2e"]["mean"] / b if b else None
    return out


def decompose(V: dict, m: str, sc: str, r: str, pol: str) -> dict | None:
    """기준 = (m, fifo, r=0). 평균 E2E / P95 / throughput 각각."""
    base = V.get((m, sc, "0.0", "fifo"))
    gpu = V.get((m, sc, r, "fifo"))
    sch = V.get((m, sc, "0.0", pol))
    both = V.get((m, sc, r, pol))
    if not all((base, gpu, sch, both)):
        return None
    out = {}
    for k in ("mean", "p95", "throughput"):
        g, s, b = gpu[k] - base[k], sch[k] - base[k], both[k] - base[k]
        out[k] = {"base": base[k], "gpu": g, "sched": s, "combined": b, "interaction": b - g - s}
    return out


# ---------------------------------------------------------------- render
def f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def pc(x):
    return "-" if x is None else f"{100 * x:+.1f}%"


def ci(c):
    return "-" if not c else f"[{c[0]:.2f}, {c[1]:.2f}]"


def rl(r: str) -> str:
    return f"{100 * float(r):g}%"


def render(name: str, data: dict) -> str:
    ref = data["reference"]
    L = [
        f"# GPU 경합 제거 가정 시뮬레이션 {name}",
        "",
        "> **가정에 따른 시뮬레이션 결과 (조건부 추정)**. 측정이 아니며 GPU 분리 후 성능을 "
        "입증하지 "
        "않는다. '공유 GPU 때문에 생긴 초과 시간 중 r 이 사라진다면' 이라는 가정 아래 측정 "
        "trace 의 요청 "
        "DAG 를 다시 계산한 값이다. host 병목·excess 추정 오차·시뮬레이터 오차는 반영하지 않는다. "
        "실제 효과는 GPU 분리 측정 (placement.sh -> compare_placement.py) 으로 확인한다.",
        "",
        f"- 시나리오: {', '.join(data['scenarios'])} / r: "
        f"{', '.join(rl(str(r)) for r in data['rates'])} / "
        f"정책: {', '.join(data['policies'])} (fifo = 측정 구현)",
        "",
        "## 경합 기준값 (측정 trace 에서 추정)",
        "",
        "- clean T5 forward pair 시간 (vLLM 과 겹침 <10%, c=1): "
        + ", ".join(
            f"{k} {f(v, 4)}s (n={ref['kind_clean_n'].get(k)})"
            for k, v in ref["kind_clean_pp"].items()
        ),
        f"- grading clean = 같은 질문 B c=1: {len(ref['grading_b_c1'])}문항",
        "- vLLM 감속비 s (T5 와 겹친 호출 / 안 겹친 호출, 출력 토큰당): "
        + ", ".join(
            f"{k} raw {f(v['s_raw'], 3)} -> 사용 {f(v['s_used'], 3)} (n "
            f"{v['n_no_overlap']}/{v['n_overlap']})"
            for k, v in ref["vllm_slowdown"].items()
        ),
        "",
    ]
    for ck, cd in data["cells"].items():
        L += [f"## {ck}", ""]
        if cd["validation"]:
            L.append(
                "시뮬레이터 재현 (fifo, r=0 vs 측정): "
                + ", ".join(
                    f"{m} mean {f(v['measured_mean'])}→{f(v['sim_mean'])} "
                    f"({pc(v['rel_err_mean'])}), "
                    f"P95 {f(v['measured_p95'])}→{f(v['sim_p95'])}"
                    for m, v in cd["validation"].items()
                )
            )
            L.append("")
        L += [
            "### 측정 경합 초과 추정 (요청 합, s)",
            "",
            "| mode | grading | internal | external | (자르지 않은 grading) | vLLM generate | "
            "vLLM rewrite |",
            "|---|---|---|---|---|---|---|",
        ]
        for m, inf in cd["excess"].items():
            L.append(
                f"| {m} | {f(inf['grading']['excess_s'])} | "
                f"{f(inf['internal_refine']['excess_s'])} | "
                f"{f(inf['external_refine']['excess_s'])} | {f(inf['grading']['raw_s'])} | "
                f"{f(inf['vllm_generate_excess_s'])} | {f(inf['vllm_rewrite_excess_s'])} |"
            )
        for sc in data["scenarios"]:
            L += [
                "",
                f"### 시나리오 `{sc}` — FIFO (측정 구현), 시뮬레이션",
                "",
                "| mode | r | mean | P95 | thr | mean c/a/i | P95 c/a/i | grading 평균 | "
                "correction 대기 평균 | Δmean vs r=0 |",
                "|" + "---|" * 10,
            ]
            for m in ("B", "C", "Cbn"):
                for r in map(str, data["rates"]):
                    v = cd["V"].get(f"{m}|{sc}|{r}|fifo")
                    if not v:
                        continue
                    b0 = cd["V"][f"{m}|{sc}|0.0|fifo"]
                    L.append(
                        f"| {m} | {rl(r)} | {f(v['mean'])} | {f(v['p95'])} | "
                        f"{f(v['throughput'], 4)} | "
                        + "/".join(f(v[f"mean_{a}"], 1) for a in ACTS)
                        + " | "
                        + "/".join(f(v[f"p95_{a}"], 1) for a in ACTS)
                        + f" | {f(v['grading_wall_mean'])} | "
                        f"{f(v['wait_correction_mean'])} | {f(v['mean'] - b0['mean'])} |"
                    )
            L += [
                "",
                "정책 효과 (같은 시나리오·r 의 B 대비, 질문 짝):",
                "",
                "| mode | r | ΔE2E [95% CI] | 개선율 | grading 증가 합/평균 | correction 대기 "
                "감소 합/평균 | 상쇄 |",
                "|" + "---|" * 7,
            ]
            for m in ("C", "Cbn"):
                for r in map(str, data["rates"]):
                    p = cd["P"].get(f"{m}|{sc}|{r}")
                    if not p:
                        continue
                    g, w = p["grading_wall"], p["wait_correction"]
                    gain = -(w["sum"] or 0.0)
                    L.append(
                        f"| {m} | {rl(r)} | {f(p['e2e']['mean'])} {ci(p['e2e']['ci95'])} | "
                        f"{pc(-p['e2e_rate'] if p['e2e_rate'] is not None else None)} | "
                        f"{f(g['sum'])}/{f(g['mean'], 3)} | "
                        f"{f(gain)}/{f(-(w['mean'] or 0.0), 3)} | "
                        f"{pc((g['sum'] or 0) / gain if gain > 0 else None).lstrip('+')} |"
                    )
        if cd["D"]:
            L += [
                "",
                "### GPU 경합 제거 효과 vs Scheduling 효과 (기준 = 같은 mode 의 sim FIFO r=0)",
                "",
                "Scheduling 정책은 효과 분해를 위한 **탐색용 비교군**이며 최종 정책이 아니다 "
                "(sim2: 확장 정책 모두 B 실측 대비 P95 개선 실패, 32문항 과적합 주의).",
                "",
                "| 시나리오 | r | mode | 정책 | 기준 mean | GPU 효과 | Scheduling 효과 | 결합 "
                "| 교호작용 | "
                "기준 P95 | GPU | Sched | 결합 | thr GPU | thr Sched | thr 결합 |",
                "|" + "---|" * 16,
            ]
            for key, dd in cd["D"].items():
                sc, r, m, pol = key.split("|")
                a, p, t = dd["mean"], dd["p95"], dd["throughput"]
                L.append(
                    f"| {sc} | {rl(r)} | {m} | {pol} | {f(a['base'])} | {f(a['gpu'])} | "
                    f"{f(a['sched'])} | "
                    f"{f(a['combined'])} | {f(a['interaction'])} | {f(p['base'])} | "
                    f"{f(p['gpu'])} | "
                    f"{f(p['sched'])} | {f(p['combined'])} | "
                    f"{pc(t['gpu'] / t['base'] if t['base'] else None)} | "
                    f"{pc(t['sched'] / t['base'] if t['base'] else None)} | "
                    f"{pc(t['combined'] / t['base'] if t['base'] else None)} |"
                )
        L.append("")
    L += [
        "읽는 법: 음수 Δ = 빨라짐. '개선율' 은 B 대비 평균 E2E 감소 (+ 가 개선). '합' 은 "
        "quick_report Q4 와 "
        "같은 질문 합, '평균' 은 요청당. grading 증가가 줄어도 correction 대기 감소가 같이 "
        "줄면 (판정이 빨라져 "
        "web 을 더 기다림) Cbn 의 이득은 그만큼 늘지 않는다. t5_all 에서는 B 도 빨라지므로 "
        "Cbn-B 차이는 "
        "작아질 수 있다.",
        "",
    ]
    return "\n".join(L)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rates", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--scenarios", default=",".join(SCENARIOS))
    ap.add_argument(
        "--policies",
        default="fifo,fifo+bypass,sjf+bypass",
        help="sim_sched 정책 (fifo = 측정 구현, 필수). 나머지는 scheduling 효과 분해용 비교군 "
        "(탐색용; 최종 정책 아님). 예: --policies fifo,fifo+bypass,sjf+bypass,dag0.1:r+bypass",
    )
    ap.add_argument("--decompose-rates", default="0.5,1")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "c2_gating" / "analysis"))
    a = ap.parse_args(argv)
    rates = [float(x) for x in a.rates.split(",")]
    if 0.0 not in rates:
        rates = [0.0, *rates]
    rates = sorted(set(rates))
    scen = a.scenarios.split(",")
    if any(s not in SCENARIOS for s in scen):
        raise SystemExit(f"--scenarios: {tuple(SCENARIOS)}")
    pols = a.policies.split(",")
    if "fifo" not in pols:
        pols = ["fifo", *pols]
    cells = load_cells(a.runs)
    ref = references(cells)
    data = {
        "runs": a.runs,
        "conditional_estimate": True,
        "rates": rates,
        "scenarios": scen,
        "policies": pols,
        "reference": {**ref, "grading_b_c1": {str(k): v for k, v in ref["grading_b_c1"].items()}},
        "cells": {},
    }
    csv_rows = []
    for c in sorted({c for _, c in cells}):
        cd: dict = {"validation": {}, "excess": {}, "V": {}, "P": {}, "D": {}}
        V, raw = {}, {}
        for m in ("B", "C", "Cbn"):
            cell = cells.get((m, c))
            if not cell:
                continue
            specs, info = build_specs(cell, m)
            ex = cell_excess(cell, ref)
            cd["excess"][m] = ex["info"]
            for sc in scen:
                for r in rates:
                    sp = apply(specs, ex, r, SCENARIOS[sc])
                    for pol in pols:
                        p_name, bp = pol.removesuffix("+bypass"), pol.endswith("+bypass")
                        res = Sim(sp, m, c, p_name, bp, info["switch_gap_s"]).run()
                        key = (m, sc, str(r), pol)
                        raw[key], V[key] = res, full_metrics(res, c)
                        cd["V"]["|".join(key)] = V[key]
                        for i, v in res["per"].items():
                            csv_rows.append(
                                {
                                    "concurrency": c,
                                    "mode": m,
                                    "scenario": sc,
                                    "rate": r,
                                    "policy": pol,
                                    "index": i,
                                    **v,
                                }
                            )
            cd["validation"][m] = validation(specs, raw[(m, scen[0], "0.0", "fifo")], cell)
        for (m, sc, r, pol), res in raw.items():
            if m != "B" and pol == "fifo" and ("B", sc, r, "fifo") in raw:
                cd["P"][f"{m}|{sc}|{r}"] = paired(res, raw[("B", sc, r, "fifo")])
        for sc in scen:
            for r in map(str, (float(x) for x in a.decompose_rates.split(","))):
                for m in ("B", "C", "Cbn"):
                    for pol in pols:
                        if pol == "fifo":
                            continue
                        dd = decompose(V, m, sc, r, pol)
                        if dd:
                            cd["D"][f"{sc}|{r}|{m}|{pol}"] = dd
        data["cells"][f"c{c}"] = cd
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    (d / "whatif.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    keys = sorted({k for r in csv_rows for k in r})
    with open(d / "requests_whatif.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)
    text = render(a.name, data)
    (d / "whatif_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
