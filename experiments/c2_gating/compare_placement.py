"""GPU 공유 / 분리 배치 비교 + 비용 (P5, CPU 전용). 측정 run 만 읽는다.

    uv run python experiments/c2_gating/compare_placement.py \
        --shared    <run>_shared_r1 <run>_shared_r2 ... \
        --separated <run>_separated_r1 ... \
        --name htmlp_q1_placement [--price-per-gpu-hour 0.9]
-> results/c2_gating/analysis/<name>/{placement_report.md, placement.json, questions.csv}
(server/placement.sh report 가 run 을 모아 부른다)

설계 (2 배치 x 3 정책, 질문 짝):
  GPU 효과      X_분리 - X_공유              (정책 X 고정)
  정책 효과     Cbn - B, C - B               (배치 고정)
  교호작용      (Cbn-B)_분리 - (Cbn-B)_공유   -> 음수면 '분리가 Cbn 을 더 낫게 만든다'
  반복은 질문별 평균으로 합친 뒤 질문 단위 bootstrap CI.
확인 항목 (사전 정의):
  H1 c=1 분리에서 Cbn-B grading 증가가 사라지는가 (CI 가 0 포함 / 공유 대비 감소율)
  H2 Cbn 의 correction 대기 감소가 분리에서도 유지되는가 (분리/공유 비)
  H3 c=1 Cbn 평균 E2E 개선율 (배치별)
  H4 c=16 HOL: grading job 이 queue 에서 external_refine 실행 뒤에서 기다린 시간
Host 병목 분해 (t5_service.profile_host=true run 만): grading 벽시간을
  submit 전 / queue / 토큰화 (CPU, off-CPU) / launch (CPU, off-CPU) / GPU sync / D2H / 기타 /
  판정 전달 로 나누고 Cbn-B 증가분을 성분별로 본다. host.csv (run.host_sample_ms) 로 grading
  동안 host CPU 포화·run queue·vLLM CPU·swap 을 붙인다.
  [측정] 과 [추정] 을 구분한다:
    [측정] 각 성분의 벽시간 (perf_counter), T5 worker thread 의 CPU 시간 (thread_time),
           off-CPU 시간 (= 벽시간 - thread CPU, 두 측정값의 차), host CPU busy 비율·run queue·
           vLLM / 이 프로세스 CPU 사용·swap (/proc), GPU utilization (nvidia-smi), queue 대기·HOL
           (job 시각).
    [추정] 원인 귀속: 'GIL', 'OS CPU 경합', 'GPU 경합', '메모리 압박' 은 직접 잰 것이 아니라 위
           측정값의 조합으로 고른 해석이다. 예: off-CPU 증가 + host CPU 여유 -> GIL 의심,
           off-CPU 증가 + host CPU 포화 -> OS 스케줄링 의심, sync 대기 증가 -> GPU 쪽 의심
           (sync 는 GPU 가 아직 일하는 시간이며 경합인지는 공유/분리 비교로만 판단).
           launch 구간에 HF 내부의 암묵적 동기화가 있으면 GPU 시간이 launch 로 섞일 수 있다.
비용 (1,000 요청 기준, 단위 명시):
  할당 GPU-시간/1k 요청 = 할당 GPU 수 x makespan(h) x 1000 / 성공 요청 수   (실제 비용 = x 단가)
  사용 GPU-시간/1k 요청 = sum_g (nvidia-smi utilization.gpu 평균/100) x makespan(h) x 1000 / 요청 수
  (utilization.gpu = kernel 이 돈 시간 비율, SM 점유율 아님). 공유 배치는 증설 안 함 가정 (기본 2장)
  과 실험 서버 실제 할당 (3장) 을 모두 계산.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import read_jsonl  # noqa: E402
from c2_metrics import mean  # noqa: E402
from quick_report import ACTS, boot_ci, components, load_cells  # noqa: E402

ROOT = HERE.parents[1]
ENVS = ("shared", "separated")
COMP = ("e2e", "grading", "wait_correction", "generation")
HOST_PARTS = (
    "pre_submit",
    "queue",
    "tok_cpu",
    "tok_offcpu",
    "launch_cpu",
    "launch_offcpu",
    "gpu_sync",
    "d2h_post",
    "worker_other",
    "handoff",
)


# ---------------------------------------------------------------- load
def load_env(runs: list[str], expect: str) -> dict:
    cells: dict = defaultdict(list)  # (mode, c) -> [cell]
    meta = []
    for rd in runs:
        p = Path(rd)
        m = json.loads((p / "run_meta.json").read_text(encoding="utf-8"))
        pl = m.get("placement") or {}
        meta.append(
            {
                "run": rd,
                "placement_derived": pl.get("placement_derived"),
                "t5_gpus": pl.get("t5_cuda_visible_devices"),
                "vllm_gpus": pl.get("vllm_cuda_visible_devices"),
                "matches": pl.get("placement_derived") == expect,
                "git": (m.get("git") or {}).get("commit"),
                "n_cpu": pl.get("n_cpu"),
                "mem_total_mib": pl.get("mem_total_mib"),
            }
        )
        for k, cell in load_cells([rd]).items():
            cell["placement"] = pl
            cells[k].append(cell)
    return {"cells": dict(cells), "meta": meta}


def load_profile(cell: dict) -> list[dict] | None:
    p = Path(cell["dir"]) / "t5_profile.jsonl"
    return read_jsonl(p) if p.exists() else None


def load_host(cell: dict) -> list[dict] | None:
    p = Path(cell["dir"]) / "host.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


# ---------------------------------------------------------------- per question
def per_question(cells: list[dict]) -> dict[int, dict]:
    """반복 평균: index -> {action, e2e, grading, wait_correction, generation}."""
    acc: dict = defaultdict(lambda: defaultdict(list))
    act = {}
    for cell in cells:
        for r in cell["rows"]:
            if r.get("error"):
                continue
            act[r["index"]] = r["action"]
            for k, v in components(r).items():
                if v is not None:
                    acc[r["index"]][k].append(v)
    return {i: {"action": act[i], **{k: mean(v) for k, v in d.items()}} for i, d in acc.items()}


def diff(x: dict, y: dict, key: str) -> list[tuple[int, float, str]]:
    com = sorted(set(x) & set(y))
    return [
        (i, x[i][key] - y[i][key], y[i]["action"])
        for i in com
        if x[i].get(key) is not None and y[i].get(key) is not None
    ]


def summarize(d: list[tuple[int, float, str]]) -> dict:
    xs = [v for _, v, _ in d]
    return {
        "n": len(xs),
        "mean": mean(xs),
        "sum": sum(xs) if xs else None,
        "ci95": boot_ci(xs),
        "by_action": {a: mean([v for _, v, aa in d if aa == a]) for a in ACTS},
    }


def interaction(qs: dict, c: int, mode: str, key: str) -> dict | None:
    try:
        sep = {i: v for i, v, _ in diff(qs["separated"][(mode, c)], qs["separated"][("B", c)], key)}
        sh = {i: v for i, v, _ in diff(qs["shared"][(mode, c)], qs["shared"][("B", c)], key)}
    except KeyError:
        return None
    act = qs["shared"][("B", c)]
    return summarize([(i, sep[i] - sh[i], act[i]["action"]) for i in sorted(set(sep) & set(sh))])


# ---------------------------------------------------------------- cell metrics
def cell_metrics(cells: list[dict]) -> dict:
    s = [c["summary"] for c in cells]

    def agg(get):
        xs = [get(x) for x in s if get(x) is not None]
        return {"mean": mean(xs), "min": min(xs) if xs else None, "max": max(xs) if xs else None}

    return {
        "n_reps": len(cells),
        "e2e_mean": agg(lambda x: x["e2e"]["mean"]),
        "e2e_p95": agg(lambda x: x["e2e"]["p95"]),
        "throughput_rps": agg(lambda x: x["throughput_rps"]),
        "makespan_s": agg(lambda x: x.get("makespan_s")),
        "by_action": {
            a: agg(lambda x, a=a: (x["e2e_by_action"].get(a) or {}).get("mean")) for a in ACTS
        },
    }


# ---------------------------------------------------------------- HOL (H4)
def hol(cells: list[dict]) -> dict:
    """grading job 의 queue 대기 중 T5 worker 가 external_refine 을 실행한 시간."""
    waits, behind_ext = [], []
    for cell in cells:
        jobs = [j for j in cell["jobs"] if j.get("t_start") is not None and j.get("t_end")]
        ext = sorted((j["t_start"], j["t_end"]) for j in jobs if j["kind"] == "external_refine")
        for g in jobs:
            if g["kind"] != "grading" or g.get("t_submit") is None:
                continue
            a, b = g["t_submit"], g["t_start"]
            waits.append(max(0.0, b - a))
            behind_ext.append(sum(max(0.0, min(b, e) - max(a, s)) for s, e in ext))
    tot = sum(waits)
    return {
        "n_grading_jobs": len(waits),
        "grading_queue_wait_mean_s": mean(waits),
        "grading_queue_wait_sum_s": tot,
        "behind_external_mean_s": mean(behind_ext),
        "behind_external_sum_s": sum(behind_ext),
        "behind_external_frac": (sum(behind_ext) / tot) if tot else None,
    }


# ---------------------------------------------------------------- host decomposition
def grading_parts(cell: dict) -> dict[int, dict] | None:
    prof = load_profile(cell)
    if prof is None:
        return None
    prof.sort(key=lambda e: e["t"])
    ts = [e["t"] for e in prof]
    host = load_host(cell)
    hts = [h["t"] for h in host] if host else []
    jobs = {j["job_id"]: j for j in cell["jobs"]}
    out = {}
    for r in cell["rows"]:
        if r.get("error") or r.get("grading_job") not in jobs:
            continue
        j = jobs[r["grading_job"]]
        if j.get("t_start") is None or j.get("t_end") is None:
            continue
        lo, hi = bisect.bisect_left(ts, j["t_start"]), bisect.bisect_right(ts, j["t_end"])
        ev = prof[lo:hi]
        enc = [e for e in ev if e["ev"] == "enc"]
        fwd = [e for e in ev if e["ev"] == "fwd"]
        tok_w, tok_c = sum(e["wall"] for e in enc), sum(e["cpu"] for e in enc)
        l_w, l_c = sum(e["launch_wall"] for e in fwd), sum(e["launch_cpu"] for e in fwd)
        sync, post = sum(e["sync_wall"] for e in fwd), sum(e["post_wall"] for e in fwd)
        service = j["t_end"] - j["t_start"]
        g_start = r["decided_at"] - r["grading_wall"]
        d = {
            "action": r["action"],
            "grading": r["grading_wall"],
            "pre_submit": max(0.0, j["t_submit"] - g_start),
            "queue": max(0.0, j["t_start"] - j["t_submit"]),
            "tok_cpu": tok_c,
            "tok_offcpu": max(0.0, tok_w - tok_c),
            "launch_cpu": l_c,
            "launch_offcpu": max(0.0, l_w - l_c),
            "gpu_sync": sync,
            "d2h_post": post,
            "worker_other": max(0.0, service - tok_w - l_w - sync - post),
            "handoff": max(0.0, r["decided_at"] - j["t_end"]),
        }
        if host:
            a, b = bisect.bisect_left(hts, j["t_start"]), bisect.bisect_right(hts, j["t_end"] + 0.2)
            hs = host[a:b]
            if hs:
                for k in (
                    "sys_busy_frac",
                    "procs_running",
                    "vllm_cpu_cores",
                    "own_cpu_cores",
                    "swap_used_mib",
                ):
                    d[f"host_{k}"] = mean([h[k] for h in hs])
        out[r["index"]] = d
    return out


def host_block(env_cells: dict, c: int) -> dict | None:
    parts = {}
    for m in ("B", "C", "Cbn"):
        cs = env_cells.get((m, c)) or []
        per: dict = defaultdict(lambda: defaultdict(list))
        act = {}
        any_prof = False
        for cell in cs:
            gp = grading_parts(cell)
            if gp is None:
                continue
            any_prof = True
            for i, d in gp.items():
                act[i] = d["action"]
                for k, v in d.items():
                    if k != "action" and v is not None:
                        per[i][k].append(v)
        if any_prof:
            parts[m] = {
                i: {"action": act[i], **{k: mean(v) for k, v in d.items()}} for i, d in per.items()
            }
    if "B" not in parts:
        return None
    out = {"means": {}, "delta_vs_B": {}}
    keys = ("grading", *HOST_PARTS)
    hk = (
        "host_sys_busy_frac",
        "host_procs_running",
        "host_vllm_cpu_cores",
        "host_own_cpu_cores",
        "host_swap_used_mib",
    )
    for m, q in parts.items():
        out["means"][m] = {
            k: mean([v.get(k) for v in q.values() if v.get(k) is not None]) for k in (*keys, *hk)
        }
        if m != "B":
            out["delta_vs_B"][m] = {k: summarize(diff(q, parts["B"], k)) for k in keys}
    return out


def classify(delta: dict, host_means: dict, n_cpu: int | None) -> list[str]:
    """Cbn-B grading 증가분을 성분으로 나눈 해석 (규칙은 docstring·보고서에 명시)."""
    if not delta:
        return []
    tot = delta["grading"]["mean"] or 0.0
    notes = []
    if tot <= 0:
        return ["grading 증가 없음"]
    share = {k: (delta[k]["mean"] or 0.0) / tot for k in HOST_PARTS}
    top = sorted(share.items(), key=lambda kv: -kv[1])[:3]
    notes.append("[측정] 증가분 상위 성분: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in top))
    busy = host_means.get("host_sys_busy_frac")
    run_q = host_means.get("host_procs_running")
    off = share["tok_offcpu"] + share["launch_offcpu"]
    if share["gpu_sync"] >= 0.5:
        notes.append(
            "[추정] GPU 쪽 의심 (sync 대기 비중 큼): 분리 후에도 남으면 GPU 의 다른 프로세스·"
            "PCIe 확인"
        )
    if off >= 0.3:
        sat = (busy is not None and busy >= 0.9) or (run_q is not None and n_cpu and run_q > n_cpu)
        notes.append(
            f"[측정] off-CPU 비중 {100 * off:.0f}%, host CPU busy {busy}, run queue {run_q} -> "
            "[추정] "
            + (
                "host CPU 포화 -> OS 스케줄링 경합 의심"
                if sat
                else "host CPU 여유 -> GIL / 같은 프로세스 thread 경합 의심"
            )
        )
    if share["tok_cpu"] + share["launch_cpu"] >= 0.3:
        notes.append(
            "[측정] CPU 작업 시간 (토큰화·kernel launch) 증가 -> [추정] 코어 공유·주파수·캐시 경합"
        )
    if share["queue"] >= 0.3:
        notes.append("[측정] T5 queue 대기 비중 큼 -> 자원 경합이 아니라 scheduling 문제")
    if share["pre_submit"] + share["handoff"] + share["worker_other"] >= 0.3:
        notes.append("[측정] thread 전달·worker 기타 비중 큼 -> [추정] Python thread 스케줄링")
    if (host_means.get("host_swap_used_mib") or 0) > 0:
        notes.append("[측정] swap 사용 > 0 -> [추정] 메모리 압박 가능")
    return notes


# ---------------------------------------------------------------- cost
def gpu_ids(pl: dict) -> list[str]:
    return sorted(
        set((pl.get("t5_cuda_visible_devices") or []) + (pl.get("vllm_cuda_visible_devices") or []))
    )


def cost_rows(env: str, cells: list[dict], allocs: list[tuple[str, int]], price) -> list[dict]:
    rows = []
    per_rep = []
    for cell in cells:
        s = cell["summary"]
        n = s.get("n_ok") or 0
        ms = s.get("makespan_s")
        if not n or not ms:
            continue
        g = s.get("gpu") or {}
        ids = gpu_ids(cell.get("placement") or {})
        used = [g.get(f"gpu{i}", {}).get("util_mean") for i in ids]
        used_frac = (
            sum(u / 100 for u in used if u is not None)
            if any(u is not None for u in used)
            else None
        )
        per_rep.append((n, ms, used_frac))
    if not per_rep:
        return rows
    n = mean([x[0] for x in per_rep])
    ms = mean([x[1] for x in per_rep])
    uf = (
        mean([x[2] for x in per_rep if x[2] is not None])
        if any(x[2] is not None for x in per_rep)
        else None
    )
    for label, k in allocs:
        alloc_h = k * ms / 3600 * 1000 / n
        rows.append(
            {
                "env": env,
                "alloc_label": label,
                "alloc_gpus": k,
                "makespan_s": ms,
                "n_requests": n,
                "alloc_gpu_hours_per_1k": alloc_h,
                "alloc_cost_per_1k": alloc_h * price if price is not None else None,
                "used_gpu_hours_per_1k": uf * ms / 3600 * 1000 / n if uf is not None else None,
                "used_gpu_equiv": uf,
            }
        )
    return rows


# ---------------------------------------------------------------- main analysis
def analyze(envs: dict, a) -> dict:
    qs = {e: {k: per_question(v) for k, v in envs[e]["cells"].items()} for e in ENVS}
    concs = sorted({c for e in ENVS for _, c in envs[e]["cells"]})
    out: dict = {"meta": {e: envs[e]["meta"] for e in ENVS}, "cells": {}}
    for c in concs:
        cd: dict = {
            "metrics": {},
            "policy": {},
            "gpu_effect": {},
            "interaction": {},
            "hol": {},
            "host": {},
            "cost": [],
        }
        for e in ENVS:
            for m in ("B", "C", "Cbn"):
                cs = envs[e]["cells"].get((m, c))
                if not cs:
                    continue
                cd["metrics"][f"{e}/{m}"] = cell_metrics(cs)
                cd["hol"][f"{e}/{m}"] = hol(cs)
                allocs = (
                    [("증설 안 함 가정", a.alloc_shared), ("실험 서버 실제 할당", a.alloc_actual)]
                    if e == "shared"
                    else [("분리 (증설)", a.alloc_separated)]
                )
                for row in cost_rows(e, cs, allocs, a.price_per_gpu_hour):
                    cd["cost"].append({"mode": m, **row})
            for m in ("C", "Cbn"):
                if (m, c) in qs[e] and ("B", c) in qs[e]:
                    cd["policy"][f"{e}/{m}-B"] = {
                        k: summarize(diff(qs[e][(m, c)], qs[e][("B", c)], k)) for k in COMP
                    }
                    bm = mean([v["e2e"] for v in qs[e][("B", c)].values()])
                    p = cd["policy"][f"{e}/{m}-B"]
                    p["improvement_rate"] = (
                        (-p["e2e"]["mean"] / bm) if bm and p["e2e"]["mean"] is not None else None
                    )
            hb = host_block(envs[e]["cells"], c)
            if hb:
                n_cpu = next((x["n_cpu"] for x in envs[e]["meta"] if x.get("n_cpu")), None)
                hb["interpretation"] = {
                    m: classify(d, hb["means"].get(m, {}), n_cpu)
                    for m, d in hb["delta_vs_B"].items()
                }
                cd["host"][e] = hb
        for m in ("B", "C", "Cbn"):
            if (m, c) in qs["shared"] and (m, c) in qs["separated"]:
                cd["gpu_effect"][m] = {
                    k: summarize(diff(qs["separated"][(m, c)], qs["shared"][(m, c)], k))
                    for k in COMP
                }
        for m in ("C", "Cbn"):
            it = {k: interaction(qs, c, m, k) for k in COMP}
            if any(it.values()):
                cd["interaction"][m] = it
        cd["hypotheses"] = hypotheses(cd, c)
        out["cells"][f"c{c}"] = cd
    return out


def hypotheses(cd: dict, c: int) -> dict:
    h: dict = {}
    sep, sh = cd["policy"].get("separated/Cbn-B"), cd["policy"].get("shared/Cbn-B")
    if c == 1 and sep:
        g = sep["grading"]
        ci = g["ci95"]
        h["H1_grading_increase_separated"] = {
            "mean_s": g["mean"],
            "ci95": ci,
            "verdict": None
            if not ci
            else ("남음 (CI > 0)" if ci[0] > 0 else "검출 안 됨 (CI 가 0 포함 또는 음수)"),
            "reduction_vs_shared": (1 - g["mean"] / sh["grading"]["mean"])
            if sh and sh["grading"]["mean"] and g["mean"] is not None
            else None,
        }
        if sh:
            ws, wh = sep["wait_correction"]["mean"], sh["wait_correction"]["mean"]
            h["H2_wait_reduction_kept"] = {
                "separated_reduction_s": -ws if ws is not None else None,
                "shared_reduction_s": -wh if wh is not None else None,
                "ratio_sep_over_shared": (ws / wh) if ws is not None and wh else None,
            }
        h["H3_improvement_rate"] = {
            "separated": sep.get("improvement_rate"),
            "shared": sh.get("improvement_rate") if sh else None,
            "interaction_e2e": (cd["interaction"].get("Cbn") or {}).get("e2e"),
        }
    if c > 1:
        h["H4_hol"] = {k: v for k, v in cd["hol"].items()}
    return h


# ---------------------------------------------------------------- render
def f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def pc(x):
    return "-" if x is None else f"{100 * x:+.1f}%"


def ci(c):
    return "-" if not c else f"[{c[0]:.2f}, {c[1]:.2f}]"


def sline(s: dict | None) -> str:
    return "-" if not s else f"{f(s['mean'], 3)} {ci(s['ci95'])} (n={s['n']})"


def render(name: str, data: dict, a) -> str:
    L = [
        f"# GPU 배치 비교 {name}",
        "",
        "**측정값** (GPU 공유 vs 분리, 같은 서버). 질문 짝 차이, 반복은 질문별 평균. "
        "20/32문항 예비 규모.",
        "",
    ]
    L += [
        "## run 배치 점검",
        "",
        "| 배치 | run | 판정 | T5 GPU | vLLM GPU | 일치 | git | vCPU | RAM MiB |",
        "|" + "---|" * 9,
    ]
    for e in ENVS:
        for mm in data["meta"][e]:
            L.append(
                f"| {e} | `{Path(mm['run']).name}` | {mm['placement_derived']} | {mm['t5_gpus']} | "
                f"{mm['vllm_gpus']} | {'✓' if mm['matches'] else '✗ 확인'} | "
                f"{str(mm['git'])[:8]} | "
                f"{mm['n_cpu']} | {f(mm['mem_total_mib'], 0)} |"
            )
    for ck, cd in data["cells"].items():
        L += [
            "",
            f"## {ck}",
            "",
            "### 셀 지표 (반복 평균 [최소, 최대])",
            "",
            "| 배치/정책 | 반복 | mean | P95 | thr | correct | ambiguous | incorrect |",
            "|" + "---|" * 8,
        ]
        for k, v in cd["metrics"].items():

            def mr(x, nd=2):
                return f"{f(x['mean'], nd)} [{f(x['min'], nd)}, {f(x['max'], nd)}]"

            L.append(
                f"| {k} | {v['n_reps']} | {mr(v['e2e_mean'])} | {mr(v['e2e_p95'])} | "
                f"{mr(v['throughput_rps'], 4)} | "
                + " | ".join(f(v["by_action"][x]["mean"]) for x in ACTS)
                + " |"
            )
        L += [
            "",
            "### 효과 분해 (질문 짝, 평균 [95% CI])",
            "",
            "| 효과 | E2E | grading | correction 대기 | generation | 개선율 |",
            "|" + "---|" * 6,
        ]
        for k, p in cd["policy"].items():
            L.append(
                f"| 정책 {k} | "
                + " | ".join(sline(p[x]) for x in COMP)
                + f" | {pc(p.get('improvement_rate'))} |"
            )
        for m, p in cd["gpu_effect"].items():
            L.append(
                f"| GPU 효과 {m} (분리-공유) | " + " | ".join(sline(p[x]) for x in COMP) + " | - |"
            )
        for m, p in cd["interaction"].items():
            L.append(
                f"| 교호작용 ({m}-B)분리-({m}-B)공유 | "
                + " | ".join(sline(p[x]) for x in COMP)
                + " | - |"
            )
        h = cd["hypotheses"]
        if h:
            L += ["", "### 확인 항목", ""]
            if "H1_grading_increase_separated" in h:
                x = h["H1_grading_increase_separated"]
                L.append(
                    f"- H1 분리 Cbn-B grading 증가: {f(x['mean_s'], 3)}s {ci(x['ci95'])} -> "
                    f"{x['verdict']}; "
                    f"공유 대비 감소율 {pc(x['reduction_vs_shared'])}"
                )
            if "H2_wait_reduction_kept" in h:
                x = h["H2_wait_reduction_kept"]
                L.append(
                    "- H2 correction 대기 감소 (요청당): 분리 "
                    f"{f(x['separated_reduction_s'], 3)}s / 공유 "
                    f"{f(x['shared_reduction_s'], 3)}s (비 {f(x['ratio_sep_over_shared'])})"
                )
            if "H3_improvement_rate" in h:
                x = h["H3_improvement_rate"]
                L.append(
                    f"- H3 c=1 Cbn 개선율: 분리 {pc(x['separated'])} / 공유 {pc(x['shared'])}; "
                    "교호작용 E2E "
                    f"{sline(x['interaction_e2e'])}"
                )
            if "H4_hol" in h:
                L += [
                    "- H4 [측정] HOL (grading 의 queue 대기 중 external_refine 실행 시간, job "
                    "시각에서 계산):",
                    "",
                    "| 배치/정책 | grading job | queue 대기 평균 s | external 뒤 대기 평균 s "
                    "| 비율 |",
                    "|---|---|---|---|---|",
                ]
                for k, v in h["H4_hol"].items():
                    L.append(
                        f"| {k} | {v['n_grading_jobs']} | {f(v['grading_queue_wait_mean_s'])} | "
                        f"{f(v['behind_external_mean_s'])} | "
                        f"{pc(v['behind_external_frac']).lstrip('+')} |"
                    )
        if cd["host"]:
            L += [
                "",
                "### Host 병목 분해 (grading, profile_host run)",
                "",
                "성분: pre_submit (submit 전) / queue / tok_cpu·tok_offcpu (토큰화 CPU·off-CPU) / "
                "launch_cpu·launch_offcpu (텐서·H2D·kernel 제출) / gpu_sync (GPU 대기) / "
                "d2h_post / "
                "worker_other / handoff (job 끝 -> 판정). 성분 값·host 지표는 **[측정]**, "
                "off-CPU = wall - thread CPU (측정값의 차). 'GIL / OS CPU 경합 / GPU 경합' 같은 "
                "원인은 **[추정]** (측정 지표 조합에 따른 해석, 직접 측정 아님).",
                "",
            ]
            for e, hb in cd["host"].items():
                L += [
                    f"**{e}** 성분 평균 s",
                    "",
                    "| 정책 | grading | "
                    + " | ".join(HOST_PARTS)
                    + " | host CPU busy | run queue | vLLM CPU core | own CPU core |",
                    "|" + "---|" * (len(HOST_PARTS) + 6),
                ]
                for m, v in hb["means"].items():
                    L.append(
                        f"| {m} | {f(v['grading'], 3)} | "
                        + " | ".join(f(v[k], 3) for k in HOST_PARTS)
                        + f" | {f(v.get('host_sys_busy_frac'))} | "
                        + f"{f(v.get('host_procs_running'))} | "
                        f"{f(v.get('host_vllm_cpu_cores'))} | {f(v.get('host_own_cpu_cores'))} |"
                    )
                for m, d in hb["delta_vs_B"].items():
                    L.append("")
                    L.append(
                        f"- {m}-B 증가 (평균 s): grading {f(d['grading']['mean'], 3)}; "
                        + ", ".join(f"{k} {f(d[k]['mean'], 3)}" for k in HOST_PARTS)
                    )
                    for note in hb["interpretation"].get(m, []):
                        L.append(f"  - {note}")
                L.append("")
        if cd["cost"]:
            unit = (
                "단가 미입력 (--price-per-gpu-hour)"
                if a.price_per_gpu_hour is None
                else f"단가 {a.price_per_gpu_hour:g} / GPU-시간"
            )
            L += [
                "### 비용 (1,000 요청 기준)",
                "",
                "할당 = 비용 기준 (할당 GPU 수 x 시간), 사용 = nvidia-smi utilization 가중 "
                f"GPU-시간. {unit}. "
                "c=1 closed-loop 은 대기 시간이 비용을 지배하므로 처리량 비용은 고부하 셀로 판단.",
                "",
                "| 정책 | 배치 | 할당 기준 | 할당 GPU | makespan s | 요청 | 할당 GPU-시간/1k "
                "| 비용/1k | 사용 GPU-시간/1k | 평균 사용 GPU 수 |",
                "|" + "---|" * 10,
            ]
            for r in cd["cost"]:
                L.append(
                    f"| {r['mode']} | {r['env']} | {r['alloc_label']} | {r['alloc_gpus']} | "
                    f"{f(r['makespan_s'], 1)} | "
                    f"{f(r['n_requests'], 0)} | {f(r['alloc_gpu_hours_per_1k'], 3)} | "
                    f"{f(r['alloc_cost_per_1k'])} | "
                    f"{f(r['used_gpu_hours_per_1k'], 3)} | {f(r['used_gpu_equiv'])} |"
                )
            L += [
                "",
                f"손익분기: 할당 {a.alloc_shared}장 -> {a.alloc_separated}장 이면 같은 1k 요청 "
                "비용에 처리량 "
                f"{pc(a.alloc_separated / a.alloc_shared - 1)} 필요.",
                "",
            ]
    return "\n".join(L)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", nargs="+", required=True)
    ap.add_argument("--separated", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument(
        "--price-per-gpu-hour", type=float, default=None, help="실제 할당 단가 (GPU 1장·1시간)"
    )
    ap.add_argument(
        "--alloc-shared", type=int, default=2, help="공유 배치 비용 기준 GPU 수 (증설 안 함 가정)"
    )
    ap.add_argument("--alloc-actual", type=int, default=3, help="실험 서버에서 실제 할당된 GPU 수")
    ap.add_argument("--alloc-separated", type=int, default=3)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "c2_gating" / "analysis"))
    a = ap.parse_args(argv)
    envs = {"shared": load_env(a.shared, "shared"), "separated": load_env(a.separated, "separated")}
    data = analyze(envs, a)
    data["args"] = {k: v for k, v in vars(a).items()}
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    (d / "placement.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    rows = []
    for e in ENVS:
        for (m, c), cs in envs[e]["cells"].items():
            for i, v in per_question(cs).items():
                rows.append({"env": e, "mode": m, "concurrency": c, "index": i, **v})
    keys = sorted({k for r in rows for k in r})
    with open(d / "questions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    text = render(a.name, data, a)
    (d / "placement_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
