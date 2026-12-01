"""Fixed-arrival 정책 run 진단 (CPU 전용, 기존 결과 읽기만).

    uv run python experiments/c2_gating/analyze_fa.py <fifo> <fifo_bypass> <sjf> <hrrn> <dag> \
        --trace results/c2_gating/controlled_replay/quick/htmlp_q1_c16_q32 --name <이름>
-> results/c2_gating/analysis/<name>/{report.md, analysis.json, requests.csv, jobs.csv}
   (이미 있으면 실패, 입력 run 은 수정하지 않음)

fixed-arrival run 만 받는다
(closed-loop 전용 도구 quick_report / sim_sched / analyze_trace 를 쓰지 않음).
--trace 는 도착 시각을 뽑은 closed-loop trace (B/c16) 로, 시뮬레이션 재현·비교에만 쓴다.

시각은 모두 각 run 의 t0 (예정 도착 원점) 기준 초. 병렬 구간은 합산하지 않는다:
  critical path  예정 도착 -> admission -> grading (queue / service) -> 판정 -> 늦게 끝난 필수 분기
                 (internal: queue / service, external: rewrite -> web -> queue / service)
                 -> generation
                 구간이 이어지도록 정의, 합 = e2e_from_scheduled (잔차 기록).
  T5 worker      bypass 가 아닌 job 의 [t_start, t_end] 합집합 (caller thread bypass 제외)
  vLLM           요청·chain 의 LLM 호출 [t_start, t_end] 합집합
수집 안 된 지표 (host.csv, t5_profile.jsonl, vLLM 내부 queue) 는 보고서에 '미수집' 으로 남긴다.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import read_jsonl  # noqa: E402
from c2_metrics import dist, mean, pct  # noqa: E402

ROOT = HERE.parents[1]
KINDS = ("grading", "internal_refine", "external_refine")
ACTIONS = ("correct", "ambiguous", "incorrect")
VLLM_MAX_NUM_SEQS = 8  # 서버 설정 (run_meta.vllm_launch 에 있으면 그 값)


# ---------------------------------------------------------------- 공통
def union(iv):
    out = []
    for a, b in sorted((a, b) for a, b in iv if a is not None and b is not None and b > a):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def covered(a, b, u) -> float:
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in u)


def length(u) -> float:
    return sum(b - a for a, b in u)


def _s(x):
    return x if x is not None else 0.0


# ---------------------------------------------------------------- 로드
def load_fa(rd: str, scale: float | None = None) -> dict:
    rd = Path(rd)
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
    cells = []
    for d in sorted((rd / "conds").iterdir()):
        cs = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if "arrival" not in cs:
            raise SystemExit(f"{d}: closed-loop 조건 — fixed-arrival run 만 분석")
        if scale is not None and float(cs["cond"]["arrival_scale"]) != scale:
            continue
        cells.append((d, cs))
    if len(cells) != 1:
        raise SystemExit(f"{rd}: 분석할 조건이 1 개가 아님 ({len(cells)}, --scale 확인)")
    d, cs = cells[0]
    t5 = cs["t5_service"]
    label = ("fifo" if t5["policy"] == "per_job_fifo" else t5["policy"]) + (
        "+bypass" if t5.get("memo_bypass") else ""
    )
    vl = (meta.get("vllm_launch") or {}).get("max_num_seqs")
    return {
        "dir": str(rd),
        "cond_dir": str(d),
        "label": label,
        "policy": t5["policy"],
        "bypass": bool(t5.get("memo_bypass")),
        "summary": cs,
        "run_summary": s,
        "meta": meta,
        "rows": [r for r in read_jsonl(d / "queries.jsonl") if not r.get("warmup")],
        "jobs": read_jsonl(d / "t5_jobs.jsonl"),
        "chains": read_jsonl(d / "chains.jsonl"),
        "gpu_csv": d / "gpu.csv",
        "host_csv": d / "host.csv",
        "profile": d / "t5_profile.jsonl",
        "max_num_seqs": vl or VLLM_MAX_NUM_SEQS,
    }


def ran(j) -> bool:
    return (
        j.get("t_start") is not None
        and j.get("t_end") is not None
        and not j.get("bypassed")
        and (j.get("n_pairs") or 0) > 0
    )


def calls(run) -> list[dict]:
    out = []
    for r in run["rows"]:
        for c in r.get("calls") or []:
            out.append({**c, "request_id": r["request_id"]})
    for ch in run["chains"]:
        for c in ch.get("calls") or []:
            out.append({**c, "request_id": ch["request_id"]})
    return [c for c in out if c.get("t_start") is not None and c.get("t_end") is not None]


# ---------------------------------------------------------------- 1. T5 kind 별
def t5_by_kind(run) -> dict:
    jobs = run["jobs"]
    makespan = run["summary"]["arrival"]["makespan_s"]
    out = {}
    for k in (*KINDS, "all"):
        js = [j for j in jobs if k == "all" or j["kind"] == k]
        rj = [j for j in js if ran(j)]
        fpp = [j["forward_s"] / j["n_forward"] for j in rj if j.get("n_forward")]
        out[k] = {
            "n_jobs": len(js),
            "n_ran": len(rj),
            "n_bypassed": sum(1 for j in js if j.get("bypassed")),
            "n_cancelled": sum(1 for j in js if j["status"] == "cancelled"),
            "n_pairs": sum(j.get("n_pairs") or 0 for j in js),
            "n_forward_pairs": sum(j.get("n_forward") or 0 for j in js),
            "n_memo_hits": sum(j.get("n_memo_hits") or 0 for j in js),
            "forward_s": sum(_s(j.get("forward_s")) for j in rj),
            "worker_busy_s": sum(_s(j.get("busy_s")) for j in rj),
            "worker_encode_s": sum(_s(j.get("busy_s")) - _s(j.get("forward_s")) for j in rj),
            "occupancy_s": sum(j["t_end"] - j["t_start"] for j in rj),
            "caller_encode_s": sum(_s(j.get("caller_encode_s")) for j in js),
            "caller_encode_bypassed_s": sum(
                _s(j.get("caller_encode_s")) for j in js if j.get("bypassed")
            ),
            "caller_encode_queued_s": sum(
                _s(j.get("caller_encode_s")) for j in js if not j.get("bypassed")
            ),
            "queue_wait_s": dist([j["t_start"] - j["t_submit"] for j in rj]),
            "forward_per_pair_s": dist(fpp),
            "service_s": dist([j["t_end"] - j["t_start"] for j in rj]),
        }
    wk = union([(j["t_start"], j["t_end"]) for j in jobs if ran(j)])
    seq = sorted((j for j in jobs if ran(j)), key=lambda j: j["t_start"])
    gaps = [
        b["t_start"] - a["t_end"]
        for a, b in zip(seq, seq[1:], strict=False)
        if b["t_submit"] <= a["t_end"]
    ]
    out["worker"] = {
        "busy_union_s": length(wk),
        "busy_frac_of_makespan": length(wk) / makespan if makespan else None,
        "switch_gap_s": dist(gaps),
        "switch_gap_total_s": sum(gaps),
        "makespan_s": makespan,
    }
    return out


def backlog(run) -> dict:
    """T5 queue 길이 시계열 (submit ~ start). 최대·시간 평균·대기 job 수 x 시간 면적."""
    ev = []
    for j in run["jobs"]:
        if ran(j):
            ev += [(j["t_submit"], 1), (j["t_start"], -1)]
    ev.sort()
    cur = peak = 0
    area = 0.0
    last = ev[0][0] if ev else 0.0
    for t, d in ev:
        area += cur * (t - last)
        cur += d
        peak = max(peak, cur)
        last = t
    ms = run["summary"]["arrival"]["makespan_s"]
    return {"peak": peak, "area_job_s": area, "mean_len": area / ms if ms else None}


# ---------------------------------------------------------------- 2. 중첩 / 경합
def overlap(run) -> dict:
    cs = calls(run)
    wk = [(j["t_start"], j["t_end"]) for j in run["jobs"] if ran(j)]
    u5 = union(wk)
    out = {"t5_busy_s": length(u5)}
    for kind in ("rewrite", "generate", "all"):
        uv = union([(c["t_start"], c["t_end"]) for c in cs if kind == "all" or c["kind"] == kind])
        ov = sum(covered(a, b, uv) for a, b in u5)
        out[f"vllm_{kind}_busy_s"] = length(uv)
        out[f"t5_overlap_{kind}_s"] = ov
        out[f"t5_overlap_{kind}_frac"] = ov / length(u5) if u5 else None
    # 동시 vLLM 호출 수 (client 기준). max_num_seqs 초과 = vLLM 내부 대기 가능 구간
    ev = sorted([(c["t_start"], 1) for c in cs] + [(c["t_end"], -1) for c in cs])
    cur = mx = 0
    over = 0.0
    last = None
    for t, d in ev:
        if last is not None and cur > run["max_num_seqs"]:
            over += t - last
        cur += d
        mx = max(mx, cur)
        last = t
    gen = [c for c in cs if c["kind"] == "generate"]
    rw = [c for c in cs if c["kind"] == "rewrite"]

    def per_tok(c):
        n = c.get("out_tokens")
        return c["wall"] / n if n else None

    out.update(
        vllm_max_concurrent=mx,
        vllm_time_over_max_num_seqs_s=over,
        max_num_seqs=run["max_num_seqs"],
        generate_wall=dist([c["wall"] for c in gen]),
        generate_ttft=dist([c.get("ttft") for c in gen]),
        generate_s_per_out_token=dist([per_tok(c) for c in gen]),
        rewrite_wall=dist([c["wall"] for c in rw]),
        rewrite_ttft=dist([c.get("ttft") for c in rw]),
    )
    # job 별 vLLM 중첩 비율과 pair 당 forward 시간 (경합 증거)
    uv = union([(c["t_start"], c["t_end"]) for c in cs])
    per = defaultdict(lambda: {"no_overlap": [], "overlap": []})
    for j in run["jobs"]:
        if not ran(j) or not j.get("n_forward"):
            continue
        dur = max(j["t_end"] - j["t_start"], 1e-9)
        fr = covered(j["t_start"], j["t_end"], uv) / dur
        if fr < 0.1 or fr >= 0.5:
            per[j["kind"]]["no_overlap" if fr < 0.1 else "overlap"].append(
                j["forward_s"] / j["n_forward"]
            )
    out["forward_per_pair_by_vllm_overlap"] = {
        k: {g: dist(v) for g, v in d.items()} for k, d in per.items()
    }
    return out


def gpu_stats(run) -> dict:
    p = run["gpu_csv"]
    t0u = run["summary"].get("t0_unix")
    if not p.exists() or t0u is None:
        return {
            "collected": False,
            "note": "gpu.csv 없음 (run.gpu_sample_ms=0 또는 nvidia-smi 없음)",
        }
    samples = defaultdict(list)
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            ts = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp() - t0u
            samples[parts[1]].append((ts, float(parts[2]), float(parts[3])))
        except ValueError:
            continue
    if not samples:
        return {"collected": False, "note": "gpu.csv 해석 실패"}
    u5 = union([(j["t_start"], j["t_end"]) for j in run["jobs"] if ran(j)])
    uv = union([(c["t_start"], c["t_end"]) for c in calls(run)])

    def inside(t, u):
        return any(a <= t <= b for a, b in u)

    out = {"collected": True, "note": "nvidia-smi 샘플 (시각은 로컬 시계 -> t0_unix 로 정렬)"}
    for g, xs in sorted(samples.items()):
        grp = defaultdict(list)
        for t, util, _mem in xs:
            a, b = inside(t, u5), inside(t, uv)
            grp[
                "t5_and_vllm" if a and b else "t5_only" if a else "vllm_only" if b else "idle"
            ].append(util)
        out[f"gpu{g}"] = {
            "n": len(xs),
            "util_mean": mean([u for _, u, _ in xs]),
            "mem_max_mib": max(m for _, _, m in xs),
            "util_mean_by_phase": {k: mean(v) for k, v in grp.items()},
            "n_by_phase": {k: len(v) for k, v in grp.items()},
        }
    return out


# ---------------------------------------------------------------- 3. 요청 critical path
def request_paths(run) -> list[dict]:
    jobs = {j["job_id"]: j for j in run["jobs"]}
    chains = {c["request_id"]: c for c in run["chains"]}
    t5_iv = sorted((j for j in run["jobs"] if ran(j)), key=lambda j: j["t_start"])
    out = []
    for r in run["rows"]:
        if r.get("error"):
            continue
        a = r["arrival"]
        rid, act = r["request_id"], r["action"]
        g = jobs.get(r.get("grading_job"))
        ij = [jobs[i] for i in r.get("internal_refine_jobs") or [] if i in jobs]
        ch = chains.get(rid)
        ej = [jobs[i] for i in (ch or {}).get("external_refine_jobs") or [] if i in jobs]
        gp = r.get("generation_precondition") or {}
        gen = next((c for c in r.get("calls") or [] if c["kind"] == "generate"), None)
        rw = next((c for c in (ch or {}).get("calls") or [] if c["kind"] == "rewrite"), None)
        st = (ch or {}).get("steps") or {}
        dec = r["decided_at"]
        int_end = max((j["t_end"] for j in ij), default=None)
        ext_end = (st.get("external_refine") or {}).get("t_end")
        need_int, need_ext = act != "incorrect", act != "correct"
        if need_int and need_ext:
            crit = "internal" if _s(int_end) >= _s(ext_end) else "external"
        else:
            crit = "internal" if need_int else "external"
        seg = {}
        seg["admission"] = a["t_admitted"] - a["t_scheduled"]
        t = a["t_admitted"]
        if g is not None:
            seg["pre_grading"] = g["t_submit"] - t
            seg["grading_queue"] = g["t_start"] - g["t_submit"]
            seg["grading_service"] = g["t_end"] - g["t_start"]
            seg["decide"] = dec - g["t_end"]
        else:
            seg["pre_grading"] = dec - t
        if crit == "internal" and ij:
            j0 = min(ij, key=lambda j: j["t_submit"])
            seg["internal_gap"] = j0["t_submit"] - dec
            seg["internal_queue"] = sum(j["t_start"] - j["t_submit"] for j in ij)
            seg["internal_service"] = sum(j["t_end"] - j["t_start"] for j in ij)
            seg["internal_bypassed"] = all(j.get("bypassed") for j in ij)
            end = int_end
        elif crit == "external" and ch is not None:
            rws, ws = st.get("rewrite") or {}, st.get("web_search") or {}
            seg["rewrite_gap"] = _s(rws.get("t_start")) - dec
            seg["rewrite"] = _s(rws.get("t_end")) - _s(rws.get("t_start"))
            seg["web_gap"] = _s(ws.get("t_start")) - _s(rws.get("t_end"))
            seg["web"] = _s(ws.get("t_end")) - _s(ws.get("t_start"))
            if ej:
                j0 = min(ej, key=lambda j: j["t_submit"])
                seg["external_gap"] = j0["t_submit"] - _s(ws.get("t_end"))
                seg["external_queue"] = sum(j["t_start"] - j["t_submit"] for j in ej if ran(j))
                seg["external_service"] = sum(j["t_end"] - j["t_start"] for j in ej if ran(j))
                end = max(j["t_end"] for j in ej)
            else:
                end = _s(ws.get("t_end"))
        else:
            end = dec
        cd = gp.get("t_correction_done")
        seg["correction_tail"] = (cd - end) if cd is not None and end is not None else 0.0
        if gen is not None:
            seg["generation_gap"] = gen["t_start"] - (cd if cd is not None else end)
            seg["generation"] = gen["t_end"] - gen["t_start"]
            seg["finish"] = r["t_end"] - gen["t_end"]
        e2e = a["e2e_from_scheduled"]
        num = sum(v for k, v in seg.items() if not isinstance(v, bool))
        # critical path 위 T5 queue 대기 동안 worker 가 실행한 job 종류별 시간
        blockers = defaultdict(float)
        crit_jobs = [g] if g is not None else []
        crit_jobs += ij if crit == "internal" else ej
        for cj in crit_jobs:
            if cj is None or not ran(cj):
                continue
            lo, hi = cj["t_submit"], cj["t_start"]
            for k in t5_iv:
                if k["t_start"] >= hi:
                    break
                ov = max(0.0, min(hi, k["t_end"]) - max(lo, k["t_start"]))
                if ov > 0:
                    blockers[k["kind"]] += ov
        out.append(
            {
                "request_id": rid,
                "index": r["index"],
                "action": act,
                "seq": a["seq"],
                "t_scheduled": a["t_scheduled"],
                "e2e_sched": e2e,
                "e2e_exec": a["e2e_exec"],
                "critical_branch": crit,
                "segments": seg,
                "residual_s": e2e - num,
                "t5_queue_on_path_s": sum(
                    v for k, v in seg.items() if k.endswith("_queue") and not isinstance(v, bool)
                ),
                "t5_service_on_path_s": sum(
                    v for k, v in seg.items() if k.endswith("_service") and not isinstance(v, bool)
                ),
                "vllm_on_path_s": seg.get("rewrite", 0.0) + seg.get("generation", 0.0),
                "blocked_by_kind_s": dict(blockers),
                "rewrite_ttft": rw.get("ttft") if rw else None,
                "generation_ttft": gen.get("ttft") if gen else None,
                "official_match": r.get("official_match"),
                "prediction": r.get("prediction"),
            }
        )
    return out


def overtakes(run) -> dict:
    """job 이 queue 에 있는 동안 나중에 submit 된 job 이 먼저 시작한 횟수 (kind 별)."""
    rj = [j for j in run["jobs"] if ran(j)]
    per = defaultdict(list)
    for j in rj:
        n = sum(
            1
            for k in rj
            if k is not j and k["t_submit"] > j["t_submit"] and k["t_start"] < j["t_start"]
        )
        per[j["kind"]].append(n)
    return {k: {"mean": mean(v), "max": max(v), "n_jobs": len(v)} for k, v in per.items()}


def start_order(run) -> dict[tuple, int]:
    rj = sorted((j for j in run["jobs"] if ran(j)), key=lambda j: j["t_start"])
    return {(j["request_id"], j["kind"]): i for i, j in enumerate(rj)}


def spearman(a: dict, b: dict) -> float | None:
    common = sorted(set(a) & set(b))
    n = len(common)
    if n < 3:
        return None
    ra = {k: i for i, k in enumerate(sorted(common, key=lambda k: a[k]))}
    rb = {k: i for i, k in enumerate(sorted(common, key=lambda k: b[k]))}
    d2 = sum((ra[k] - rb[k]) ** 2 for k in common)
    return 1 - 6 * d2 / (n * (n * n - 1))


# ---------------------------------------------------------------- 4. 정책 간 비교
def same_job_service(runs: list[dict], base: dict) -> dict:
    """같은 (요청, kind) job 의 pair 당 forward 시간·worker 점유: 기준 run 대비 비율 (kind 별)."""

    def key(run):
        return {
            (j["request_id"], j["kind"]): j for j in run["jobs"] if ran(j) and j.get("n_forward")
        }

    b = key(base)
    out = {}
    for run in runs:
        m = key(run)
        per = defaultdict(lambda: {"fpp_ratio": [], "busy_ratio": [], "n": 0})
        for k, j in m.items():
            bj = b.get(k)
            if bj is None:
                continue
            d = per[k[1]]
            d["n"] += 1
            d["fpp_ratio"].append(
                (j["forward_s"] / j["n_forward"]) / (bj["forward_s"] / bj["n_forward"])
            )
            if bj.get("busy_s"):
                d["busy_ratio"].append(j["busy_s"] / bj["busy_s"])
        out[run["label"]] = {
            k: {
                "n": d["n"],
                "forward_per_pair_ratio_p50": pct(d["fpp_ratio"], 0.5),
                "forward_per_pair_ratio_mean": mean(d["fpp_ratio"]),
                "worker_busy_ratio_p50": pct(d["busy_ratio"], 0.5),
            }
            for k, d in per.items()
        }
    return out


def paired(reqs: dict, base_label: str) -> dict:
    b = {r["index"]: r for r in reqs[base_label]}
    out = {}
    for lab, rs in reqs.items():
        diffs = [(r["e2e_sched"] - b[r["index"]]["e2e_sched"], r) for r in rs if r["index"] in b]
        dd = [d for d, _ in diffs]
        by = defaultdict(list)
        for d, r in diffs:
            by[r["action"]].append(d)
        out[lab] = {
            "mean_diff_s": mean(dd),
            "p50_diff_s": pct(dd, 0.5),
            "n_better": sum(d < -1e-9 for d in dd),
            "n_worse": sum(d > 1e-9 for d in dd),
            "max_increase_s": max(dd) if dd else None,
            "max_decrease_s": min(dd) if dd else None,
            "by_action_mean_diff_s": {a: mean(v) for a, v in sorted(by.items())},
        }
    return out


def branch_stats(reqs: list[dict]) -> dict:
    by = defaultdict(list)
    for r in reqs:
        by[r["action"]].append(r["e2e_sched"])
    return {a: dist(v) for a, v in sorted(by.items())}


def quality(runs: list[dict], base: dict) -> dict:
    bp = {r["index"]: r for r in base["rows"] if not r.get("error")}
    out = {}
    for run in runs:
        ok = [r for r in run["rows"] if not r.get("error")]
        om = [r["official_match"] for r in ok if r.get("official_match") is not None]
        diff = [
            r["index"]
            for r in ok
            if r["index"] in bp and r["prediction"] != bp[r["index"]]["prediction"]
        ]
        omd = [
            r["index"]
            for r in ok
            if r["index"] in bp and r.get("official_match") != bp[r["index"]].get("official_match")
        ]
        out[run["label"]] = {
            "official_match_mean": mean(om),
            "n_scored": len(om),
            "prediction_diff_vs_base": diff,
            "official_match_diff_vs_base": omd,
        }
    return out


def makespan_tail(run, reqs: list[dict]) -> dict:
    last = max(reqs, key=lambda r: r["t_scheduled"] + r["e2e_sched"])
    arr_last = max(r["t_scheduled"] for r in reqs)
    return {
        "makespan_s": run["summary"]["arrival"]["makespan_s"],
        "last_arrival_s": arr_last,
        "drain_after_last_arrival_s": run["summary"]["arrival"]["makespan_s"] - arr_last,
        "last_finisher": {
            k: last[k] for k in ("index", "action", "seq", "t_scheduled", "e2e_sched")
        },
        "last_finisher_segments": last["segments"],
    }


# ---------------------------------------------------------------- 5. sim 재현 (FixedArrivalSim)
def sim_compare(trace_dir: str, trace_conc: int, runs: list[dict]) -> dict:
    """사용자 정의 FixedArrivalSim (sim_sched.Sim 상속, run / finish 만 변경) 을 trace 로
    재실행해 실측과 요청 단위로 비교. trace 는 closed-loop run 이므로 closed-loop 도구
    (load_cells / build_specs) 를 쓴다."""
    from quick_report import load_cells
    from sim_sched import Sim, build_specs

    class FixedArrivalSim(Sim):
        arrival_scale = 1.0

        def run(self):
            self.specs = sorted(self.specs, key=lambda s: s.t_start)
            origin = self.specs[0].t_start
            for sp in self.specs:
                t = max(0.0, (sp.t_start - origin) * self.arrival_scale)
                self.at(t, self.admit, t)
            while self.ev:
                t, _, fn, args = heapq.heappop(self.ev)
                self.now = t
                fn(*args)
            return self.result()

        def finish(self, rs):
            self.done.append(rs)

    cells = load_cells([trace_dir])
    cell = cells[("B", trace_conc)]
    specs, info = build_specs(cell, "B")
    sw = info["switch_gap_s"]
    tjobs = {j["job_id"]: j for j in cell["jobs"]}
    trows = {r["index"]: r for r in cell["rows"] if not r.get("error")}
    out = {"trace": trace_dir, "switch_s": sw, "policies": {}}
    for run in runs:
        pol = "fifo" if run["policy"] == "per_job_fifo" else run["policy"]
        res = FixedArrivalSim(list(specs), "B", trace_conc, pol, run["bypass"], sw).run()
        real = {r["index"]: r for r in run["rows"] if not r.get("error")}
        sim_e = [v["e2e"] for v in res["per"].values()]
        real_e = [r["arrival"]["e2e_from_scheduled"] for r in real.values()]
        per = []
        for idx, v in res["per"].items():
            if idx not in real:
                continue
            per.append((idx, v["e2e"], real[idx]["arrival"]["e2e_from_scheduled"]))
        out["policies"][run["label"]] = {
            "sim": {**dist(sim_e), "makespan": res["makespan"]},
            "real": {**dist(real_e), "makespan": run["summary"]["arrival"]["makespan_s"]},
            "mean_abs_err_s": mean([abs(s - r) for _, s, r in per]),
            "real_minus_sim_mean_s": mean([r - s for _, s, r in per]),
            "worst_underestimated": sorted(per, key=lambda x: x[1] - x[2])[:5],
            "sim_wait_by_kind_mean": {
                k: mean([v.get(f"wait_{k}") for v in res["per"].values()]) for k in KINDS
            },
        }
    # 실측 job 서비스 / generation 시간 vs trace (sim 이 쓰는 고정값)
    comp = {}
    for run in runs:
        rj = {(j["request_id"], j["kind"]): j for j in run["jobs"] if ran(j)}
        ratio = defaultdict(list)
        for j in tjobs.values():
            if not ran(j):
                continue
            k = (j["request_id"], j["kind"])
            if k in rj:
                ratio[j["kind"]].append(
                    (rj[k]["t_end"] - rj[k]["t_start"]) / max(j["t_end"] - j["t_start"], 1e-9)
                )
        gen_ratio = []
        for r in run["rows"]:
            t = trows.get(r["index"])
            if t is None or r.get("error"):
                continue
            g1 = next((c for c in r.get("calls") or [] if c["kind"] == "generate"), None)
            g0 = next((c for c in t.get("calls") or [] if c["kind"] == "generate"), None)
            if g1 and g0 and g0["wall"]:
                gen_ratio.append(g1["wall"] / g0["wall"])
        comp[run["label"]] = {
            "job_service_ratio_real_over_trace_p50": {k: pct(v, 0.5) for k, v in ratio.items()},
            "job_service_ratio_real_over_trace_mean": {k: mean(v) for k, v in ratio.items()},
            "generation_wall_ratio_real_over_trace_p50": pct(gen_ratio, 0.5),
            "generation_wall_ratio_real_over_trace_mean": mean(gen_ratio),
        }
    out["service_vs_trace"] = comp
    return out


# ---------------------------------------------------------------- 6. 수집 여부
def collected(run) -> dict:
    return {
        "gpu_csv": run["gpu_csv"].exists(),
        "host_csv (host CPU / run queue)": run["host_csv"].exists(),
        "t5_profile (encode/forward host 분해)": run["profile"].exists(),
        "vllm_internal_queue": False,  # client 는 ttft / wall 만 관측
        "caller_encode_s": any("caller_encode_s" in j for j in run["jobs"]),
        "sched_key": any(j.get("sched_key") is not None for j in run["jobs"]),
    }


# ---------------------------------------------------------------- 실행 / 보고
def analyze(
    run_dirs: list[str], trace: str | None, trace_conc: int, scale: float | None, worst_k: int = 5
) -> dict:
    runs = [load_fa(d, scale) for d in run_dirs]
    labels = [r["label"] for r in runs]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"정책 label 중복: {labels}")
    shas = {r["summary"]["arrival"]["arrival_sha256"] for r in runs}
    if len(shas) != 1:
        raise SystemExit(f"arrival 파일이 run 마다 다름: {shas}")
    base = next((r for r in runs if r["label"] == "fifo"), runs[0])
    base_b = next((r for r in runs if r["label"] == "fifo+bypass"), None)
    reqs = {r["label"]: request_paths(r) for r in runs}
    orders = {r["label"]: start_order(r) for r in runs}
    data = {
        "runs": {r["label"]: r["dir"] for r in runs},
        "cond_dirs": {r["label"]: r["cond_dir"] for r in runs},
        "baseline": base["label"],
        "arrival_sha256": shas.pop(),
        "latency": {
            r["label"]: {
                k: r["summary"]["arrival"][k]
                for k in (
                    "e2e_from_scheduled",
                    "e2e_exec",
                    "admission_delay_s",
                    "makespan_s",
                    "throughput_rps",
                    "max_in_flight",
                )
            }
            for r in runs
        },
        "t5": {r["label"]: t5_by_kind(r) for r in runs},
        "backlog": {r["label"]: backlog(r) for r in runs},
        "overlap": {r["label"]: overlap(r) for r in runs},
        "gpu": {r["label"]: gpu_stats(r) for r in runs},
        "collected": {r["label"]: collected(r) for r in runs},
        "branch": {lab: branch_stats(v) for lab, v in reqs.items()},
        "paired_vs_fifo": paired(reqs, base["label"]),
        "paired_vs_fifo_bypass": paired(reqs, base_b["label"]) if base_b else None,
        "same_job_service_vs_fifo": same_job_service(runs, base),
        "overtakes": {r["label"]: overtakes(r) for r in runs},
        "start_order_spearman_vs_fifo_bypass": {
            lab: spearman(o, orders[base_b["label"]]) for lab, o in orders.items()
        }
        if base_b
        else None,
        "critical_path_mean": {
            lab: {
                "t5_queue_on_path_s": mean([r["t5_queue_on_path_s"] for r in v]),
                "t5_service_on_path_s": mean([r["t5_service_on_path_s"] for r in v]),
                "vllm_on_path_s": mean([r["vllm_on_path_s"] for r in v]),
                "residual_abs_max_s": max(abs(r["residual_s"]) for r in v),
                "critical_branch_counts": {
                    b: sum(1 for r in v if r["critical_branch"] == b)
                    for b in ("internal", "external")
                },
            }
            for lab, v in reqs.items()
        },
        "worst": {
            lab: sorted(v, key=lambda r: -r["e2e_sched"])[:worst_k] for lab, v in reqs.items()
        },
        "makespan_tail": {r["label"]: makespan_tail(r, reqs[r["label"]]) for r in runs},
        "quality": quality(runs, base),
    }
    # 최악 요청의 다른 정책에서의 지연 (같은 요청 비교)
    by_idx = {lab: {r["index"]: r for r in v} for lab, v in reqs.items()}
    data["worst_cross_policy"] = {
        lab: [
            {
                "index": w["index"],
                "action": w["action"],
                **{o: by_idx[o].get(w["index"], {}).get("e2e_sched") for o in by_idx},
            }
            for w in data["worst"][lab]
        ]
        for lab in by_idx
    }
    data["contrast_vs_fifo"] = contrast(data, reqs, base["label"])
    if trace:
        data["sim"] = sim_compare(trace, trace_conc, runs)
    data["_reqs"] = reqs
    return data


def thr(r) -> float:
    """보고서에 보일 critical path 구간 최소 길이: e2e 의 1% 또는 0.05s."""
    return max(0.05, 0.01 * (r.get("e2e_sched") or 0.0))


def ms(x):
    return "-" if x is None else f"{x * 1e3:.1f}"


def contrast(d: dict, reqs: dict, base: str) -> dict:
    """기준 (FIFO) 대비 정책별 핵심 차이: makespan, T5 작업량, 같은 job 서비스, 중첩, vLLM 서비스,
    critical path 의 T5 대기 / vLLM 시간 (같은 요청끼리 paired, 비율은 p50)."""
    b = {r["index"]: r for r in reqs[base]}
    out = {}
    for lab, rs in reqs.items():
        t, tb = d["t5"][lab]["all"], d["t5"][base]["all"]
        o, ob = d["overlap"][lab], d["overlap"][base]
        sj = d["same_job_service_vs_fifo"].get(lab, {})

        def ratio(key, rs=rs):
            v = [
                r["segments"][key] / b[r["index"]]["segments"][key]
                for r in rs
                if r["index"] in b and r["segments"].get(key) and b[r["index"]]["segments"].get(key)
            ]
            return pct(v, 0.5)

        def dmean(key, rs=rs):
            return mean([r[key] - b[r["index"]][key] for r in rs if r["index"] in b])

        out[lab] = {
            "d_makespan_s": d["latency"][lab]["makespan_s"] - d["latency"][base]["makespan_s"],
            "d_t5_forward_s": t["forward_s"] - tb["forward_s"],
            "d_t5_worker_busy_s": t["worker_busy_s"] - tb["worker_busy_s"],
            "d_t5_worker_encode_s": t["worker_encode_s"] - tb["worker_encode_s"],
            "caller_encode_s": t["caller_encode_s"],
            "d_forward_pairs": t["n_forward_pairs"] - tb["n_forward_pairs"],
            "same_job_fwd_per_pair_ratio_p50": {
                k: v["forward_per_pair_ratio_p50"] for k, v in sj.items()
            },
            "d_t5_overlap_vllm_s": o["t5_overlap_all_s"] - ob["t5_overlap_all_s"],
            "generation_wall_ratio_p50": ratio("generation"),
            "rewrite_wall_ratio_p50": ratio("rewrite"),
            "d_t5_queue_on_path_mean_s": dmean("t5_queue_on_path_s"),
            "d_t5_service_on_path_mean_s": dmean("t5_service_on_path_s"),
            "d_vllm_on_path_mean_s": dmean("vllm_on_path_s"),
        }
    return out


def f(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def render(d: dict) -> str:
    labs = list(d["runs"])
    L = [
        "# Fixed-arrival 정책 진단 (CPU, 기존 결과)",
        "",
        f"기준 {d['baseline']}, arrival `{d['arrival_sha256'][:16]}`.",
        "시각 = 예정 도착 원점 기준 초.",
        "병렬 stage 는 합산하지 않음: critical path 구간 합 = e2e(sched), 중첩은 합집합으로 계산.",
        "",
        "## 1. 지연 (e2e from scheduled)",
        "",
        "| 정책 | mean | p50 | p95 | p99 | max | makespan | exec mean | adm max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lab in labs:
        x = d["latency"][lab]
        e = x["e2e_from_scheduled"]
        L.append(
            f"| {lab} | {f(e['mean'])} | {f(e['p50'])} | {f(e['p95'])} | {f(e['p99'])} | "
            f"{f(e['max'])} | {f(x['makespan_s'])} | {f(x['e2e_exec']['mean'])} | "
            f"{f(x['admission_delay_s']['max'], 3)} |"
        )
    L += [
        "",
        f"### 기준 ({d['baseline']}) 대비 핵심 대조",
        "",
        "Δ = 정책 - 기준. 비 = 같은 요청·job 끼리 정책/기준 의 p50. path = critical path 평균 (s).",
        "",
        "| 정책 | Δmakespan | ΔT5 forward | Δworker busy | Δworker enc | caller enc | Δfwd pairs | "
        "같은 job fwd/pair 비 (g / i / e) | ΔT5∩vLLM | gen wall 비 | rewrite wall 비 | "
        "Δpath T5 queue | Δpath T5 svc | Δpath vLLM |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lab in labs:
        c = d["contrast_vs_fifo"][lab]
        sj = c["same_job_fwd_per_pair_ratio_p50"]
        L.append(
            f"| {lab} | {f(c['d_makespan_s'])} | {f(c['d_t5_forward_s'])} | "
            f"{f(c['d_t5_worker_busy_s'])} | {f(c['d_t5_worker_encode_s'], 2)} | "
            f"{f(c['caller_encode_s'], 2)} | {c['d_forward_pairs']} | "
            + " / ".join(f(sj.get(k), 3) for k in KINDS)
            + f" | {f(c['d_t5_overlap_vllm_s'])} | {f(c['generation_wall_ratio_p50'], 3)} | "
            f"{f(c['rewrite_wall_ratio_p50'], 3)} | {f(c['d_t5_queue_on_path_mean_s'])} | "
            f"{f(c['d_t5_service_on_path_mean_s'])} | {f(c['d_vllm_on_path_mean_s'])} |"
        )
    L += ["", "## 2. T5 (kind 별): 실제 forward / worker 점유 / queue 대기", ""]
    L += [
        "| 정책 | kind | job | bypass | pair | fwd pair | forward s | worker busy s | "
        "worker enc s | caller enc s | queue mean | queue p95 | queue max | fwd/pair p50 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lab in labs:
        for k in (*KINDS, "all"):
            t = d["t5"][lab][k]
            q = t["queue_wait_s"]
            L.append(
                f"| {lab} | {k} | {t['n_jobs']} | {t['n_bypassed']} | {t['n_pairs']} | "
                f"{t['n_forward_pairs']} | {f(t['forward_s'])} | {f(t['worker_busy_s'])} | "
                f"{f(t['worker_encode_s'], 2)} | {f(t['caller_encode_s'], 2)} | {f(q['mean'])} | "
                f"{f(q['p95'])} | {f(q['max'])} | "
                f"{ms(t['forward_per_pair_s']['p50'])} |"
            )
    L += [
        "",
        "| 정책 | worker busy (합집합) s | busy/makespan | switch gap 합 s | backlog peak | "
        "backlog 평균 길이 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for lab in labs:
        w, b = d["t5"][lab]["worker"], d["backlog"][lab]
        L.append(
            f"| {lab} | {f(w['busy_union_s'])} | {f(w['busy_frac_of_makespan'], 3)} | "
            f"{f(w['switch_gap_total_s'], 2)} | {b['peak']} | {f(b['mean_len'], 2)} |"
        )
    L += [
        "",
        f"## 3. 같은 job 의 서비스 시간 (기준 {d['baseline']} 대비 비율, p50)",
        "",
        "| 정책 | kind | n | fwd/pair 비 p50 | fwd/pair 비 mean | worker busy 비 p50 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for lab, per in d["same_job_service_vs_fifo"].items():
        for k, v in sorted(per.items()):
            L.append(
                f"| {lab} | {k} | {v['n']} | {f(v['forward_per_pair_ratio_p50'], 3)} | "
                f"{f(v['forward_per_pair_ratio_mean'], 3)} | {f(v['worker_busy_ratio_p50'], 3)} |"
            )
    L += [
        "",
        "## 4. T5 ∥ vLLM 중첩 / vLLM 상태",
        "",
        "| 정책 | T5 busy s | ∩rewrite | ∩generate | ∩vLLM frac | vLLM 동시 max | "
        ">max_num_seqs s | gen wall p50/p95 | gen ttft p50/p95 | gen s/token p50 |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for lab in labs:
        o = d["overlap"][lab]
        L.append(
            f"| {lab} | {f(o['t5_busy_s'])} | {f(o['t5_overlap_rewrite_s'])} | "
            f"{f(o['t5_overlap_generate_s'])} | {f(o['t5_overlap_all_frac'], 3)} | "
            f"{o['vllm_max_concurrent']} | {f(o['vllm_time_over_max_num_seqs_s'])} | "
            f"{f(o['generate_wall']['p50'])}/{f(o['generate_wall']['p95'])} | "
            f"{f(o['generate_ttft']['p50'], 2)}/{f(o['generate_ttft']['p95'], 2)} | "
            f"{f(o['generate_s_per_out_token']['p50'], 3)} |"
        )
    L += [
        "",
        "pair 당 forward 시간 (ms, p50): vLLM 과 겹치지 않은 job (<10%) vs 겹친 job (>=50%)",
        "",
    ]
    for lab in labs:
        per = d["overlap"][lab]["forward_per_pair_by_vllm_overlap"]
        s = "; ".join(
            f"{k}: {ms(v.get('no_overlap', {}).get('p50'))} "
            f"(n={v.get('no_overlap', {}).get('n', 0)}) vs "
            f"{ms(v.get('overlap', {}).get('p50'))} "
            f"(n={v.get('overlap', {}).get('n', 0)})"
            for k, v in sorted(per.items())
        )
        L.append(f"- {lab}: {s}")
    L += ["", "## 5. GPU sampler", ""]
    for lab in labs:
        g = d["gpu"][lab]
        if not g.get("collected"):
            L.append(f"- {lab}: 미수집 — {g.get('note')}")
            continue
        for k, v in g.items():
            if k.startswith("gpu"):
                ph = ", ".join(f"{p} {f(u)}%" for p, u in sorted(v["util_mean_by_phase"].items()))
                L.append(f"- {lab} {k}: util mean {f(v['util_mean'])}% (n={v['n']}), {ph}")
    L += ["", "수집 여부:", ""]
    for lab in labs:
        L.append(f"- {lab}: {d['collected'][lab]}")
    L += [
        "",
        "## 6. Critical path 평균 (s)",
        "",
        "| 정책 | T5 queue | T5 service | vLLM (rewrite+gen) | 분기 internal/external | 잔차 max |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for lab in labs:
        c = d["critical_path_mean"][lab]
        cb = c["critical_branch_counts"]
        L.append(
            f"| {lab} | {f(c['t5_queue_on_path_s'])} | {f(c['t5_service_on_path_s'])} | "
            f"{f(c['vllm_on_path_s'])} | {cb['internal']}/{cb['external']} | "
            f"{f(c['residual_abs_max_s'], 3)} |"
        )
    L += [
        "",
        "## 7. 분기별 e2e (mean / p95 / max)",
        "",
        "| 정책 | " + " | ".join(ACTIONS) + " |",
        "|---|---|---|---|",
    ]
    for lab in labs:
        b = d["branch"][lab]
        L.append(
            f"| {lab} | "
            + " | ".join(
                f"{f(b[a]['mean'])} / {f(b[a]['p95'])} / {f(b[a]['max'])}" if a in b else "-"
                for a in ACTIONS
            )
            + " |"
        )
    for title, key in (("FIFO", "paired_vs_fifo"), ("FIFO+bypass", "paired_vs_fifo_bypass")):
        if not d.get(key):
            continue
        L += [
            "",
            f"요청별 paired 차이 vs {title} (s)",
            "",
            "| 정책 | mean | p50 | 개선/악화 | 최대 증가 | correct | ambiguous | incorrect |",
            "|---|---:|---:|---|---:|---:|---:|---:|",
        ]
        for lab, v in d[key].items():
            ba = v["by_action_mean_diff_s"]
            L.append(
                f"| {lab} | {f(v['mean_diff_s'])} | {f(v['p50_diff_s'])} | "
                f"{v['n_better']}/{v['n_worse']} | {f(v['max_increase_s'])} | "
                + " | ".join(f(ba.get(a)) for a in ACTIONS)
                + " |"
            )
    L += [
        "",
        "## 8. 순서 변화",
        "",
        "| 정책 | 시작 순서 spearman vs FIFO+bypass | "
        "추월당한 횟수 mean/max (grading / internal / external) |",
        "|---|---:|---|",
    ]
    sp = d.get("start_order_spearman_vs_fifo_bypass") or {}
    for lab in labs:
        ov = d["overtakes"][lab]
        s = " / ".join(f"{f(ov[k]['mean'], 1)}/{ov[k]['max']}" if k in ov else "-" for k in KINDS)
        L.append(f"| {lab} | {f(sp.get(lab), 3)} | {s} |")
    L += ["", "## 9. 최악 요청 (정책별 상위 5, critical path 구간 s)", ""]
    for lab in labs:
        L.append(f"### {lab}")
        L.append("")
        for w in d["worst"][lab]:
            seg = ", ".join(
                f"{k} {f(v)}"
                for k, v in w["segments"].items()
                if not isinstance(v, bool) and abs(v) >= thr(w)
            )
            bl = ", ".join(f"{k} {f(v)}" for k, v in w["blocked_by_kind_s"].items())
            byp = " (internal bypass)" if w["segments"].get("internal_bypassed") else ""
            L.append(
                f"- idx {w['index']} {w['action']} seq {w['seq']} 예정 {f(w['t_scheduled'])}s "
                f"e2e {f(w['e2e_sched'])}s, 분기 {w['critical_branch']}{byp}: {seg}"
                + (f" | queue 대기 중 T5 실행: {bl}" if bl else "")
            )
        L.append("")
        L.append(
            "  같은 요청의 정책별 e2e: "
            + "; ".join(
                f"idx {x['index']}: " + ", ".join(f"{o} {f(x[o])}" for o in labs)
                for x in d["worst_cross_policy"][lab]
            )
        )
        L.append("")
    L += ["## 10. Makespan 꼬리", ""]
    for lab in labs:
        m = d["makespan_tail"][lab]
        lf = m["last_finisher"]
        seg = ", ".join(
            f"{k} {f(v)}"
            for k, v in m["last_finisher_segments"].items()
            if not isinstance(v, bool) and abs(v) >= thr(lf)
        )
        L.append(
            f"- {lab}: makespan {f(m['makespan_s'])}, 마지막 도착 {f(m['last_arrival_s'])}, "
            f"drain {f(m['drain_after_last_arrival_s'])}; 마지막 종료 idx {lf['index']} "
            f"({lf['action']}, 예정 {f(lf['t_scheduled'])}, e2e {f(lf['e2e_sched'])}): {seg}"
        )
    L += [
        "",
        "## 11. 품질",
        "",
        "| 정책 | official_match | prediction 차이 (vs 기준) | official_match 차이 |",
        "|---|---:|---|---|",
    ]
    for lab in labs:
        q = d["quality"][lab]
        L.append(
            f"| {lab} | {f(q['official_match_mean'], 3)} | {q['prediction_diff_vs_base']} | "
            f"{q['official_match_diff_vs_base']} |"
        )
    if "sim" in d:
        s = d["sim"]
        L += [
            "",
            "## 12. 시뮬레이션 (FixedArrivalSim, trace 재실행) vs 실측",
            "",
            f"trace `{s['trace']}`, switch {f(s['switch_s'], 4)}s",
            "",
            "| 정책 | sim mean/p95/max/makespan | real mean/p95/max/makespan | real-sim mean | "
            "MAE |",
            "|---|---|---|---:|---:|",
        ]
        for lab, v in s["policies"].items():
            a, b = v["sim"], v["real"]
            L.append(
                f"| {lab} | {f(a['mean'])}/{f(a['p95'])}/{f(a['max'])}/{f(a['makespan'])} | "
                f"{f(b['mean'])}/{f(b['p95'])}/{f(b['max'])}/{f(b['makespan'])} | "
                f"{f(v['real_minus_sim_mean_s'])} | {f(v['mean_abs_err_s'])} |"
            )
        L += [
            "",
            "실측 / trace 서비스 시간 비 (같은 요청·job, p50; sim 은 trace 값을 고정으로 씀)",
            "",
        ]
        for lab, v in s["service_vs_trace"].items():
            jr = ", ".join(
                f"{k} {f(x, 3)}" for k, x in v["job_service_ratio_real_over_trace_p50"].items()
            )
            L.append(
                f"- {lab}: T5 job {jr}; generation wall "
                f"{f(v['generation_wall_ratio_real_over_trace_p50'], 3)}"
            )
    return "\n".join(L)


def write_csvs(out: Path, d: dict, run_dirs: dict) -> None:
    with open(out / "requests.csv", "x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        segk = sorted({k for v in d["_reqs"].values() for r in v for k in r["segments"]})
        w.writerow(
            [
                "policy",
                "index",
                "action",
                "seq",
                "t_scheduled",
                "e2e_sched",
                "e2e_exec",
                "critical_branch",
                "t5_queue_on_path",
                "t5_service_on_path",
                "vllm_on_path",
                "residual",
                *segk,
            ]
        )
        for lab, v in d["_reqs"].items():
            for r in sorted(v, key=lambda r: r["seq"]):
                w.writerow(
                    [
                        lab,
                        r["index"],
                        r["action"],
                        r["seq"],
                        r["t_scheduled"],
                        r["e2e_sched"],
                        r["e2e_exec"],
                        r["critical_branch"],
                        r["t5_queue_on_path_s"],
                        r["t5_service_on_path_s"],
                        r["vllm_on_path_s"],
                        r["residual_s"],
                        *[r["segments"].get(k) for k in segk],
                    ]
                )
    cols = [
        "job_id",
        "request_id",
        "kind",
        "n_pairs",
        "status",
        "bypassed",
        "t_submit",
        "t_start",
        "t_end",
        "queue_wait_s",
        "busy_s",
        "forward_s",
        "n_forward",
        "n_memo_hits",
        "caller_encode_s",
        "sched_key",
    ]
    with open(out / "jobs.csv", "x", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", *cols])
        for lab, rd in run_dirs.items():
            for j in read_jsonl(Path(rd) / "t5_jobs.jsonl"):
                w.writerow(
                    [lab, *[json.dumps(j.get(c)) if c == "sched_key" else j.get(c) for c in cols]]
                )


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="fixed-arrival run 폴더 (정책별)")
    ap.add_argument(
        "--trace", default=None, help="도착 시각을 뽑은 closed-loop trace run (sim 비교)"
    )
    ap.add_argument("--trace-concurrency", type=int, default=16)
    ap.add_argument("--scale", type=float, default=None, help="run 에 scale 이 여럿이면 선택")
    ap.add_argument("--name", required=True)
    ap.add_argument("--output-dir", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    d = analyze(a.runs, a.trace, a.trace_concurrency, a.scale)
    out = Path(a.output_dir) / "c2_gating" / "analysis" / a.name
    out.mkdir(parents=True, exist_ok=False)
    reqs = d["_reqs"]
    write_csvs(out, d, d["cond_dirs"])
    d.pop("_reqs")
    with open(out / "analysis.json", "x", encoding="utf-8") as fh:
        fh.write(json.dumps(d, indent=2, ensure_ascii=False, default=str))
    d["_reqs"] = reqs
    with open(out / "report.md", "x", encoding="utf-8") as fh:
        fh.write(render(d))
    print(f"saved -> {out}")
    return out


if __name__ == "__main__":
    main()
