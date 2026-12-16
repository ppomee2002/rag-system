# ruff: noqa: E501
"""기존 C2 (MODE A 위 B / C / Cbn) trace 재분석 (CPU 전용, GPU·재실행 없음).

    uv run python experiments/prelim/crag_cost.py --runs results/c2_gating/<run> \
        [--runs-alt memo_off=results/c2_gating/<run2>] [--check-memo results/c2_gating/check_memo/<ts>] \
        --name crag_cost
-> results/prelim/analysis/<name>/{report.md, cost.json, cells.csv, requests.csv, fig5~7*.png}

입력 (run.py 결과 형식 그대로): conds/<cond>/{summary.json, queries.jsonl, t5_jobs.jsonl, chains.jsonl},
run 폴더 config.yaml (t5_service.memo / batch_size). check_memo.py 결과 docs.jsonl / summary.json (선택).

S4 T5 비용
  - job kind 별 (grading / internal_refine / external_refine): 평가 pair 수 (= sample 수), 실제 model
    forward pair 수 (n_forward), forward 호출 수 (n_batches, batch_size=1 이면 = n_forward), memo hit,
    규칙 점수 pair (빈 문서·4단어 미만 strip -> 모델 없이 -1.0), busy / forward 시간, queue 대기
  - 재사용 가능 (동일 입력): memo on run 은 측정 hit. memo off run 은 check_memo docs.jsonl 의
    same_tensor (token ids 동일, attention mask 는 ids 의 padding 위치로 결정) 로 internal pair 를 셈
    -> 제거 가능 시간 = 재사용 가능 pair x 그 job 의 측정 pair 당 forward 시간 ([추정] 표시)
  - 분기 (Correct / Ambiguous / Incorrect) 별, 요청별 잔여 연산량 (판정 이후 T5 busy) 분포
S4b Memo bypass vs FIFO (sim_sched 재사용): 같은 spec 으로 fifo / fifo+bypass 를 돌려 요청별 admission·
    대기·generation 시작 변화를 분해. 측정 run 두 개 (memo on/off) 가 있으면 같은 셀끼리 측정값 비교.
S5 Speculation: 측정 구성요소 (grading / rewrite / web / internal·external refine busy·대기), B 대비 C/Cbn
    같은 질문 짝 E2E 차, 판정 전 제출 작업량, 낭비, 다른 요청 대기 (grading·internal queue 대기) 변화.
    Oracle speculation (분기를 아는 경우: non-Correct 만 admission 때 chain 시작) 을
    (i) 경합 무시 이상 계산 (측정 서비스 시간의 critical path) 과 (ii) sim_sched T5 queue 시뮬레이션으로
    구분. vLLM 경합 변화는 모델링하지 않는다 (sim_sched 한계와 같음).
관측 (측정) 과 추정 (sim / 재조합) 은 표마다 구분한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
C2 = HERE.parent / "c2_gating"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(C2))

from c2_metrics import mean, pct  # noqa: E402
from prelim_plot import SERIES, plt_mod, save  # noqa: E402
from quick_report import ACTS, components, load_cells  # noqa: E402

ROOT = HERE.parents[1]
KINDS = ("grading", "internal_refine", "external_refine")


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def run_cfg(run_dir: str) -> dict:
    p = Path(run_dir) / "config.yaml"
    cfg = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.exists() else {}
    t5 = cfg.get("t5_service") or {}
    return {
        "memo": t5.get("memo"),
        "memo_verify": t5.get("memo_verify"),
        "batch_size": t5.get("batch_size", 1),
    }


def dist(xs) -> dict:
    xs = [x for x in xs if x is not None]
    return {
        "n": len(xs),
        "mean": mean(xs),
        "p50": pct(xs, 0.5),
        "p95": pct(xs, 0.95),
        "max": max(xs) if xs else None,
        "sum": sum(xs) if xs else 0.0,
    }


# ---------------------------------------------------------------- check_memo
def memo_census(check_dir: str | None) -> tuple[dict, dict]:
    """check_memo docs.jsonl -> (index, doc) -> same_tensor, 원인 분류."""
    if not check_dir:
        return {}, {"status": "check_memo 결과 없음"}
    d = Path(check_dir)
    docs = read_jsonl(d / "docs.jsonl")
    same = {}
    cause: Counter = Counter()
    for r in docs:
        key = (int(r["index"]), int(r["doc"]))
        st = r.get("same_tensor")
        same[key] = st
        if st is None:
            cause[f"rule:{r.get('grading_rule')}/{r.get('refine_rule')}"] += 1
        elif st:
            cause[
                "same_tensor:" + ("same_text" if r.get("same_text") else "diff_text_same_ids")
            ] += 1
        else:
            cause["diff_tensor:" + ("over_512_truncated" if r.get("over_512") else "other")] += 1
    summ = {}
    if (d / "summary.json").exists():
        summ = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    n_model = sum(v is not None for v in same.values())
    n_same = sum(bool(v) for v in same.values())
    return same, {
        "status": "ok",
        "dir": str(d),
        "n_docs": len(docs),
        "n_model_docs_both_paths": n_model,
        "n_same_tensor": n_same,
        "same_tensor_rate_of_model_docs": n_same / n_model if n_model else None,
        "same_tensor_rate_of_all_docs": n_same / len(docs) if docs else None,
        "cause_counts": dict(cause),
        "forward_check": summ.get("forward"),
        "memo_decision": summ.get("memo_decision"),
    }


# ---------------------------------------------------------------- S4 cost
def cost_cell(cell: dict, cfgi: dict, same: dict) -> tuple[dict, list[dict]]:
    rows = {r["request_id"]: r for r in cell["rows"] if not r.get("error")}
    act = {k: r["action"] for k, r in rows.items()}
    agg: dict = defaultdict(lambda: defaultdict(float))
    per_req: dict = defaultdict(lambda: defaultdict(float))
    qwait = defaultdict(list)
    for j in cell["jobs"]:
        rid = j["request_id"]
        if rid not in act:
            continue
        a = act[rid]
        k = j["kind"]
        n_pairs = j.get("n_pairs") or 0
        n_fwd = j.get("n_forward") or 0
        hits = j.get("n_memo_hits") or 0
        st = j.get("status")
        for key in (f"{k}|all", f"{k}|{a}"):
            g = agg[key]
            g["jobs"] += 1
            g["jobs_done"] += st == "done"
            g["jobs_cancelled"] += st == "cancelled"
            g["pairs_submitted"] += n_pairs
            if st == "done":
                g["pairs_evaluated"] += n_pairs
                g["rule_pairs"] += max(0, n_pairs - n_fwd - hits)
            g["forward_pairs"] += n_fwd
            g["forward_calls"] += j.get("n_batches") or 0
            g["memo_hits"] += hits
            g["busy_s"] += j.get("busy_s") or 0.0
            g["forward_s"] += j.get("forward_s") or 0.0
            g["queue_wait_s"] += j.get("queue_wait_s") or 0.0
        if j.get("queue_wait_s") is not None:
            qwait[(k, a)].append(j["queue_wait_s"])
            qwait[(k, "all")].append(j["queue_wait_s"])
        per_req[rid][k] += j.get("busy_s") or 0.0
        per_req[rid][k + "_pairs"] += n_fwd
    tot_fwd = sum(agg[f"{k}|all"]["forward_pairs"] for k in KINDS)
    tot_busy = sum(agg[f"{k}|all"]["busy_s"] for k in KINDS)
    reuse = reuse_cost(cell, cfgi, same)
    # 요청별 잔여 연산량 = 판정 이후 T5 (internal + external) busy
    req_rows = []
    for rid, r in rows.items():
        pr = per_req[rid]
        resid = pr["internal_refine"] + pr["external_refine"]
        req_rows.append(
            {
                "request_id": rid,
                "index": r["index"],
                "action": r["action"],
                "e2e": r["e2e_latency"],
                "t5_grading_s": pr["grading"],
                "t5_internal_s": pr["internal_refine"],
                "t5_external_s": pr["external_refine"],
                "t5_residual_after_decision_s": resid,
                "internal_forward_pairs": pr["internal_refine_pairs"],
                "external_forward_pairs": pr["external_refine_pairs"],
                **{f"c_{k}": v for k, v in components(r).items()},
            }
        )
    out = {
        "config": cfgi,
        "n_requests": len(rows),
        "action_counts": dict(Counter(act.values())),
        "totals": {
            "forward_pairs": tot_fwd,
            "t5_busy_s": tot_busy,
            "makespan_s": cell["summary"].get("makespan_s"),
        },
        "by_kind": {
            k: dict(agg[f"{k}|all"])
            | {
                "share_of_forward": agg[f"{k}|all"]["forward_pairs"] / tot_fwd if tot_fwd else None,
                "share_of_busy": agg[f"{k}|all"]["busy_s"] / tot_busy if tot_busy else None,
            }
            for k in KINDS
        },
        "by_kind_action": {
            f"{k}/{a}": dict(agg[f"{k}|{a}"]) for k in KINDS for a in ACTS if f"{k}|{a}" in agg
        },
        "queue_wait": {f"{k}/{a}": dist(v) for (k, a), v in sorted(qwait.items())},
        "reuse": reuse,
        "residual_after_decision_s": {
            a: dist([x["t5_residual_after_decision_s"] for x in req_rows if x["action"] == a])
            for a in ACTS
        },
        "batching_note": f"batch_size={cfgi.get('batch_size')}: forward 호출 수 (n_batches) 와 평가 pair 수를 구분",
    }
    return out, req_rows


def reuse_cost(cell: dict, cfgi: dict, same: dict) -> dict:
    """Internal refinement 중복 (grading 과 같은 입력) 의 비용을 세 기준으로 나눈다.

    중복 pair 수
      memo on (verify off) : 측정 n_memo_hits (이미 forward 하지 않음 = 실현된 절감)
      memo on + memo_verify: hit 도 다시 forward 함 (n_forward 에 포함) -> 절감 0, 중복 수만 측정
      memo off             : check_memo same_tensor (index, doc) 로 셈 [추정: 토큰화 결과 기준]
    pair 당 순수 forward 시간: 같은 요청 grading job 의 forward_s / n_forward (같은 문서, 같은 run 측정)
      [추정: 문서별 시간이 아니라 job 평균]. queue 대기는 따로 보고하고 제거된다고 가정하지 않는다.
    """
    rows = {r["request_id"]: r for r in cell["rows"] if not r.get("error")}
    jobs_by_req = defaultdict(list)
    for j in cell["jobs"]:
        jobs_by_req[j["request_id"]].append(j)
    memo_on, verify = bool(cfgi.get("memo")), bool(cfgi.get("memo_verify"))
    if not memo_on and not same:
        return {
            "status": "memo off run 인데 check_memo 결과 없음 -> 중복 수를 알 수 없음 (--check-memo)"
        }
    tot_fwd = sum(j.get("n_forward") or 0 for j in cell["jobs"])
    tot_fwd_s = sum(j.get("forward_s") or 0.0 for j in cell["jobs"])
    per = []
    for rid, r in rows.items():
        js = jobs_by_req.get(rid, [])
        g = [j for j in js if j["kind"] == "grading" and j.get("n_forward")]
        pp = (sum(j["forward_s"] for j in g) / sum(j["n_forward"] for j in g)) if g else None
        ij = [j for j in js if j["kind"] == "internal_refine" and j.get("status") == "done"]
        if memo_on:
            n_dup = sum(j.get("n_memo_hits") or 0 for j in ij)
        else:
            n_dup = sum(1 for d in range(10) if same.get((r["index"], d))) if ij else 0
        per.append(
            {
                "action": r["action"],
                "e2e": r["e2e_latency"],
                "n_dup": n_dup,
                "dup_exec_s": n_dup * pp if pp is not None else None,
                "internal_exec_s": sum(j.get("busy_s") or 0.0 for j in ij),
                "internal_forward_s": sum(j.get("forward_s") or 0.0 for j in ij),
                "internal_queue_wait_s": sum(j.get("queue_wait_s") or 0.0 for j in ij),
            }
        )
    realized = memo_on and not verify
    n_dup = sum(x["n_dup"] for x in per)
    dup_s = sum(x["dup_exec_s"] or 0.0 for x in per)
    # 분모: memo 가 없었다면의 forward pair / forward 시간
    den_fwd = tot_fwd + (n_dup if realized else 0)
    den_s = tot_fwd_s + (dup_s if realized else 0.0)

    def lat(sub):
        e = sum(x["e2e"] for x in sub)
        return {
            "n": len(sub),
            "dup_pairs": sum(x["n_dup"] for x in sub),
            "dup_exec_s_sum": sum(x["dup_exec_s"] or 0.0 for x in sub),
            "share_of_e2e_sum": (sum(x["dup_exec_s"] or 0.0 for x in sub) / e) if e else None,
            "share_of_e2e_mean_per_request": mean(
                [(x["dup_exec_s"] or 0.0) / x["e2e"] for x in sub if x["e2e"]]
            ),
            "internal_queue_wait_share_of_e2e_sum": (
                sum(x["internal_queue_wait_s"] for x in sub) / e
            )
            if e
            else None,
            "internal_exec_share_of_e2e_sum": (sum(x["internal_exec_s"] for x in sub) / e)
            if e
            else None,
        }

    return {
        "status": "ok",
        "basis": (
            "measured memo hits (실현된 절감)"
            if realized
            else (
                "measured memo hits, memo_verify=true -> hit 도 재계산 (절감 0)"
                if memo_on
                else "[추정] check_memo same_tensor (memo off run)"
            )
        ),
        "realized_in_this_run": realized,
        "dup_pairs": n_dup,
        "A_share_of_forward_pairs": n_dup / den_fwd if den_fwd else None,
        "B_dup_exec_s_est": dup_s,
        "B_share_of_t5_forward_time": dup_s / den_s if den_s else None,
        "C_latency": {
            grp: lat([x for x in per if grp == "all" or x["action"] == grp])
            for grp in ("all", *ACTS)
        },
        "note": "C 의 비율은 중복 forward 순수 실행시간 / 요청 E2E. internal queue 대기는 별도 열이며 "
        "중복 제거로 함께 사라진다고 가정하지 않는다 (대기 변화는 sim 으로만 추정)",
    }


# ---------------------------------------------------------------- sim helpers
def _sim():
    import importlib.util

    spec = importlib.util.spec_from_file_location("c2_sim_sched", C2 / "sim_sched.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["c2_sim_sched"] = m  # dataclass 가 모듈을 찾을 수 있게
    spec.loader.exec_module(m)
    return m


def oracle_sim_cls(ss):
    class OracleSim(ss.Sim):
        """분기를 아는 speculation: non-Correct 요청만 admission 때 rewrite/web chain 시작 (C 규칙),
        Correct 는 chain 을 만들지 않는다. 나머지 (T5 queue, 시간) 는 sim_sched 와 같다."""

        def __init__(self, specs, c, policy, bypass, switch_s):
            super().__init__(specs, "C", c, policy, bypass, switch_s)

        def admit(self, t):
            if self.next_req >= len(self.specs):
                return
            sp = self.specs[self.next_req]
            self.next_req += 1
            rs = ss.ReqState(sp, t)
            self.at(t + sp.o_admit, self.submit, rs, sp.grading, self.graded)
            if sp.action != "correct" and sp.chain is not None:
                self.at(t + sp.chain["to_web"], self.web_end, rs)

    return OracleSim


def sim_detail(sim) -> dict[int, dict]:
    out = {}
    for rs in sim.done:
        w = {
            j.spec.kind: j.t_end - j.t_submit - j.service_s
            for j in rs.jobs
            if j.t_end is not None and not j.cancelled
        }
        out[rs.spec.index] = {
            "action": rs.spec.action,
            "t_admit": rs.t_admit,
            "e2e": rs.t_end - rs.t_admit,
            "gen_start_from_admit": rs.t_gen_start - rs.t_admit,
            "decide_from_admit": rs.t_decide - rs.t_admit,
            **{f"wait_{k}": v for k, v in w.items()},
            "bypassed_jobs": sum(j.bypassed for j in rs.jobs),
        }
    return out


def run_sim(ss, specs, mode, c, policy, bypass, sw, oracle=False):
    sim = (
        oracle_sim_cls(ss)(specs, c, policy, bypass, sw)
        if oracle
        else ss.Sim(specs, mode, c, policy, bypass, sw)
    )
    res = sim.run()
    return sim, res


def paired_detail(a: dict, b: dict) -> dict:
    """b - a (같은 질문)."""
    common = sorted(set(a) & set(b))
    keys = ["e2e", "t_admit", "decide_from_admit", "gen_start_from_admit"] + [
        f"wait_{k}" for k in KINDS
    ]
    out = {"n": len(common)}
    for grp in ("all", *ACTS):
        ids = [i for i in common if grp == "all" or a[i]["action"] == grp]
        out[grp] = {
            "n": len(ids),
            **{
                f"d_{k}": mean(
                    [
                        b[i][k] - a[i][k]
                        for i in ids
                        if a[i].get(k) is not None and b[i].get(k) is not None
                    ]
                )
                for k in keys
            },
            "n_worse": sum(b[i]["e2e"] > a[i]["e2e"] + 1e-9 for i in ids),
            "n_better": sum(b[i]["e2e"] < a[i]["e2e"] - 1e-9 for i in ids),
        }
    return out


# 시뮬레이터 신뢰 기준 (결과를 보기 전에 고정). 하나라도 넘으면 sim 개선율을 확정 해석하지 않는다
SIM_GATE = {"rel_mean": 0.05, "rel_p95": 0.10, "rel_throughput": 0.05, "rel_mae": 0.10}


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    for k, i in enumerate(order):
        r[i] = float(k)
    return r


def _corr(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if not va or not vb:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True)) / (va * vb) ** 0.5


def sim_validation(ss, cell, mode, c) -> dict:
    """측정 FIFO (이 셀의 실제 실행) vs 같은 trace 로 만든 sim FIFO."""
    specs, info = ss.build_specs(cell, mode)
    sim, res = run_sim(ss, specs, mode, c, "fifo", False, info["switch_gap_s"])
    d = sim_detail(sim)
    ids = [s.index for s in specs if s.index in d]
    me = [next(s.measured_e2e for s in specs if s.index == i) for i in ids]
    se = [d[i]["e2e"] for i in ids]
    err = [y - x for x, y in zip(me, se, strict=True)]
    rel = [e / x for e, x in zip(err, me, strict=True) if x]
    n = len(ids)
    m_thr = n / cell["summary"]["makespan_s"] if cell["summary"].get("makespan_s") else None
    s_thr = n / res["makespan"] if res["makespan"] else None
    out = {
        "n": n,
        "measured": {"mean": mean(me), "p95": pct(me, 0.95), "throughput": m_thr},
        "sim_fifo": {"mean": mean(se), "p95": pct(se, 0.95), "throughput": s_thr},
        "rel_err": {
            "mean": mean(se) / mean(me) - 1 if mean(me) else None,
            "p95": pct(se, 0.95) / pct(me, 0.95) - 1 if pct(me, 0.95) else None,
            "throughput": s_thr / m_thr - 1 if m_thr and s_thr else None,
        },
        "per_request": {
            "mean_signed_err_s": mean(err),
            "mae_s": mean([abs(x) for x in err]),
            "abs_err_p50_s": pct([abs(x) for x in err], 0.5),
            "abs_err_p95_s": pct([abs(x) for x in err], 0.95),
            "max_abs_err_s": max((abs(x) for x in err), default=None),
            "rel_mae": mean([abs(x) for x in rel]),
            "pearson": _corr(me, se),
            "spearman": _corr(_rank(me), _rank(se)),
        },
        "by_action": {
            a: {
                "measured_mean": mean(
                    [x for x, i in zip(me, ids, strict=True) if d[i]["action"] == a]
                ),
                "sim_mean": mean([y for y, i in zip(se, ids, strict=True) if d[i]["action"] == a]),
            }
            for a in ACTS
        },
        "spec_info": info,
    }
    r = out["rel_err"]
    checks = {
        "rel_mean": r["mean"],
        "rel_p95": r["p95"],
        "rel_throughput": r["throughput"],
        "rel_mae": out["per_request"]["rel_mae"],
    }
    fails = [k for k, v in checks.items() if v is None or abs(v) > SIM_GATE[k]]
    out["gate"] = SIM_GATE
    out["trusted"] = not fails
    out["gate_fail"] = fails
    return out


def bypass_study(ss, cell, mode, c) -> dict:
    specs, info = ss.build_specs(cell, mode)
    sw = info["switch_gap_s"]
    n_memo_only = sum(
        1 for s in specs for js in (s.grading, s.internal, s.ext) if js is not None and js.memo_only
    )
    s0, r0 = run_sim(ss, specs, mode, c, "fifo", False, sw)
    s1, r1 = run_sim(ss, specs, mode, c, "fifo", True, sw)
    d0, d1 = sim_detail(s0), sim_detail(s1)
    m0, m1 = ss.metrics(r0, c), ss.metrics(r1, c)
    order0 = [i for i, _ in sorted(d0.items(), key=lambda kv: kv[1]["t_admit"])]
    order1 = [i for i, _ in sorted(d1.items(), key=lambda kv: kv[1]["t_admit"])]
    meas = {s.index: s.measured_e2e for s in specs}
    return {
        "basis": "[sim] sim_sched 같은 spec, fifo vs fifo+bypass (bypass = memo-only job 이 queue 를 거치지 않음)",
        "n_memo_only_jobs": n_memo_only,
        "forward_pairs_same": True,  # bypass 는 forward 수를 바꾸지 않는다 (memo-only job 은 forward 0)
        "t5_busy": {"fifo": r0["t5_busy"], "fifo+bypass": r1["t5_busy"]},
        "fifo": {k: m0[k] for k in ("mean", "p50", "p95", "throughput", "makespan")},
        "fifo+bypass": {k: m1[k] for k in ("mean", "p50", "p95", "throughput", "makespan")},
        "fifo_validation_mean_abs_err_vs_measured": mean(
            [abs(d0[i]["e2e"] - meas[i]) for i in d0 if i in meas]
        ),
        "paired_bypass_minus_fifo": paired_detail(d0, d1),
        "admission_order_changed": order0 != order1,
        "admission_order_kendall_like": sum(
            1 for x, y in zip(order0, order1, strict=False) if x != y
        ),
    }


def speculation_study(ss, cells: dict, c: int) -> dict:
    out: dict = {"concurrency": c, "by_trace": {}}
    for mode in ("B", "C", "Cbn"):
        cell = cells.get((mode, c))
        if not cell:
            continue
        specs, info = ss.build_specs(cell, mode)
        sw = info["switch_gap_s"]
        sims = {}
        for name, m, orc in (
            ("B_sim", "B", False),
            ("C_sim", "C", False),
            ("Oracle_sim", "C", True),
        ):
            s, _ = run_sim(ss, specs, m, c, "fifo", False, sw, oracle=orc)
            sims[name] = sim_detail(s)
        ideal = ideal_paths(specs)
        meas = {s.index: s.measured_e2e for s in specs}
        out["by_trace"][mode] = {
            "spec_info": info,
            "sim_mean_e2e": {k: mean([v["e2e"] for v in d.values()]) for k, d in sims.items()},
            "sim_by_action": {
                k: {a: mean([v["e2e"] for v in d.values() if v["action"] == a]) for a in ACTS}
                for k, d in sims.items()
            },
            "oracle_vs_B_sim": paired_detail(sims["B_sim"], sims["Oracle_sim"]),
            "C_vs_B_sim": paired_detail(sims["B_sim"], sims["C_sim"]),
            "ideal_no_contention": ideal,
            "measured_mean_e2e": mean(list(meas.values())),
            "note": "ideal = 측정 서비스 시간의 critical path (queue 대기 0). sim = T5 queue 경합 반영, vLLM 경합 미반영",
        }
    return out


def ideal_paths(specs) -> dict:
    """경합 없는 critical path: B (판정 후 chain) vs Oracle (non-Correct 는 admission 에 chain 시작)."""
    rows = []
    for s in specs:
        g = s.o_admit + (s.grading.cpu_s if s.grading else 0) + s.o_decide
        inten = (
            (s.int_off + (s.internal.cpu_s if s.internal else 0))
            if s.action != "incorrect"
            else 0.0
        )
        if s.action != "correct" and s.chain is not None:
            ext = (
                s.chain["to_web"]
                + s.chain["ext_off"]
                + (s.ext.cpu_s if s.ext else 0)
                + s.chain["ext_tail"]
            )
        else:
            ext = None
        b = g + max(inten, ext or 0.0) + s.o_ready + s.gen
        o = max(g + inten, ext if ext is not None else 0.0) + s.o_ready + s.gen
        rows.append(
            {"action": s.action, "B": b, "Oracle": o, "saving": b - o, "external_path": ext}
        )
    return {
        "mean_B": mean([r["B"] for r in rows]),
        "mean_Oracle": mean([r["Oracle"] for r in rows]),
        "mean_saving": mean([r["saving"] for r in rows]),
        "saving_by_action": {
            a: mean([r["saving"] for r in rows if r["action"] == a]) for a in ACTS
        },
    }


def measured_spec(cells: dict, c: int) -> dict:
    """측정값: 구성요소, 판정 전 제출, 낭비, 다른 요청 대기 (B 대비 같은 질문 짝)."""
    out = {}
    base = cells.get(("B", c))
    for mode in ("B", "C", "Cbn"):
        cell = cells.get((mode, c))
        if not cell:
            continue
        s = cell["summary"]
        rows = {r["index"]: r for r in cell["rows"] if not r.get("error")}
        chains = {ch["request_id"]: ch for ch in cell["chains"]}
        rw, web = [], []
        for ch in chains.values():
            st = ch.get("steps") or {}
            if "rewrite" in st and st["rewrite"].get("wall") is not None:
                rw.append(st["rewrite"]["wall"])
            wl = (ch.get("web") or {}).get("latency")
            if wl is not None:
                web.append(wl)
        decided = {r["request_id"]: r["decided_at"] for r in rows.values()}
        early = [
            j
            for j in cell["jobs"]
            if j["kind"] == "external_refine"
            and j["request_id"] in decided
            and j["t_submit"] < decided[j["request_id"]]
        ]
        act = {r["request_id"]: r["action"] for r in rows.values()}
        o = {
            "e2e": s.get("e2e"),
            "e2e_by_action": {
                a: (s.get("e2e_by_action", {}).get(a) or {}).get("mean") for a in ACTS
            },
            "grading_wall": dist([r.get("grading_wall") for r in rows.values()]),
            "rewrite_wall": dist(rw),
            "web_latency": dist(web),
            "t5_queue_wait": (s.get("t5") or {}).get("queue_wait_s"),
            "t5_busy_per_request": (s.get("t5") or {}).get("busy_per_request_mean_s"),
            "submitted_before_decision": {
                "n_external_jobs": len(early),
                "pairs": sum(j.get("n_pairs") or 0 for j in early),
                "forward_pairs": sum(j.get("n_forward") or 0 for j in early),
                "busy_s": sum(j.get("busy_s") or 0.0 for j in early),
                "of_which_correct_wasted_busy_s": sum(
                    j.get("busy_s") or 0.0 for j in early if act.get(j["request_id"]) == "correct"
                ),
            },
            "waste": s.get("waste"),
            "overlap": s.get("overlap"),
        }
        if base is not None and mode != "B":
            brow = {r["index"]: r for r in base["rows"] if not r.get("error")}
            common = sorted(set(brow) & set(rows))
            pd = {}
            for grp in ("all", *ACTS):
                ids = [i for i in common if grp == "all" or brow[i]["action"] == grp]
                pd[grp] = {
                    "n": len(ids),
                    "d_e2e_mean": mean(
                        [rows[i]["e2e_latency"] - brow[i]["e2e_latency"] for i in ids]
                    ),
                    "d_grading_wall_mean": mean(
                        [
                            rows[i]["grading_wall"] - brow[i]["grading_wall"]
                            for i in ids
                            if rows[i].get("grading_wall") is not None
                            and brow[i].get("grading_wall") is not None
                        ]
                    ),
                }
            o["paired_vs_B_measured"] = pd
            bq = (base["summary"].get("t5") or {}).get("queue_wait_s") or {}
            mq = (s.get("t5") or {}).get("queue_wait_s") or {}
            o["queue_wait_mean_change_vs_B"] = {
                k: (mq[k].get("mean") - bq[k].get("mean"))
                if (
                    k in mq
                    and k in bq
                    and mq[k].get("mean") is not None
                    and bq[k].get("mean") is not None
                )
                else None
                for k in sorted(set(mq) | set(bq))
            }
        out[mode] = o
    return out


def measured_memo_compare(groups: dict) -> dict | None:
    """memo 설정이 다른 두 run 묶음의 같은 셀 측정 비교."""
    names = list(groups)
    if len(names) < 2:
        return None
    a, b = names[0], names[1]
    ga, gb = groups[a], groups[b]
    out = {"a": {"name": a, **ga["cfg"]}, "b": {"name": b, **gb["cfg"]}, "cells": {}}
    for key in sorted(set(ga["cells"]) & set(gb["cells"])):
        ca, cb = ga["cells"][key], gb["cells"][key]
        ra = {r["index"]: r for r in ca["rows"] if not r.get("error")}
        rb = {r["index"]: r for r in cb["rows"] if not r.get("error")}
        common = sorted(set(ra) & set(rb))
        sa, sb = ca["summary"], cb["summary"]
        same_work = sorted(ra) == sorted(rb) and Counter(
            r["action"] for r in ra.values()
        ) == Counter(r["action"] for r in rb.values())
        out["cells"][f"{key[0]}@c{key[1]}"] = {
            "workload_same_questions_and_actions": same_work,
            "n_common": len(common),
            "forward_pairs": [sa["t5"]["n_forward_pairs"], sb["t5"]["n_forward_pairs"]],
            "memo_hits": [sa["t5"]["memo_hits"], sb["t5"]["memo_hits"]],
            "t5_busy_total_s": [sa["t5"]["busy_total_s"], sb["t5"]["busy_total_s"]],
            "e2e_mean": [sa["e2e"]["mean"], sb["e2e"]["mean"]],
            "e2e_p95": [sa["e2e"]["p95"], sb["e2e"]["p95"]],
            "throughput": [sa["throughput_rps"], sb["throughput_rps"]],
            "queue_wait_mean": {
                k: [
                    (sa["t5"]["queue_wait_s"].get(k) or {}).get("mean"),
                    (sb["t5"]["queue_wait_s"].get(k) or {}).get("mean"),
                ]
                for k in sorted(set(sa["t5"]["queue_wait_s"]) | set(sb["t5"]["queue_wait_s"]))
            },
            "paired_d_e2e_b_minus_a": {
                grp: mean(
                    [
                        rb[i]["e2e_latency"] - ra[i]["e2e_latency"]
                        for i in common
                        if grp == "all" or ra[i]["action"] == grp
                    ]
                )
                for grp in ("all", *ACTS)
            },
            "gpu_util_mean": [
                (sa.get("gpu") or {}).get("util_mean"),
                (sb.get("gpu") or {}).get("util_mean"),
            ],
            "run_order_note": "두 run 의 실행 시각·서버 상태가 다르면 차이에 섞인다 (run_meta 확인)",
        }
    return out


# ---------------------------------------------------------------- figures / report
def figures(d: Path, cost: dict, spec: dict) -> list[str]:
    plt = plt_mod()
    figs = []
    # 5 T5 단계별 비율 (forward pair / busy)
    cells = [(k, v) for k, v in cost.items()]
    if cells:
        fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(cells)), 3.8))
        bottom = [0.0] * len(cells)
        for n, k in enumerate(KINDS):
            vals = [100 * (v["by_kind"][k]["share_of_busy"] or 0) for _, v in cells]
            ax.bar(
                [c for c, _ in cells],
                vals,
                0.6,
                bottom=bottom,
                color=SERIES[n],
                label=k,
                edgecolor="#ffffff",
                linewidth=1.5,
            )
            bottom = [b + x for b, x in zip(bottom, vals, strict=True)]
        ax.set_ylabel("% of T5 busy time")
        ax.set_title("T5 work share by CRAG stage (measured)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
        figs.append(save(fig, d / "fig5_t5_stage_share.png"))
    # 6 queue waiting by mode / kind
    rows = []
    for c, sp in spec.items():
        for m, v in sp.get("measured", {}).items():
            q = v.get("t5_queue_wait") or {}
            rows.append((f"{m}@{c}", {k: (q.get(k) or {}).get("mean") for k in KINDS}))
    if rows:
        import numpy as np

        fig, ax = plt.subplots(figsize=(max(5, 1.4 * len(rows)), 3.8))
        x = np.arange(len(rows))
        w = 0.26
        for n, k in enumerate(KINDS):
            vals = [r[1].get(k) or 0 for r in rows]
            ax.bar(x + (n - 1) * w, vals, w, color=SERIES[n], label=k)
        ax.set_xticks(x, [r[0] for r in rows])
        ax.set_ylabel("mean queue wait (s)")
        ax.set_title("T5 queue waiting by policy (measured)")
        ax.legend()
        figs.append(save(fig, d / "fig6_queue_wait_by_policy.png", "missing bar = job kind absent"))
    # 7 중복 비용: forward 비율 / GPU forward 시간 비율 / E2E 비율 (queue 대기 별도)
    rr = [(c, v["reuse"]) for c, v in cost.items() if v["reuse"].get("status") == "ok"]
    if rr:
        import numpy as np

        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(rr)), 3.8))
        x = np.arange(len(rr))
        w = 0.2
        series = [
            ("% forward pairs", lambda r: r["A_share_of_forward_pairs"]),
            ("% T5 forward time", lambda r: r["B_share_of_t5_forward_time"]),
            ("% E2E (exec only)", lambda r: r["C_latency"]["all"]["share_of_e2e_sum"]),
            (
                "% E2E internal queue wait",
                lambda r: r["C_latency"]["all"]["internal_queue_wait_share_of_e2e_sum"],
            ),
        ]
        for n, (lab, fn) in enumerate(series):
            vals = [100 * (fn(r) or 0) for _, r in rr]
            ax.bar(x + (n - 1.5) * w, vals, w, color=SERIES[n], label=lab)
        ax.set_xticks(x, [c for c, _ in rr])
        ax.set_ylabel("%")
        ax.set_title("Duplicate internal-refinement evaluations: cost shares")
        ax.legend(fontsize=7)
        figs.append(
            save(
                fig,
                d / "fig7_reusable_t5.png",
                "exec share = dup pairs x per-pair forward time [est]; queue wait shown separately, not assumed removable",
            )
        )
    return figs


def f(x, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def render(name, data) -> str:
    L = [
        f"# CRAG 비용 / Speculation 재분석 {name}",
        "",
        "> CPU 전용. [측정] = trace 값, [sim] = sim_sched 시뮬레이션, [추정] = 재조합.",
        "",
    ]
    mc = data["check_memo"]
    L += ["## Internal refinement 중복 원인 (코드 + check_memo)", ""]
    L += [f"- {x}" for x in data["code_facts"]]
    if mc.get("status") == "ok":
        L.append(
            f"- [측정] check_memo: 두 경로 모두 모델 채점 문서 {mc['n_model_docs_both_paths']} 중 같은 텐서 {mc['n_same_tensor']} "
            f"({f(mc['same_tensor_rate_of_model_docs'])}), 원인 분류 {mc['cause_counts']}"
        )
        fw = mc.get("forward_check") or {}
        if fw:
            L.append(
                f"- [측정] forward 검증: same_tensor 문서 {fw.get('same_tensor_docs')} 중 점수 비트 일치 "
                f"{fw.get('same_tensor_score_bit_equal')}, memo 적용 refinement 텍스트 일치 "
                f"{fw.get('refinement_text_equal_with_memo')}/{fw.get('questions')}, memo_mismatch {fw.get('memo_mismatch')}"
            )
    else:
        L.append(f"- check_memo: {mc.get('status')}")
    L += [
        "",
        "## T5 비용 (S4, [측정])",
        "",
        "| 셀 | memo | verify | forward pair | grading | internal | external | busy s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c, v in data["cost"].items():
        bk = v["by_kind"]
        L.append(
            f"| {c} | {v['config'].get('memo')} | {v['config'].get('memo_verify')} | {f(v['totals']['forward_pairs'], 0)} | "
            + " | ".join(
                f"{f(bk[k]['forward_pairs'], 0)} ({f(bk[k]['share_of_forward'], 2)})" for k in KINDS
            )
            + f" | {f(v['totals']['t5_busy_s'], 1)} |"
        )
    L += [
        "",
        "### Internal refinement 중복 비용: 세 기준 분리 (queue 대기는 제거 가정 안 함)",
        "",
        "| 셀 | 근거 | 중복 pair | A forward 비율 | B T5 forward 시간 비율 [추정] | C E2E 비율 (실행만) | 요청별 평균 | internal queue 대기 / E2E | internal 실행 / E2E |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c, v in data["cost"].items():
        r = v["reuse"]
        if r.get("status") != "ok":
            L.append(f"| {c} | {r.get('status')} | | | | | | | |")
            continue
        la = r["C_latency"]["all"]
        L.append(
            f"| {c} | {r['basis']} | {r['dup_pairs']} | {f(r['A_share_of_forward_pairs'])} | {f(r['B_share_of_t5_forward_time'])} | "
            f"{f(la['share_of_e2e_sum'])} | {f(la['share_of_e2e_mean_per_request'])} | {f(la['internal_queue_wait_share_of_e2e_sum'])} | {f(la['internal_exec_share_of_e2e_sum'])} |"
        )
    L += [
        "",
        "- 분기별 값: cost.json `cost.<셀>.reuse.C_latency.<action>`. 평가 pair (= sample) 와 forward 호출 수: `by_kind.*.pairs_evaluated` / `forward_calls`.",
        "- 중복을 없애면 줄어드는 것은 B (순수 forward 시간). queue 대기 변화는 다른 요청 순서에 달려 있어 sim 으로만 추정한다.",
        "",
    ]
    L += [
        "## 시뮬레이터 검증: 실측 FIFO vs sim FIFO (같은 trace)",
        "",
        f"사전 기준 {SIM_GATE} (상대 오차). 통과하지 못한 셀의 sim 개선율 (bypass / SJF / DAG / Oracle) 은 확정 해석하지 않는다.",
        "",
        "| 셀 | n | mean 실측/sim | P95 실측/sim | 처리량 실측/sim | 요청별 MAE s | 상대 MAE | |err| P95 s | Spearman | 신뢰 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c, v in data["sim_validation"].items():
        m, s_, pr = v["measured"], v["sim_fifo"], v["per_request"]
        L.append(
            f"| {c} | {v['n']} | {f(m['mean'])} / {f(s_['mean'])} | {f(m['p95'])} / {f(s_['p95'])} | "
            f"{f(m['throughput'])} / {f(s_['throughput'])} | {f(pr['mae_s'])} | {f(pr['rel_mae'])} | {f(pr['abs_err_p95_s'])} | "
            f"{f(pr['spearman'])} | {'통과' if v['trusted'] else '실패: ' + ','.join(v['gate_fail'])} |"
        )
    L += [
        "",
        "## Memo bypass vs FIFO (S4b)",
        "",
        "- 비교는 sim FIFO vs sim FIFO+bypass (같은 spec). 실측 FIFO 와 sim bypass 를 직접 비교하면 sim 오차가 섞인다.",
        "",
    ]
    for c, v in data["bypass"].items():
        p = v["paired_bypass_minus_fifo"]
        L.append(
            f"- [sim] {c}: memo-only job {v['n_memo_only_jobs']}, mean E2E fifo {f(v['fifo']['mean'])} -> bypass {f(v['fifo+bypass']['mean'])}, "
            f"P95 {f(v['fifo']['p95'])} -> {f(v['fifo+bypass']['p95'])}, admission 순서 변경 {v['admission_order_changed']}"
        )
        for grp in ("all", *ACTS):
            g = p.get(grp) or {}
            L.append(
                f"  - {grp} (n={g.get('n')}): dE2E {f(g.get('d_e2e'))}, d admit {f(g.get('d_t_admit'))}, "
                f"d grading wait {f(g.get('d_wait_grading'))}, d internal wait {f(g.get('d_wait_internal_refine'))}, "
                f"d external wait {f(g.get('d_wait_external_refine'))}, d gen start {f(g.get('d_gen_start_from_admit'))}, "
                f"악화 {g.get('n_worse')} / 개선 {g.get('n_better')}"
            )
    if data.get("memo_measured"):
        L += ["", "### [측정] memo 설정이 다른 run 비교", ""]
        mm = data["memo_measured"]
        L.append(f"- a={mm['a']}, b={mm['b']}")
        for k, v in mm["cells"].items():
            L.append(
                f"- {k}: 같은 workload {v['workload_same_questions_and_actions']}, forward {v['forward_pairs']}, busy {v['t5_busy_total_s']}, "
                f"E2E mean {v['e2e_mean']}, paired d(b-a) {v['paired_d_e2e_b_minus_a']}, queue {v['queue_wait_mean']}"
            )
    L += ["", "## Speculation (S5)", ""]
    for c, sp in data["spec"].items():
        for m, v in sp.get("measured", {}).items():
            pv = v.get("paired_vs_B_measured") or {}
            sb = v["submitted_before_decision"]
            L.append(
                f"- [측정] {m}@{c}: E2E mean {f((v['e2e'] or {}).get('mean'))}, grading {f(v['grading_wall']['mean'])}, rewrite {f(v['rewrite_wall']['mean'])}, "
                f"web {f(v['web_latency']['mean'])}, 판정 전 external job {sb['n_external_jobs']} (busy {f(sb['busy_s'], 1)}s, Correct 낭비 {f(sb['of_which_correct_wasted_busy_s'], 1)}s)"
                + (
                    ", vs B 짝 dE2E "
                    + ", ".join(g + ":" + f(x.get("d_e2e_mean")) for g, x in pv.items())
                    if pv
                    else ""
                )
                + (
                    f", queue 대기 변화 { ({k: f(x) for k, x in (v.get('queue_wait_mean_change_vs_B') or {}).items()}) }"
                    if m != "B"
                    else ""
                )
            )
        for m, v in sp.get("sim", {}).get("by_trace", {}).items():
            idl = v["ideal_no_contention"]
            L.append(
                f"- [sim/{m} trace] mean E2E B {f(v['sim_mean_e2e']['B_sim'])}, C {f(v['sim_mean_e2e']['C_sim'])}, "
                f"Oracle {f(v['sim_mean_e2e']['Oracle_sim'])}; [추정 ideal, 경합 무시] B {f(idl['mean_B'])} -> Oracle {f(idl['mean_Oracle'])} "
                f"(분기별 절감 { ({a: f(x) for a, x in idl['saving_by_action'].items()}) })"
            )
    L += ["", "## 한계", ""] + [f"- {x}" for x in data["limits"]] + [""]
    return "\n".join(L)


CODE_FACTS = [
    "[코드] 공식 decompose_mode=selection: extract_strips(psg) == [psg] (refinement.py) -> internal refinement 의 strip 은 grading 과 같은 10문서. 중복은 공식 알고리즘 의미 (구현 오류 아님)",
    "[코드] 차이: grading = normalize_passage (strip, \\n/\\t -> 공백) + truncation=False + 빈 문서 -1.0 규칙 / refinement = '[sep]' 분할 (앞뒤 공백 유지) + truncation=True + 4단어 미만 -1.0 규칙 (t5_service.OfficialRules)",
    "[코드] 같은 runner (같은 tokenizer·가중치·dtype·device, padding=max_length 512) -> input_ids 가 같으면 attention mask 도 같다 (오른쪽 padding, n_tokens 로 생성). 512 초과 문서는 truncation 여부로 텐서가 달라 재사용 불가",
    "[코드] memo key = input_ids (padding 포함) sha1, 요청 안에서만 (T5Service memo). memo_verify 로 비트 일치 확인",
]
LIMITS = [
    "sim 은 T5 단일 서버 queue 만 모델링: vLLM 경합·GPU 공유 효과 변화는 반영하지 않음 (sim_sched 와 같음)",
    "memo off run 의 재사용 가능 시간은 같은 job 의 평균 pair forward 시간 x 재사용 pair 수 [추정]",
    "C Correct 요청의 미실행 external 은 sim_sched 규칙대로 추정 (spec_info 개수 참고)",
    "측정 run 간 비교는 실행 시각·서버 상태 차이를 포함",
]


def load_group(dirs: list[str]) -> dict:
    cfgs = [run_cfg(d) for d in dirs]
    if any(c != cfgs[0] for c in cfgs):
        raise SystemExit(f"같은 묶음 안에서 t5_service 설정이 다름: {cfgs}")
    return {"cells": load_cells(dirs), "cfg": cfgs[0], "dirs": dirs}


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="c2_gating run 폴더 (conds/ 포함)")
    ap.add_argument(
        "--runs-alt",
        action="append",
        default=[],
        help="name=dir1,dir2 (memo 설정이 다른 묶음, 측정 비교)",
    )
    ap.add_argument("--check-memo", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-sim", action="store_true")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "prelim" / "analysis"))
    a = ap.parse_args(argv)
    groups = {"main": load_group(a.runs)}
    for s in a.runs_alt:
        n, _, ds = s.partition("=")
        groups[n] = load_group(ds.split(","))
    same, mc = memo_census(a.check_memo)
    main_g = groups["main"]
    cost, req_rows = {}, []
    for (m, c), cell in sorted(main_g["cells"].items(), key=lambda kv: (kv[0][1], kv[0][0])):
        v, rr = cost_cell(cell, main_g["cfg"], same)
        cost[f"{m}@c{c}"] = v
        req_rows += [{"cell": f"{m}@c{c}", **r} for r in rr]
    ss = None if a.no_sim else _sim()
    bypass, spec, validation = {}, {}, {}
    for c in sorted({c for _, c in main_g["cells"]}):
        spec[f"c{c}"] = {"measured": measured_spec(main_g["cells"], c)}
        if ss:
            spec[f"c{c}"]["sim"] = speculation_study(ss, main_g["cells"], c)
            for m in ("B", "C", "Cbn"):
                if (m, c) in main_g["cells"]:
                    cell = main_g["cells"][(m, c)]
                    validation[f"{m}@c{c}"] = sim_validation(ss, cell, m, c)
                    bypass[f"{m}@c{c}"] = bypass_study(ss, cell, m, c)
    data = {
        "runs": {k: g["dirs"] for k, g in groups.items()},
        "configs": {k: g["cfg"] for k, g in groups.items()},
        "check_memo": mc,
        "code_facts": CODE_FACTS,
        "cost": cost,
        "sim_validation": validation,
        "bypass": bypass,
        "memo_measured": measured_memo_compare(groups),
        "spec": spec,
        "limits": LIMITS,
    }
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    data["figures"] = figures(d, cost, spec)
    (d / "cost.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), "utf-8"
    )
    keys = list(dict.fromkeys(k for r in req_rows for k in r))
    with open(d / "requests.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(req_rows)
    cells_rows = [
        {
            "cell": c,
            "memo": v["config"].get("memo"),
            **{
                f"{k}_{x}": v["by_kind"][k].get(x)
                for k in KINDS
                for x in (
                    "pairs_evaluated",
                    "forward_pairs",
                    "forward_calls",
                    "memo_hits",
                    "rule_pairs",
                    "busy_s",
                    "queue_wait_s",
                    "share_of_busy",
                )
            },
        }
        for c, v in cost.items()
    ]
    keys = list(dict.fromkeys(k for r in cells_rows for k in r))
    with open(d / "cells.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(cells_rows)
    text = render(a.name, data)
    (d / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
