"""기존 run 의 trace 로 T5 queue 정책을 CPU 시뮬레이션 (GPU·재실행 없음, 예비 분석).

    uv run python experiments/c2_gating/sim_sched.py \
        results/c2_gating/controlled_replay/quick/htmlp_q1_c16_q32 --name htmlp_q1_sim_c16
-> results/c2_gating/analysis/<name>/{sim_report.md, sim.json, requests_sim.csv}

모델 (모두 trace 에서 측정한 값, 조건마다 그 조건 자신의 trace 사용 — 조건 간 시간 차용 없음):
  closed loop: 동시 c, admission 순서 = 측정 admission 순서, 완료 즉시 다음 요청.
  요청 DAG (c2_pipeline 과 같음):
    admit -(o_admit)-> grading job -> (o_decide) 판정
    B   : 판정 -(rw_off)-> rewrite -> web -(ext_off)-> external job
    C   : admit -(rw_off)-> rewrite -> web -(ext_off)-> external job (판정 전 submit 가능).
          Correct 판정 시 queue 의 external 은 제거, 실행 중이면 현재 pair 끝에서 정지 (낭비 기록)
    Cbn : C 와 같으나 external 은 max(web 끝, 판정) 뒤에만 submit, Correct 면 submit 안 함
    판정 -(int_off)-> internal job (correct / ambiguous)
    필요한 internal / external 끝 -(o_ready)-> generation (gen = 측정 generation 시작 -> 요청 끝)
  T5: 단일 서버, job 은 pair 단위로 순차 실행 (batch 1), pair 시간 = 측정 점유 시간 / pair 수.
      job (또는 chunk) 을 새로 고를 때마다 switch 비용 = 측정 run 에서 queue 가 비지 않았을 때의
      job 간 간격 중앙값 (모든 정책에 같게 적용).
  rewrite / web / generation 시간, T5 pair 시간은 측정값으로 고정 (순서가 바뀌어 vLLM 과의
  중첩이 달라질 때의 경합 변화는 모델링하지 않음 -> 한계로 보고).
  측정되지 않은 값: C 의 Correct 요청 external 은 실행되지 않았으므로 pair 시간 = 그 셀 external
  pair 시간 중앙값 (추정, 개수 보고). C 에서 판정 전에 external 이 submit 되지 않은 Correct 는
  external pair 수를 알 수 없어 submit 안 함으로 둔다 (개수 보고).

정책 (queue 에서 다음 job 선택, 같은 키면 enqueue 순서):
  fifo            측정 구현 (job 단위 FIFO, 비선점)
  internal_first  internal > 나머지
  grading_first   grading > 나머지
  chunk{K}        external 을 K pair 마다 양보 (queue 끝으로 재진입), 그 외 FIFO
  da{K}           chunk{K} + 의존성: [요청의 마지막 의존 작업] > grading > [나머지 필요 작업]
                  > [판정 전 speculative external]
  sjf             비선점, 남은 실행 시간 최소
  srpt            pair 경계 선점, 남은 실행 시간 최소
  +bypass         memo-only job (측정 n_forward == 0) 은 queue 를 거치지 않고 호출 thread 에서
                  측정 점유 시간 (토큰화) 만큼 걸려 끝남. 모든 정책과 조합.

확장 정책 (`<family>[param]:<est>[+ac]`, bypass 공통 적용):
  est = o (Oracle): job 의 실제 pair 시간 / 요청의 실제 미래 T5 작업을 안다.
  est = r (Runtime): submit 시 알 수 있는 pair 수 + 지금까지 끝난 job 에서 배운 kind 별 pair 시간
                     평균, 분기 (판정) 는 판정 뒤에만, 미래 작업은 끝난 job 의 kind 별 평균.
  pair            남은 pair 수 최소 (비선점, Runtime)
  sjf             남은 예상 시간 최소 (비선점). sjf:o == 기존 sjf
  age{a}          aging: key = 남은 예상 시간 - a * 대기 시간 (a: 대기 1초당 상쇄되는 작업 초)
  hrrn            (대기 + 남은) / 남은 최대 (파라미터 없는 aging)
  cap{m}          대기 > W 인 job 을 먼저 (그들끼리 submit 순), 아니면 SJF.
                  W = m * job 평균 T5 시간 (o: trace 전체 평균, r: 끝난 job 의 온라인 평균)
  dag{b}          요청 단위: key = 요청의 남은 T5 작업 (queue/실행 중 + 분기별 미래 작업 기대값)
                  - b * 요청 경과 시간. 판정 전 speculative external 은 뒤로.
  +ac             Adaptive chunking: 실행 job 이 quantum (= ac_mult * switch 비용) 이상 돌았고
                  queue 에 같은 정책 key 가 더 좋은 job 이 있을 때만 pair 경계에서 양보.
                  chunk 크기 (pair) 는 job 의 pair 시간과 queue 상태에 따라 달라짐.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import itertools
import json
import random
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_metrics import mean, pct  # noqa: E402
from quick_report import ACTS, boot_ci, load_cells  # noqa: E402

ROOT = HERE.parents[1]
BASE_POLICIES = (
    "fifo",
    "internal_first",
    "grading_first",
    "chunk1",
    "chunk4",
    "da1",
    "da4",
    "sjf",
    "srpt",
)
# 파라미터는 log 간격 grid 로 trade-off 곡선 전체를 본다 (32문항에서 최적점 고르기 용도 아님)
_FAMS = (
    "sjf",
    *(f"age{a}" for a in ("0.03", "0.1", "0.3", "1")),
    "hrrn",
    *(f"cap{m}" for m in ("10", "30", "100")),
    *(f"dag{b}" for b in ("0", "0.03", "0.1", "0.3", "1")),
)
NEW_POLICIES = tuple(
    f"{fam}:{e}{ac}"
    for e in ("r", "o")
    for fam in ("pair", *_FAMS)
    if not (fam == "pair" and e == "o")
    for ac in ("", "+ac")
)


def parse_policy(p: str) -> dict:
    ac = p.endswith("+ac")
    core = p[:-3] if ac else p
    fam, _, est = core.partition(":")
    m = re.fullmatch(r"([a-z_]+?)(\d+(?:\.\d+)?)?", fam)
    if m is None:
        raise ValueError(p)
    return {
        "fam": m.group(1),
        "param": float(m.group(2)) if m.group(2) else None,
        "est": est or None,
        "ac": ac,
        "legacy": not est,
    }


def info_class(p: str) -> str:
    """정책이 쓰는 정보: Oracle (실제 작업 시간) / Runtime (런타임에 얻을 수 있는 정보만)."""
    q = parse_policy(p.removesuffix("+bypass"))
    if q["legacy"]:
        return "Oracle" if q["fam"] in ("sjf", "srpt") else "Runtime"
    return "Oracle" if q["est"] == "o" else "Runtime"


# ---------------------------------------------------------------- trace -> spec
@dataclass
class JobSpec:
    kind: str
    n_pairs: int
    per_pair: float
    cpu_s: float  # 점유 시간 전체 (bypass 때 호출 thread 에서 걸리는 시간)
    memo_only: bool
    estimated: bool = False


@dataclass
class ReqSpec:
    rid: str
    index: int
    action: str
    order: int
    o_admit: float
    grading: JobSpec
    o_decide: float
    int_off: float
    internal: JobSpec | None
    chain: dict | None  # to_web, ext_off, ext_tail
    ext: JobSpec | None
    o_ready: float
    gen: float
    measured_e2e: float
    t_start: float = 0.0  # 측정 admission 시각 (초기 c 개 요청의 동시 시작 순서 재현용)


def occ(j: dict) -> float:
    return max(0.0, (j["t_end"] or 0.0) - (j["t_start"] or 0.0)) if j.get("t_start") else 0.0


def job_spec(js: list[dict], kind: str, ext_pair_med: float | None = None) -> JobSpec | None:
    js = [j for j in js if (j.get("n_pairs") or 0) > 0]
    if not js:
        return None
    n = sum(j["n_pairs"] for j in js)
    ran = [j for j in js if j.get("t_start") is not None and j.get("status") == "done"]
    if len(ran) == len(js):
        o = sum(occ(j) for j in js)
        memo_only = all((j.get("n_forward") or 0) == 0 for j in js)
        return JobSpec(kind, n, o / n, o, memo_only)
    if ext_pair_med is None:
        return None
    return JobSpec(kind, n, ext_pair_med, ext_pair_med * n, False, estimated=True)


def switch_gap(jobs: list[dict]) -> float:
    ran = sorted(
        # memo bypass job 은 caller thread 에서 끝나 worker 순서에 없다
        (j for j in jobs if j.get("t_start") is not None and not j.get("bypassed")),
        key=lambda j: j["t_start"],
    )
    gaps = []
    for a, b in itertools.pairwise(ran):
        if b["t_submit"] <= a["t_end"]:  # b 가 a 끝날 때 이미 대기 중
            gaps.append(max(0.0, b["t_start"] - a["t_end"]))
    return pct(gaps, 0.5) or 0.0


def build_specs(cell: dict, mode: str) -> tuple[list[ReqSpec], dict]:
    rows = sorted((r for r in cell["rows"] if not r.get("error")), key=lambda r: r["t_start"])
    jobs = {j["job_id"]: j for j in cell["jobs"]}
    chains = {c["request_id"]: c for c in cell["chains"]}
    ext_pp = [
        occ(j) / j["n_pairs"]
        for j in cell["jobs"]
        if j["kind"] == "external_refine" and j.get("status") == "done" and j.get("n_pairs")
    ]
    ext_med = pct(ext_pp, 0.5)
    info = {
        "n_ext_estimated": 0,
        "n_correct_ext_unknown": 0,
        "switch_gap_s": switch_gap(cell["jobs"]),
    }
    specs = []
    for k, r in enumerate(rows):
        a, dec, t0 = r["action"], r["decided_at"], r["t_start"]
        g = jobs[r["grading_job"]]
        gspec = job_spec([g], "grading")
        ij = [jobs[i] for i in r.get("internal_refine_jobs") or [] if i in jobs]
        ispec = job_spec(ij, "internal_refine")
        int_end = max((j["t_end"] for j in ij), default=None)
        int_off = (min(j["t_submit"] for j in ij) - dec) if ij else 0.0
        if int_end is None:
            int_end = dec + int_off
        ch = chains.get(r["request_id"])
        cspec = espec = None
        ext_end = None
        if ch is not None:
            st = ch.get("steps") or {}
            rw = st.get("rewrite") or {}
            ws = st.get("web_search") or {}
            er = st.get("external_refine") or {}
            ref0 = t0 if ch.get("speculative") else dec
            web_lat = (ch.get("web") or {}).get("latency")
            web = web_lat if web_lat is not None else ws.get("wall", 0.0)
            ejs = [jobs[i] for i in ch.get("external_refine_jobs") or [] if i in jobs]
            espec = job_spec(ejs, "external_refine", ext_med)
            if espec is not None and espec.estimated:
                info["n_ext_estimated"] += 1
            ext_off = ext_tail = 0.0
            if "t_start" in er and "t_end" in ws:
                gate_ref = max(ws["t_end"], dec) if mode == "Cbn" else ws["t_end"]
                ext_off = max(0.0, er["t_start"] - gate_ref)
                if ejs:
                    ext_off = max(0.0, min(j["t_submit"] for j in ejs) - gate_ref)
                    if all(j.get("t_end") is not None for j in ejs) and "t_end" in er:
                        ext_tail = max(0.0, er["t_end"] - max(j["t_end"] for j in ejs))
                ext_end = er.get("t_end")
            elif a == "correct" and mode == "C":
                info["n_correct_ext_unknown"] += 1
            rw_off = max(0.0, rw.get("t_start", ref0) - ref0)
            if ws.get("status") not in (None, "cancelled") and "t_end" in ws:
                to_web = ws["t_end"] - ref0  # 측정 chain 시작 -> web 끝 (thread·호출 간격 포함)
            else:  # 취소된 web: 기록 지연으로 끝까지 (C Correct 에서 판정이 늦었을 때만 쓰임)
                gap = max(0.0, ws.get("t_start", rw.get("t_end", 0.0)) - rw.get("t_end", 0.0))
                to_web = rw_off + rw.get("wall", 0.0) + gap + web
            cspec = {
                "to_web": max(0.0, to_web),
                "ext_off": ext_off,
                "ext_tail": ext_tail,
            }
        pre = r.get("generation_precondition") or {}
        gs = pre["t_generation_start"]
        deps = []
        if a != "incorrect":
            deps.append(int_end)
        if a != "correct":
            deps.append(ext_end if ext_end is not None else gs)
        specs.append(
            ReqSpec(
                r["request_id"],
                r["index"],
                a,
                k,
                o_admit=max(0.0, g["t_submit"] - t0),
                grading=gspec,
                o_decide=max(0.0, dec - g["t_end"]),
                int_off=max(0.0, int_off),
                internal=ispec if a != "incorrect" else None,
                chain=cspec,
                ext=espec,
                o_ready=max(0.0, gs - max(deps)) if deps else 0.0,
                gen=r["t_end"] - gs,
                measured_e2e=r["e2e_latency"],
                t_start=t0,
            )
        )
    return specs, info


# ---------------------------------------------------------------- simulator
@dataclass(eq=False)
class SimJob:
    req: ReqState
    spec: JobSpec
    seq: int
    t_submit: float
    enq: float
    done_pairs: int = 0
    pairs_since_pick: int = 0
    t_start: float | None = None
    t_end: float | None = None
    cancelled: bool = False
    bypassed: bool = False
    wasted_s: float = 0.0
    service_s: float = 0.0

    @property
    def remaining(self) -> float:
        return (self.spec.n_pairs - self.done_pairs) * self.spec.per_pair


@dataclass(eq=False)
class ReqState:
    spec: ReqSpec
    t_admit: float
    decided: bool = False
    int_done: float | None = None
    ext_done: float | None = None
    web_done: float | None = None
    chain_cancelled: bool = False
    ext_job: SimJob | None = None
    t_end: float | None = None
    t_grade_submit: float | None = None
    t_decide: float | None = None
    t_gen_start: float | None = None
    jobs: list = field(default_factory=list)

    @property
    def need_int(self) -> bool:
        return self.spec.action != "incorrect"

    @property
    def need_ext(self) -> bool:
        return self.spec.action != "correct"


class Sim:
    def __init__(self, specs, mode, c, policy, bypass, switch_s, ac_mult=10.0):
        self.specs, self.mode, self.c = specs, mode, c
        self.policy, self.bypass, self.switch_s = policy, bypass, switch_s
        self.ev: list = []
        self.seq = itertools.count()
        self.now = 0.0
        self.queue: list[SimJob] = []
        self.running: SimJob | None = None
        self.next_req = 0
        self.done: list[ReqState] = []
        self.all_jobs: list[SimJob] = []
        self.busy = 0.0
        self.n_preempt = 0
        q = parse_policy(policy)
        self.legacy, self.fam, self.param = q["legacy"], q["fam"], q["param"]
        self.est, self.ac = q["est"], q["ac"]
        self.chunk = (
            int(policy[5:])
            if self.legacy and policy.startswith("chunk")
            else (int(policy[2:]) if self.legacy and policy.startswith("da") else 0)
        )
        self.quantum = ac_mult * switch_s
        # Runtime 추정용 온라인 통계 (끝난 job / 판정만 사용)
        self.pp = defaultdict(lambda: [0.0, 0])  # kind -> [pair 시간 합, pair 수]
        self.svc = defaultdict(lambda: [0.0, 0])  # kind -> [job 당 T5 시간 합 (bypass=0), n]
        self.qsvc = [0.0, 0]  # queue 를 거친 job 의 T5 시간
        self.n_dec = self.n_need_int = self.n_need_ext = 0
        # Oracle cap 용: trace 의 queue job 평균 T5 시간
        qs = [
            js.cpu_s
            for s in specs
            for js in (s.grading, s.internal, s.ext if s.action != "correct" else None)
            if js is not None and not (bypass and js.memo_only)
        ]
        self.oracle_qmean = sum(qs) / len(qs) if qs else 0.0

    def at(self, t, fn, *args):
        heapq.heappush(self.ev, (t, next(self.seq), fn, args))

    def run(self) -> dict:
        for k in range(min(self.c, len(self.specs))):  # 초기 c 개: 측정 시작 시각
            self.at(max(0.0, self.specs[k].t_start), self.admit, self.specs[k].t_start)
        while self.ev:
            t, _, fn, args = heapq.heappop(self.ev)
            self.now = t
            fn(*args)
        return self.result()

    # ---------------------------------------------------- request DAG
    def admit(self, t):
        if self.next_req >= len(self.specs):
            return
        sp = self.specs[self.next_req]
        self.next_req += 1
        rs = ReqState(sp, t)
        self.at(t + sp.o_admit, self.submit, rs, sp.grading, self.graded)
        if self.mode in ("C", "Cbn") and sp.chain is not None:
            self.at(t + sp.chain["to_web"], self.web_end, rs)

    def graded(self, rs: ReqState):
        self.at(self.now + rs.spec.o_decide, self.decide, rs)

    def decide(self, rs: ReqState):
        rs.decided = True
        rs.t_decide = self.now
        sp = rs.spec
        self.n_dec += 1
        self.n_need_int += rs.need_int
        self.n_need_ext += rs.need_ext
        if not rs.need_ext:
            rs.chain_cancelled = True
            j = rs.ext_job
            if j is not None and j.t_end is None:
                if j in self.queue:
                    self.queue.remove(j)
                    j.cancelled, j.t_end = True, self.now
                else:
                    j.cancelled = True  # 실행 중: 현재 pair 끝에서 정지
        if rs.need_int:
            if sp.internal is None:
                rs.int_done = self.now + sp.int_off
            else:
                self.at(self.now + sp.int_off, self.submit, rs, sp.internal, self.int_end)
        if rs.need_ext:
            if self.mode == "B":
                ch = sp.chain
                self.at(self.now + ch["to_web"], self.web_end, rs)
            elif self.mode == "Cbn" and rs.web_done is not None:
                self.release_ext(rs, max(rs.web_done, self.now))
        self.check_ready(rs)

    def web_end(self, rs: ReqState):
        rs.web_done = self.now
        if rs.chain_cancelled:
            return
        if self.mode == "Cbn" and not rs.decided:
            return  # gate: 판정 후 decide() 에서 release
        self.release_ext(rs, self.now)

    def release_ext(self, rs: ReqState, t: float):
        ch = rs.spec.chain
        if rs.spec.ext is None:  # 문단 없음 (snippet) 또는 C Correct 의 미상 external
            if rs.need_ext:
                self.at(t + ch["ext_off"], self.ext_end_nojob, rs)
            return
        self.at(t + ch["ext_off"], self.submit, rs, rs.spec.ext, self.ext_end)

    def ext_end_nojob(self, rs):
        rs.ext_done = self.now
        self.check_ready(rs)

    def int_end(self, rs: ReqState, job: SimJob):
        rs.int_done = self.now
        self.check_ready(rs)

    def ext_end(self, rs: ReqState, job: SimJob):
        if job.cancelled or not rs.need_ext:
            return
        rs.ext_done = self.now + rs.spec.chain["ext_tail"]
        self.at(rs.ext_done, self.check_ready, rs)

    def check_ready(self, rs: ReqState):
        if rs.t_end is not None or not rs.decided:
            return
        ends = []
        if rs.need_int:
            if rs.int_done is None:
                return
            ends.append(rs.int_done)
        if rs.need_ext:
            if rs.ext_done is None:
                return
            ends.append(rs.ext_done)
        t_ready = max([self.now, *ends])
        rs.t_gen_start = t_ready + rs.spec.o_ready
        rs.t_end = rs.t_gen_start + rs.spec.gen
        self.at(rs.t_end, self.finish, rs)

    def finish(self, rs: ReqState):
        self.done.append(rs)
        self.admit(self.now)

    # ---------------------------------------------------- T5 server
    def submit(self, rs: ReqState, spec: JobSpec, cb):
        if spec.kind == "external_refine" and rs.chain_cancelled:
            return
        j = SimJob(rs, spec, next(self.seq), self.now, self.now)
        j.cb = cb
        rs.jobs.append(j)
        self.all_jobs.append(j)
        if spec.kind == "external_refine":
            rs.ext_job = j
        if spec.kind == "grading":
            j.cb = lambda rs_, job: cb(rs_)
            rs.t_grade_submit = self.now
        if self.bypass and spec.memo_only:
            j.t_start = self.now
            j.bypassed = True
            self.at(self.now + spec.cpu_s, self.bypass_done, j)
            return
        self.queue.append(j)
        if self.running is None:
            self.pick()

    def bypass_done(self, j: SimJob):
        j.t_end = self.now
        j.service_s = j.spec.cpu_s
        self.svc[j.spec.kind][1] += 1  # T5 시간 0 으로 기록 (기대 작업량에 반영)
        j.cb(j.req, j)

    # ---------------------------------------------------- estimators
    def pp_est(self, kind: str) -> float:
        s, n = self.pp[kind]
        if n:
            return s / n
        tot = [v for v in self.pp.values() if v[1]]
        if tot:
            return sum(v[0] for v in tot) / sum(v[1] for v in tot)
        return 1.0  # 아직 관측 없음 -> pair 수 순서와 같음

    def rem_est(self, j: SimJob) -> float:
        left = j.spec.n_pairs - j.done_pairs
        if self.fam == "pair":
            return float(left)
        if self.est == "o":
            return left * j.spec.per_pair
        return left * self.pp_est(j.spec.kind)

    def wait_of(self, j: SimJob) -> float:
        return max(0.0, self.now - j.t_submit - j.service_s)

    def mean_svc(self, kind: str) -> float:
        s, n = self.svc[kind]
        return s / n if n else 0.0

    def cost_o(self, js: JobSpec | None) -> float:
        if js is None or (self.bypass and js.memo_only):
            return 0.0
        return js.cpu_s

    def req_rem(self, rs: ReqState) -> float:
        cur = sum(
            self.rem_est(x)
            for x in rs.jobs
            if x.t_end is None and not x.cancelled and not x.bypassed
        )
        kinds = {x.spec.kind for x in rs.jobs}
        sp = rs.spec
        fut = 0.0
        if self.est == "o":
            if "grading" not in kinds:
                fut += self.cost_o(sp.grading)
            if rs.need_int and "internal_refine" not in kinds:
                fut += self.cost_o(sp.internal)
            if rs.need_ext and "external_refine" not in kinds:
                fut += self.cost_o(sp.ext)
            return cur + fut
        if "grading" not in kinds:
            fut += self.mean_svc("grading")
        mi, me = self.mean_svc("internal_refine"), self.mean_svc("external_refine")
        if rs.decided:
            if rs.need_int and "internal_refine" not in kinds:
                fut += mi
            if rs.need_ext and "external_refine" not in kinds:
                fut += me
        else:  # 분기 미정: 지금까지 판정 분포로 기대값
            n = self.n_dec
            p_int = self.n_need_int / n if n else 0.5
            p_ext = self.n_need_ext / n if n else 0.5
            fut += p_int * mi
            if "external_refine" not in kinds:
                fut += p_ext * me
        return cur + fut

    def key(self, j: SimJob):
        if not self.legacy:
            return self.key_new(j)
        p, k = self.policy, j.spec.kind
        if p == "internal_first":
            return (k != "internal_refine", j.enq, j.seq)
        if p == "grading_first":
            return (k != "grading", j.enq, j.seq)
        if p in ("sjf", "srpt"):
            return (j.remaining, j.enq, j.seq)
        if p.startswith("da"):
            rs = j.req
            if k == "grading":
                cls = 1
            elif k == "external_refine" and not rs.decided:
                cls = 3
            elif k == "internal_refine":
                cls = 0 if (not rs.need_ext or rs.ext_done is not None) else 2
            else:
                cls = 0 if (not rs.need_int or rs.int_done is not None) else 2
            return (cls, j.enq, j.seq)
        return (j.enq, j.seq)

    def key_new(self, j: SimJob):
        f, a = self.fam, self.param
        if f in ("pair", "sjf"):
            return (0, self.rem_est(j), j.enq, j.seq)
        if f == "age":
            return (0, self.rem_est(j) - a * self.wait_of(j), j.enq, j.seq)
        if f == "hrrn":
            r = max(self.rem_est(j), 1e-9)
            return (0, -(self.wait_of(j) + r) / r, j.enq, j.seq)
        if f == "cap":
            if self.est == "o":
                mq = self.oracle_qmean
            else:
                mq = self.qsvc[0] / self.qsvc[1] if self.qsvc[1] else float("inf")
            if self.wait_of(j) >= a * mq:
                return (0, j.t_submit, j.seq, 0)
            return (1, self.rem_est(j), j.enq, j.seq)
        if f == "dag":
            rs = j.req
            spec_ext = j.spec.kind == "external_refine" and not rs.decided
            return (
                int(spec_ext),
                self.req_rem(rs) - a * (self.now - rs.t_admit),
                j.enq,
                j.seq,
            )
        raise ValueError(self.policy)

    def better(self, kb, kj) -> bool:
        """+ac 선점 조건. 시간 단위 key 는 quantum 이상 차이날 때만 (aging key 흔들림에 의한
        thrash 방지 hysteresis)."""
        if kb[0] != kj[0]:
            return kb[0] < kj[0]
        margin = 0.0 if self.fam in ("pair", "hrrn") else self.quantum
        return kb[1] < kj[1] - margin

    def pick(self):
        if not self.queue:
            self.running = None
            return
        j = min(self.queue, key=self.key)
        self.queue.remove(j)
        self.running = j
        j.pairs_since_pick = 0
        if j.t_start is None:
            j.t_start = self.now
        self.busy += self.switch_s
        self.at(self.now + self.switch_s + j.spec.per_pair, self.pair_end, j)

    def pair_end(self, j: SimJob):
        j.done_pairs += 1
        j.pairs_since_pick += 1
        j.service_s += j.spec.per_pair
        self.busy += j.spec.per_pair
        if j.cancelled:
            j.wasted_s = j.service_s
            j.t_end = self.now
            return self.pick()
        if j.done_pairs >= j.spec.n_pairs:
            j.t_end = self.now
            self.running = None
            self.pp[j.spec.kind][0] += j.service_s
            self.pp[j.spec.kind][1] += j.spec.n_pairs
            self.svc[j.spec.kind][0] += j.service_s
            self.svc[j.spec.kind][1] += 1
            self.qsvc[0] += j.service_s
            self.qsvc[1] += 1
            j.cb(j.req, j)
            return self.pick() if self.running is None else None
        if self.ac and self.queue and j.pairs_since_pick * j.spec.per_pair >= self.quantum:
            best = min(self.queue, key=self.key)
            if self.better(self.key(best), self.key(j)):
                self.n_preempt += 1
                self.queue.append(j)
                return self.pick()
        yield_now = self.policy == "srpt" or (
            self.chunk and j.spec.kind == "external_refine" and j.pairs_since_pick >= self.chunk
        )
        if yield_now:
            if self.policy != "srpt":
                j.enq = self.now  # queue 끝으로 재진입
            self.queue.append(j)
            return self.pick()
        self.at(self.now + j.spec.per_pair, self.pair_end, j)

    # ---------------------------------------------------- result
    def result(self) -> dict:
        if len(self.done) != len(self.specs):
            raise RuntimeError(f"sim 미완료 {len(self.done)}/{len(self.specs)} ({self.policy})")
        per = {}
        for rs in self.done:
            sp = rs.spec
            wait = {
                j.spec.kind: (j.t_end - j.t_submit - j.service_s)
                for j in rs.jobs
                if j.t_end is not None and not j.cancelled
            }
            per[sp.index] = {
                "action": sp.action,
                "e2e": rs.t_end - rs.t_admit,
                "measured_e2e": sp.measured_e2e,
                # quick_report.components 와 같은 정의: grading = 판정 - grading submit,
                # wait_correction = generation 시작 - 판정
                "grading_wall": rs.t_decide - rs.t_grade_submit,
                "wait_correction": rs.t_gen_start - rs.t_decide,
                **{f"wait_{k}": v for k, v in wait.items()},
            }
        makespan = max(rs.t_end for rs in self.done)
        js = [j for j in self.all_jobs if j.t_end is not None]
        return {
            "per": per,
            "makespan": makespan,
            "t5_busy": self.busy,
            "wasted_t5_s": sum(j.wasted_s for j in js if j.cancelled),
            "n_cancel_running": sum(1 for j in js if j.cancelled and j.wasted_s > 0),
            "n_preempt": self.n_preempt,
            "job_wait_max": {
                k: max(
                    (
                        j.t_end - j.t_submit - j.service_s
                        for j in js
                        if j.spec.kind == k and not j.cancelled
                    ),
                    default=None,
                )
                for k in ("grading", "internal_refine", "external_refine")
            },
        }


# ---------------------------------------------------------------- metrics
def metrics(res: dict, c: int) -> dict:
    per = res["per"]
    e = [v["e2e"] for v in per.values()]
    out = {
        "mean": mean(e),
        "p50": pct(e, 0.5),
        "p95": pct(e, 0.95),
        "p99": pct(e, 0.99),
        "max": max(e),
        "throughput": len(e) / res["makespan"],
        "makespan": res["makespan"],
        "wasted_t5_s": res["wasted_t5_s"],
        "n_cancel_running": res["n_cancel_running"],
        "n_preempt": res.get("n_preempt", 0),
        "job_wait_max": res["job_wait_max"],
    }
    for a in ACTS:
        xs = [v["e2e"] for v in per.values() if v["action"] == a]
        out[f"mean_{a}"] = mean(xs)
        out[f"max_{a}"] = max(xs) if xs else None
    return out


def paired_vs(res: dict, base: dict) -> dict:
    common = sorted(set(res["per"]) & set(base["per"]))
    d = [res["per"][i]["e2e"] - base["per"][i]["e2e"] for i in common]
    rel = [
        res["per"][i]["e2e"] / base["per"][i]["e2e"] - 1 for i in common if base["per"][i]["e2e"]
    ]
    return {
        "n": len(d),
        "mean_diff": mean(d),
        "ci95": boot_ci(d),
        "n_worse_10pct": sum(x > 0.10 for x in rel),
        "n_worse_60s": sum(x > 60 for x in d),
        "max_increase_s": max(d) if d else None,
        "by_action": {
            a: mean([dd for i, dd in zip(common, d, strict=True) if base["per"][i]["action"] == a])
            for a in ACTS
        },
        "by_action_max_increase": {
            a: max(
                (dd for i, dd in zip(common, d, strict=True) if base["per"][i]["action"] == a),
                default=None,
            )
            for a in ACTS
        },
    }


def worst_requests(res: dict, base: dict, k: int) -> list[dict]:
    rows = []
    for i, r in res["per"].items():
        if i not in base["per"]:
            continue
        b = base["per"][i]["e2e"]
        rows.append(
            {
                "index": i,
                "action": r["action"],
                "base_e2e": b,
                "sim_e2e": r["e2e"],
                "increase_s": r["e2e"] - b,
                **{kk: vv for kk, vv in r.items() if kk.startswith("wait_")},
            }
        )
    return sorted(rows, key=lambda x: -x["increase_s"])[:k]


def measured_result(specs: list[ReqSpec], cell: dict) -> dict:
    """측정 trace 자체를 sim 결과 형식으로 (B 실측 기준선)."""
    return {
        "per": {
            s.index: {"action": s.action, "e2e": s.measured_e2e, "measured_e2e": s.measured_e2e}
            for s in specs
        },
        "makespan": cell["summary"]["makespan_s"],
        "t5_busy": None,
        "wasted_t5_s": 0.0,
        "n_cancel_running": 0,
        "n_preempt": 0,
        "job_wait_max": dict.fromkeys(("grading", "internal_refine", "external_refine")),
    }


# 목표 판정 기준 (결과를 보기 전에 고정, 32문항에 맞춰 조정하지 않음)
GOAL_BRANCH_TOL = 0.05  # 분기별 평균이 B 실측 대비 5% 넘게 나빠지면 실패
GOAL_THR_TOL = 0.98  # throughput 이 B+FIFO+bypass 의 98% 미만이면 실패


def goals(v: dict, meas: dict, fb: dict) -> dict:
    return {
        "G1_mean": v["mean"] < fb["mean"],
        "G2_p95": v["p95"] <= meas["p95"],
        "G3_branch": all(
            v[f"mean_{a}"] is None
            or meas[f"mean_{a}"] is None
            or v[f"mean_{a}"] <= meas[f"mean_{a}"] * (1 + GOAL_BRANCH_TOL)
            for a in ACTS
        ),
        "G4_thr": v["throughput"] >= fb["throughput"] * GOAL_THR_TOL,
    }


def permute_specs(specs: list[ReqSpec], rng: random.Random) -> list[ReqSpec]:
    """admission 순서만 섞음. 초기 c 개의 시작 시각은 위치별 측정값을 그대로 쓴다."""
    order = specs[:]
    rng.shuffle(order)
    t0 = [s.t_start for s in specs]
    return [replace(s, order=k, t_start=t0[k]) for k, s in enumerate(order)]


def perm_study(specs, c, pols, sw, n_perm, seed, ac_mult) -> dict:
    """B mode, 순서 무작위화 n_perm 번. 기준: 같은 순열의 B/fifo (bypass 없음, 실측 대용) 와
    B/fifo+bypass, B/sjf+bypass."""
    rng = random.Random(seed)
    acc: dict = defaultdict(list)
    for _ in range(n_perm):
        ps = permute_specs(specs, rng)
        r = {"fifo": metrics(Sim(ps, "B", c, "fifo", False, sw, ac_mult).run(), c)}
        for p in ("fifo", "sjf", *pols):
            r[p + "+bypass"] = metrics(Sim(ps, "B", c, p, True, sw, ac_mult).run(), c)
        b0, fb, sb = r["fifo"], r["fifo+bypass"], r["sjf+bypass"]
        for k, v in r.items():
            g = goals(v, b0, fb)
            acc[k].append(
                {
                    "mean_vs_fb": v["mean"] / fb["mean"] - 1,
                    "mean_vs_sb": v["mean"] / sb["mean"] - 1,
                    "p95_vs_b0": v["p95"] / b0["p95"] - 1,
                    "p95_vs_fb": v["p95"] / fb["p95"] - 1,
                    "thr_vs_fb": v["throughput"] / fb["throughput"] - 1,
                    "worst_branch_vs_b0": max(
                        v[f"mean_{a}"] / b0[f"mean_{a}"] - 1
                        for a in ACTS
                        if v[f"mean_{a}"] is not None and b0[f"mean_{a}"]
                    ),
                    "all_goals": all(g.values()),
                }
            )
    out = {}
    for k, xs in acc.items():
        d = {"n": len(xs), "pass_rate": sum(x["all_goals"] for x in xs) / len(xs)}
        for m in (
            "mean_vs_fb",
            "mean_vs_sb",
            "p95_vs_b0",
            "p95_vs_fb",
            "thr_vs_fb",
            "worst_branch_vs_b0",
        ):
            ys = [x[m] for x in xs]
            d[m] = {"p10": pct(ys, 0.1), "p50": pct(ys, 0.5), "p90": pct(ys, 0.9)}
        d["win_mean_vs_fb"] = sum(x["mean_vs_fb"] < 0 for x in xs) / len(xs)
        d["p95_not_worse_vs_b0"] = sum(x["p95_vs_b0"] <= 0 for x in xs) / len(xs)
        out[k] = d
    return out


def validation(specs: list[ReqSpec], res: dict, cell: dict) -> dict:
    per = res["per"]
    err = [per[s.index]["e2e"] - s.measured_e2e for s in specs]
    m = cell["summary"]
    me = [s.measured_e2e for s in specs]
    out = {
        "measured_mean": mean(me),
        "sim_mean": mean([per[s.index]["e2e"] for s in specs]),
        "measured_p95": pct(me, 0.95),
        "sim_p95": pct([per[s.index]["e2e"] for s in specs], 0.95),
        "measured_makespan": m["makespan_s"],
        "sim_makespan": res["makespan"],
        "per_request_mae_s": mean([abs(x) for x in err]),
        "per_request_max_abs_err_s": max(abs(x) for x in err),
    }
    for a in ACTS:
        out[f"measured_{a}"] = mean([s.measured_e2e for s in specs if s.action == a])
        out[f"sim_{a}"] = mean([per[s.index]["e2e"] for s in specs if s.action == a])
    out["rel_err_mean"] = out["sim_mean"] / out["measured_mean"] - 1
    return out


def memo_census(cell: dict) -> dict:
    act = {r["request_id"]: r["action"] for r in cell["rows"] if not r.get("error")}
    out: dict = {}
    for j in cell["jobs"]:
        if j["kind"] not in ("internal_refine", "grading") or j.get("status") != "done":
            continue
        k = (j["kind"], act.get(j["request_id"]))
        d = out.setdefault(f"{k[0]}/{k[1]}", {"n": 0, "memo_only": 0, "pairs": 0, "hits": 0})
        d["n"] += 1
        d["memo_only"] += (j.get("n_forward") or 0) == 0
        d["pairs"] += j.get("n_pairs") or 0
        d["hits"] += j.get("n_memo_hits") or 0
    return out


# ---------------------------------------------------------------- render
def f(x, nd=1):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def render(name: str, data: dict) -> str:
    L = [
        f"# T5 정책 시뮬레이션 {name}",
        "",
        "**시뮬레이션 결과 (측정 아님)**. 측정값은 '검증' 표의 measured 열만. 모든 시간은 그 조건 "
        "자신의 trace 에서 가져왔고 순서 변화에 따른 GPU 경합 변화는 반영하지 않음.",
        "",
    ]
    for ck, cd in data["cells"].items():
        L += [
            f"## {ck}",
            "",
            "### 검증: 측정 FIFO vs 시뮬레이션 FIFO",
            "",
            "| mode | mean 측정 | mean sim | P95 측정 | P95 sim | makespan 측정 | makespan sim | "
            "요청별 MAE | 최대 오차 | correct 측정/sim | ambiguous 측정/sim | incorrect 측정/sim |",
            "|" + "---|" * 12,
        ]
        for m, v in cd["validation"].items():
            L.append(
                f"| {m} | {f(v['measured_mean'])} | {f(v['sim_mean'])} | {f(v['measured_p95'])} | "
                f"{f(v['sim_p95'])} | {f(v['measured_makespan'])} | {f(v['sim_makespan'])} | "
                f"{f(v['per_request_mae_s'])} | {f(v['per_request_max_abs_err_s'])} | "
                + " | ".join(f"{f(v['measured_' + a])}/{f(v['sim_' + a])}" for a in ACTS)
                + " |"
            )
        L += [
            "",
            "spec 정보 (추정 포함 개수): " + json.dumps(cd["spec_info"], ensure_ascii=False),
            "",
            "memo-only 비율 (측정): " + json.dumps(cd["memo_census"], ensure_ascii=False),
            "",
            "### 정책 비교 (시뮬레이션)",
            "",
            "기준: `B/fifo+bypass` (memo-only 우회만 적용한 B) 대비 같은 질문 짝 차이.",
            "",
            "| mode/정책 | mean | P95 | max | thr | correct | ambiguous | incorrect | "
            "vs B+bypass 평균 차 [95% CI] | 10%+ 악화 | 60s+ 악화 | 최대 증가 | ext 최대 대기 | "
            "낭비 T5 s |",
            "|" + "---|" * 14,
        ]
        for key, v in cd["policies"].items():
            if (
                key == "B/measured"
                or not parse_policy(key.split("/", 1)[1].removesuffix("+bypass"))["legacy"]
            ):
                continue
            p = v["vs_B_bypass"]
            ci = p["ci95"]
            L.append(
                f"| {key} | {f(v['mean'])} | {f(v['p95'])} | {f(v['max'])} | "
                f"{f(v['throughput'], 4)} | {f(v['mean_correct'])} | {f(v['mean_ambiguous'])} | "
                f"{f(v['mean_incorrect'])} | {f(p['mean_diff'])} "
                f"[{f(ci[0]) if ci else '-'}, {f(ci[1]) if ci else '-'}] | {p['n_worse_10pct']} | "
                f"{p['n_worse_60s']} | {f(p['max_increase_s'])} | "
                f"{f(v['job_wait_max']['external_refine'])} | {f(v['wasted_t5_s'])} |"
            )
        L.append("")
        L += render_extended(cd, data)
    return "\n".join(L)


def _pc(x):
    return "-" if x is None else f"{100 * x:+.1f}%"


def _rel(a, b):
    return None if a is None or not b else a / b - 1


def render_extended(cd: dict, data: dict) -> list[str]:
    P = cd["policies"]
    need = ("B/measured", "B/fifo+bypass", "B/sjf+bypass")
    if not all(k in P for k in need):
        return []
    meas, fb, sb = (P[k] for k in need)
    L = [
        "## 확장 정책 비교 (B mode, memo bypass 공통) — 시뮬레이션",
        "",
        "기준선 3개: **B 실측** (trace 측정값), **B+FIFO+bypass**, **B+SJF+bypass** "
        "(SJF 는 Oracle).",
        "정보: Oracle = 실제 pair 시간·미래 작업을 앎 (상한 참고용, 구현 불가) / "
        "Runtime = submit 시 "
        "pair 수 + 끝난 job 에서 배운 평균만 사용.",
        f"목표 판정 (사전 고정): G1 mean < FIFO+bp, G2 P95 ≤ B 실측, G3 모든 분기 평균 ≤ B 실측 × "
        f"{1 + GOAL_BRANCH_TOL:.2f}, G4 thr ≥ FIFO+bp × {GOAL_THR_TOL:.2f}. "
        f"+ac quantum = {data['ac_mult']:g} × switch 비용.",
        "",
        "| 정책 | 정보 | mean | P50 | P95 | max | thr | correct | ambiguous | incorrect | "
        "Δmean vs 실측 | ΔP95 vs 실측 | Δmean vs FIFO+bp | Δmean vs SJF+bp | ΔP95 vs SJF+bp | "
        "10%+ 악화 (vs 실측) | 최대 증가 s (vs 실측) | 분기별 최대 증가 s c/a/i | 선점 | G1-4 |",
        "|" + "---|" * 20,
    ]
    order = ["B/measured", "B/fifo", "B/fifo+bypass", "B/sjf+bypass", "B/srpt+bypass"]
    rest = [k for k in P if k.startswith("B/") and k not in order]
    new = [k for k in rest if not parse_policy(k[2:].removesuffix("+bypass"))["legacy"]]
    new.sort(key=lambda k: (P[k]["info"] != "Runtime", k))
    for key in [k for k in order if k in P] + new:
        v = P[key]
        vm = v["vs_B_measured"]
        g = v.get("goals") or {}
        gs = "".join("✓" if g.get(x) else "✗" for x in ("G1_mean", "G2_p95", "G3_branch", "G4_thr"))
        bam = vm["by_action_max_increase"]
        L.append(
            f"| {key[2:]} | {v['info']} | {f(v['mean'])} | {f(v['p50'])} | {f(v['p95'])} | "
            f"{f(v['max'])} | {f(v['throughput'], 4)} | {f(v['mean_correct'])} | "
            f"{f(v['mean_ambiguous'])} | {f(v['mean_incorrect'])} | "
            f"{_pc(_rel(v['mean'], meas['mean']))} | {_pc(_rel(v['p95'], meas['p95']))} | "
            f"{_pc(_rel(v['mean'], fb['mean']))} | {_pc(_rel(v['mean'], sb['mean']))} | "
            f"{_pc(_rel(v['p95'], sb['p95']))} | {vm['n_worse_10pct']} | "
            f"{f(vm['max_increase_s'])} | {'/'.join(f(bam[a]) for a in ACTS)} | "
            f"{v['n_preempt']} | {gs} |"
        )
    L.append("")
    if cd.get("sjf_worst"):
        L += [
            "### B+SJF+bypass 에서 가장 많이 늦어진 요청 (vs B 실측)",
            "",
            "| index | 분기 | 실측 E2E | sim E2E | 증가 s | grading 대기 | internal 대기 | "
            "external 대기 |",
            "|" + "---|" * 8,
        ]
        for r in cd["sjf_worst"]:
            L.append(
                f"| {r['index']} | {r['action']} | {f(r['base_e2e'])} | {f(r['sim_e2e'])} | "
                f"{f(r['increase_s'])} | {f(r.get('wait_grading'))} | "
                f"{f(r.get('wait_internal_refine'))} | {f(r.get('wait_external_refine'))} |"
            )
        L.append("")
    pm = cd.get("perm")
    if pm:
        n = next(iter(pm.values()))["n"]
        L += [
            f"### 견고성: admission 순서 무작위 {n}회 (B, 시뮬레이션)",
            "",
            "실측은 순서가 하나뿐이라, 순열마다 **sim B/fifo (bypass 없음)** 를 "
            "실측 대용 기준으로 쓴다 "
            "(위 검증 표의 FIFO 재현 오차 참고). 값은 순열 분포의 p50 [p10, p90].",
            "",
            "| 정책 | 정보 | Δmean vs FIFO+bp | Δmean vs SJF+bp | ΔP95 vs B(sim) | "
            "ΔP95 vs FIFO+bp | 최악 분기 Δ vs B(sim) | Δthr vs FIFO+bp | mean 개선 비율 | "
            "P95 비악화 비율 | G1-4 통과 비율 |",
            "|" + "---|" * 11,
        ]

        def q(d):
            return f"{_pc(d['p50'])} [{_pc(d['p10'])}, {_pc(d['p90'])}]"

        keys = ["fifo", "fifo+bypass", "sjf+bypass"] + sorted(
            (k for k in pm if k not in ("fifo", "fifo+bypass", "sjf+bypass")),
            key=lambda k: (info_class(k) != "Runtime", k),
        )
        for k in keys:
            d = pm[k]
            L.append(
                f"| {k} | {info_class(k)} | {q(d['mean_vs_fb'])} | {q(d['mean_vs_sb'])} | "
                f"{q(d['p95_vs_b0'])} | {q(d['p95_vs_fb'])} | {q(d['worst_branch_vs_b0'])} | "
                f"{q(d['thr_vs_fb'])} | {100 * d['win_mean_vs_fb']:.0f}% | "
                f"{100 * d['p95_not_worse_vs_b0']:.0f}% | {100 * d['pass_rate']:.0f}% |"
            )
        L.append("")
    L += [
        "> 32문항 탐색용. 파라미터 (a, m, b, quantum) 는 이 표로 고르지 않는다 — 후보는 파라미터 "
        "변화에 둔감한 family 로만 좁히고, 확정은 별도 split / 다른 concurrency trace 에서.",
        "",
    ]
    return L


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--policies", default=",".join(BASE_POLICIES))
    ap.add_argument(
        "--new-policies",
        default=",".join(NEW_POLICIES),
        help="확장 정책 (bypass 만 적용). 빈 문자열이면 생략",
    )
    ap.add_argument(
        "--switch-s", type=float, default=None, help="job 전환 비용 (기본: trace 측정 중앙값)"
    )
    ap.add_argument(
        "--ac-mult", type=float, default=10.0, help="+ac quantum = ac_mult * switch 비용"
    )
    ap.add_argument("--perms", type=int, default=50, help="admission 순서 무작위화 횟수 (B)")
    ap.add_argument("--perm-seed", type=int, default=0)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "c2_gating" / "analysis"))
    a = ap.parse_args(argv)
    cells = load_cells(a.runs)
    pols = a.policies.split(",")
    new_pols = [p for p in a.new_policies.split(",") if p]
    data: dict = {
        "runs": a.runs,
        "ac_mult": a.ac_mult,
        "goal_tolerances": {"branch": GOAL_BRANCH_TOL, "thr": GOAL_THR_TOL},
        "cells": {},
    }
    csv_rows = []
    for c in sorted({c for _, c in cells}):
        cd: dict = {"validation": {}, "spec_info": {}, "memo_census": {}, "policies": {}}
        raw = {}
        for m in ("B", "C", "Cbn"):
            cell = cells.get((m, c))
            if not cell:
                continue
            specs, info = build_specs(cell, m)
            sw = info["switch_gap_s"] if a.switch_s is None else a.switch_s
            cd["spec_info"][m] = info
            cd["memo_census"][m] = memo_census(cell)
            if m == "B":
                raw["B/measured"] = measured_result(specs, cell)
            for p in pols:
                for bp in (False, True):
                    key = f"{m}/{p}{'+bypass' if bp else ''}"
                    raw[key] = Sim(specs, m, c, p, bp, sw, a.ac_mult).run()
            for p in new_pols:
                raw[f"{m}/{p}+bypass"] = Sim(specs, m, c, p, True, sw, a.ac_mult).run()
            cd["validation"][m] = validation(specs, raw[f"{m}/fifo"], cell)
            if m == "B" and a.perms > 0 and "sjf" in pols and "fifo" in pols:
                cd["perm"] = perm_study(specs, c, new_pols, sw, a.perms, a.perm_seed, a.ac_mult)
        base = raw.get("B/fifo+bypass")
        bases = {
            "vs_B_measured": raw.get("B/measured"),
            "vs_B_sjf_bypass": raw.get("B/sjf+bypass"),
        }
        for key, res in raw.items():
            v = metrics(res, c)
            v["info"] = "Measured" if key == "B/measured" else info_class(key.split("/", 1)[1])
            v["vs_B_bypass"] = paired_vs(res, base) if base else None
            v["vs_B_fifo"] = paired_vs(res, raw["B/fifo"]) if "B/fifo" in raw else None
            for bk, b in bases.items():
                v[bk] = paired_vs(res, b) if b else None
            fifo_same = raw.get(key.split("/")[0] + "/fifo")
            v["vs_same_mode_fifo"] = paired_vs(res, fifo_same) if fifo_same else None
            cd["policies"][key] = v
            for i, r in res["per"].items():
                csv_rows.append({"concurrency": c, "sim": key, "index": i, **r})
        if "B/measured" in cd["policies"] and base:
            meas, fb = cd["policies"]["B/measured"], cd["policies"]["B/fifo+bypass"]
            for v in cd["policies"].values():
                v["goals"] = goals(v, meas, fb)
            if "B/sjf+bypass" in raw:
                cd["sjf_worst"] = worst_requests(raw["B/sjf+bypass"], raw["B/measured"], 8)
        data["cells"][f"c{c}"] = cd
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    (d / "sim.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    keys = sorted({k for r in csv_rows for k in r})
    with open(d / "requests_sim.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)
    text = render(a.name, data)
    (d / "sim_report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
