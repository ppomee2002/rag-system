"""T5Service queue 정책 (Runtime 추정만 사용): SJF / HRRN / DAG-aware.

정의는 CPU trace 시뮬레이터 `experiments/c2_gating/sim_sched.py` 의 Runtime 정책
(`sjf:r`, `hrrn:r`, `dag{alpha}:r`) 과 같다. 비선점 (job 단위), batching 은 T5Service 그대로.

  queue 에서 다음 job 을 고를 때 (worker 가 직전 job 을 끝낸 직후, service lock 안):
    sjf:r        key = (0, rem(j), t_submit, seq)                         작은 것 먼저
    hrrn:r       key = (0, -(wait(j) + rem(j)) / rem(j), t_submit, seq)    응답비 큰 것 먼저
    dag{a}:r     key = (spec_ext(j), req_rem(R) - a * (now - t_admit(R)), t_submit, seq)
  rem(j)       = 남은 pair 수 x pp(kind)
  pp(kind)     = 끝난 (done, queue 를 거친) job 의 점유 시간 합 / pair 수 합 (kind 별).
                 kind 관측이 없으면 모든 kind 합, 그것도 없으면 1.0 (= pair 수 순서)
  wait(j)      = now - t_submit (비선점이라 queue 에 있는 job 의 서비스 시간은 0)
  req_rem(R)   = R 의 끝나지 않은 job 의 rem 합 (bypass 제외)
                 + 아직 submit 안 된 kind 의 기대 작업:
                   grading 미submit -> svc(grading)
                   판정 뒤  : 필요 (need_int / need_ext) 하고 미submit 인 kind -> svc(kind)
                   판정 전  : p_int x svc(internal) + (external 미submit 이면) p_ext x svc(external)
                              p_int, p_ext = 지금까지 판정된 요청 비율 (판정 0 개면 0.5)
  svc(kind)    = 끝난 job 의 kind 별 평균 T5 점유 시간 (memo bypass job 은 0 으로 포함)
  spec_ext(j)  = 1 if external_refine 이고 그 요청이 아직 판정 전 (C 의 speculative) else 0
  t_admit(R)   = begin_request 시각 (요청 시작). 등록 안 된 요청은 그 요청의 첫 submit 시각.

미래 정보 사용 금지: 실제 job 실행 시간·요청의 실제 판정은 끝난 job / note_decision 이후에만
통계에 들어간다. 정책은 queue 의 job 을 고를 뿐 점수·텐서·배치는 바꾸지 않는다.

시뮬레이터와 다른 점 (불가피):
  - pp / svc 의 "점유 시간" = job 의 t_end - t_start (worker 기준, 토큰화 + forward).
    sim 은 trace 의 같은 값 (occ) 을 pair 수로 나눠 쓴다. memo bypass 가 켜져 caller thread 에서
    미리 토큰화한 job 은 worker 점유에 토큰화가 빠진다.
  - sim 의 switch 비용 (job 간 간격) 은 실제로는 측정 대상이며 정책 key 에 쓰지 않는다
    (sim 도 같음).
  - sim 은 요청의 kind 별 job 을 하나로 합친다. 실제 파이프라인도 kind 당 job 1 개
    (select_relevants 가 score_strips 를 1 회 호출) 라 같다. 여러 개면 svc 는 job 단위 평균.
  - 요청 시작 시각 = GatedOfficialCRAG.run 진입 (sim t_admit = 측정 admission) 으로 같은 정의.
  - Runtime 통계는 조건마다 warmup 뒤 비운다 (sim 은 빈 통계로 시작). 설정
    t5_service.sched_stats_from_warmup=true 면 warmup 통계를 이어 쓴다 (sim 과 다름).
  - tie-break: sim (enq, seq) = 실제 (t_submit, enqueue 순번). 재진입 (chunk) 이 없어 enq = submit.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

KINDS = ("grading", "internal_refine", "external_refine")
POLICIES = ("fifo", "sjf", "hrrn", "dag")


@dataclass
class ReqInfo:
    t_admit: float
    registered: bool
    decided: bool = False
    need_int: bool = True
    need_ext: bool = True
    kinds: set[str] = field(default_factory=set)
    open_jobs: list = field(default_factory=list)  # 끝나지 않은 (queued / running) job


class SchedState:
    """정책 입력 (Runtime 통계 + 요청 상태). T5Service 의 lock 안에서만 읽고 쓴다."""

    def __init__(self):
        self.reset_stats()
        self.reqs: dict[str, ReqInfo] = {}

    def reset_stats(self) -> None:
        self.pp: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
        self.svc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
        self.n_dec = self.n_need_int = self.n_need_ext = 0

    # ------------------------------------------------------------ hooks (service lock 안)
    def begin_request(self, rid: str, t: float) -> None:
        r = self.reqs.get(rid)
        if r is None:
            self.reqs[rid] = ReqInfo(t, True)
        elif not r.registered:  # 첫 submit 이 먼저 온 경우: 요청 시작 시각으로 교체
            r.t_admit, r.registered = min(r.t_admit, t), True

    def note_decision(self, rid: str, need_int: bool, need_ext: bool) -> None:
        self.n_dec += 1
        self.n_need_int += bool(need_int)
        self.n_need_ext += bool(need_ext)
        r = self.reqs.get(rid)
        if r is not None:
            r.decided, r.need_int, r.need_ext = True, bool(need_int), bool(need_ext)

    def end_request(self, rid: str) -> None:
        self.reqs.pop(rid, None)

    def on_submit(self, job, t: float, queued: bool) -> None:
        r = self.reqs.get(job.request_id)
        if r is None:  # 등록 안 된 요청 (단위 테스트 / 직접 호출): 판정 정보 없음 -> 판정된 것으로
            r = self.reqs[job.request_id] = ReqInfo(t, False, decided=True)
        r.kinds.add(job.kind)
        if queued:
            r.open_jobs.append(job)

    def on_bypass(self, job) -> None:
        self.svc[job.kind][1] += 1  # T5 시간 0 으로 기대 작업량에 반영 (sim bypass_done)

    def on_end(self, job) -> None:
        """queue 를 거친 job 이 끝남 (done / cancelled / error)."""
        r = self.reqs.get(job.request_id)
        if r is not None:  # identity 비교 (T5Job dataclass __eq__ 는 필드 비교)
            r.open_jobs = [j for j in r.open_jobs if j is not job]
        if job.status != "done" or job.t_start is None or job.t_end is None:
            return  # 취소·오류 job 은 통계에 넣지 않는다 (sim 과 같음)
        occ = job.t_end - job.t_start
        n = len(job.texts)
        self.pp[job.kind][0] += occ
        self.pp[job.kind][1] += n
        self.svc[job.kind][0] += occ
        self.svc[job.kind][1] += 1

    # ------------------------------------------------------------ estimators
    def pp_est(self, kind: str) -> float:
        s, n = self.pp[kind] if kind in self.pp else (0.0, 0)
        if n:
            return s / n
        tot = [v for v in self.pp.values() if v[1]]
        if tot:
            return sum(v[0] for v in tot) / sum(v[1] for v in tot)
        return 1.0

    def rem_est(self, job) -> float:
        left = len(job.texts)
        if job.status == "running":  # pick 은 worker 가 비었을 때만 불리므로 보통 없음
            left -= job.n_forward + job.n_memo_hits
        return max(0, left) * self.pp_est(job.kind)

    def mean_svc(self, kind: str) -> float:
        s, n = self.svc[kind] if kind in self.svc else (0.0, 0)
        return s / n if n else 0.0

    def req_rem(self, rid: str) -> float:
        r = self.reqs.get(rid)
        if r is None:
            return 0.0
        cur = sum(self.rem_est(j) for j in r.open_jobs)
        fut = 0.0
        if "grading" not in r.kinds:
            fut += self.mean_svc("grading")
        mi, me = self.mean_svc("internal_refine"), self.mean_svc("external_refine")
        if r.decided:
            if r.need_int and "internal_refine" not in r.kinds:
                fut += mi
            if r.need_ext and "external_refine" not in r.kinds:
                fut += me
        else:
            n = self.n_dec
            p_int = self.n_need_int / n if n else 0.5
            p_ext = self.n_need_ext / n if n else 0.5
            fut += p_int * mi
            if "external_refine" not in r.kinds:
                fut += p_ext * me
        return cur + fut

    def snapshot(self) -> dict[str, Any]:
        return {
            "pp_est": {k: self.pp_est(k) for k in KINDS},
            "mean_svc": {k: self.mean_svc(k) for k in KINDS},
            "n_dec": self.n_dec,
            "n_need_int": self.n_need_int,
            "n_need_ext": self.n_need_ext,
            "open_requests": len(self.reqs),
        }


class _KeyPolicy:
    """key 가 가장 작은 job 을 꺼낸다 (같으면 enqueue 순). worker 가 service lock 안에서 호출."""

    name = "key"

    def __init__(self):
        self.state: SchedState | None = None
        self.clock = None

    def bind(self, state: SchedState, clock) -> None:
        self.state, self.clock = state, clock

    def key(self, job, now: float) -> tuple:
        raise NotImplementedError

    def pick(self, queue):
        if self.state is None:
            raise RuntimeError(f"{self.name}: bind() 전에 pick")
        now = self.clock()
        best, bk = None, None
        for j in queue:
            k = self.key(j, now)
            if bk is None or k < bk:
                best, bk = j, k
        for i, j in enumerate(queue):  # identity 로 제거
            if j is best:
                del queue[i]
                break
        best.sched_key = [float(x) for x in bk[:2]]
        return best

    def describe(self) -> dict:
        return {"policy": self.name, "estimates": "runtime"}


def _tie(job) -> tuple:
    return (job.t_submit, job.enq_seq)


class RuntimeSJF(_KeyPolicy):
    name = "sjf:r"

    def key(self, job, now):
        return (0, self.state.rem_est(job), *_tie(job))


class RuntimeHRRN(_KeyPolicy):
    name = "hrrn:r"

    def key(self, job, now):
        r = max(self.state.rem_est(job), 1e-9)
        wait = max(0.0, now - job.t_submit)
        return (0, -(wait + r) / r, *_tie(job))


class RuntimeDAG(_KeyPolicy):
    def __init__(self, alpha: float = 0.1):
        super().__init__()
        self.alpha = float(alpha)
        self.name = f"dag{alpha:g}:r"

    def key(self, job, now):
        st = self.state
        r = st.reqs.get(job.request_id)
        spec_ext = job.kind == "external_refine" and r is not None and not r.decided
        t_admit = r.t_admit if r is not None else job.t_submit
        return (
            int(spec_ext),
            st.req_rem(job.request_id) - self.alpha * (now - t_admit),
            *_tie(job),
        )

    def describe(self) -> dict:
        return {**super().describe(), "alpha": self.alpha}


def build_policy(name: str = "fifo", dag_alpha: float = 0.1):
    """config `t5_service.policy` -> BatchPolicy. fifo 는 기존 PerJobFIFO."""
    from rag.crag_official.t5_service import PerJobFIFO

    if name == "fifo":
        return PerJobFIFO()
    if name == "sjf":
        return RuntimeSJF()
    if name == "hrrn":
        return RuntimeHRRN()
    if name == "dag":
        return RuntimeDAG(dag_alpha)
    raise ValueError(f"t5_service.policy: {POLICIES} (got {name!r})")
