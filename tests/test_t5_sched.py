"""T5Service queue 정책 (Runtime SJF / HRRN / DAG) + memo bypass — CPU mock.

정책 key 는 sim_sched.py 의 Runtime 정책 (sjf:r / hrrn:r / dag{a}:r) 과 같은 식인지 직접 대조하고,
실제 worker 의 선택 순서·취소·release·동시성·B/C/Cbn 동일성을 mock 으로 확인한다.
"""

import json
import random
import sys
import threading
import time
from pathlib import Path

import pytest

from rag.crag_official.t5_sched import (
    RuntimeDAG,
    RuntimeHRRN,
    RuntimeSJF,
    SchedState,
    build_policy,
)
from rag.crag_official.t5_service import (
    JobCancelled,
    MockPairRunner,
    PerJobFIFO,
    T5Job,
    T5Service,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_c2_gating import _mock_c2, score_fn  # noqa: E402


# ---------------------------------------------------------------- helpers
class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def mkjob(rid, kind, n, t_submit, seq):
    j = T5Job(rid, kind, [f"q [SEP] {rid} {kind} {k}" for k in range(n)], False)
    j.t_submit, j.enq_seq = t_submit, seq
    return j


def bound(policy, clock):
    st = SchedState()
    policy.bind(st, clock)
    return st


def learn(st, kind, occ, n_pairs, n_jobs=1):
    st.pp[kind][0] += occ * n_jobs
    st.pp[kind][1] += n_pairs * n_jobs
    st.svc[kind][0] += occ * n_jobs
    st.svc[kind][1] += n_jobs


class Gated:
    """worker 를 첫 job 에서 막아 두고 queue 를 채운 뒤 실행 순서를 본다."""

    def __init__(self, policy=None, **kw):
        self.gate = threading.Event()
        self.order: list[str] = []
        self.first = True

        def fn(text):
            tag = text.split(" [SEP] ", 1)[1].split(" ")[0]
            self.order.append(tag)
            if tag == "SLOW":  # 실제로 느린 job (정책은 끝나기 전에는 모른다)
                time.sleep(0.05)
            return score_fn(text)

        def sleep(_):
            if self.first:
                self.first = False
                self.gate.wait(5)

        self.svc = T5Service(MockPairRunner(fn, sleep=sleep), policy=policy, **kw)

    def run_order(self, submits):
        blocker = self.svc.submit("blk", "grading", ["q [SEP] blk x y z"], False)
        deadline = time.time() + 5
        while blocker.status != "running" and time.time() < deadline:
            time.sleep(0.005)
        jobs = [self.svc.submit(*s) for s in submits]
        self.gate.set()
        for j in jobs:
            j.wait(5)
        blocker.wait(5)
        seen = []
        for x in self.order[1:]:
            if not seen or seen[-1] != x:
                seen.append(x)
        return seen, jobs

    def close(self):
        self.svc.close()


def texts(tag, n):
    return [f"q [SEP] {tag} w{k} a b c" for k in range(n)]


# ---------------------------------------------------------------- policy key = sim 식
def test_build_policy_names():
    assert isinstance(build_policy("fifo"), PerJobFIFO)
    assert build_policy("sjf").name == "sjf:r"
    assert build_policy("hrrn").name == "hrrn:r"
    assert build_policy("dag", 0.1).name == "dag0.1:r"
    with pytest.raises(ValueError):
        build_policy("srpt")


def test_sjf_key_matches_sim_runtime():
    clk = Clock(10.0)
    p = RuntimeSJF()
    st = bound(p, clk)
    a = mkjob("a", "grading", 10, 1.0, 1)
    b = mkjob("b", "external_refine", 4, 2.0, 2)
    # 관측 없음 -> pp = 1.0 (pair 수 순서)
    assert p.key(a, clk()) == (0, 10.0, 1.0, 1)
    assert p.key(b, clk()) == (0, 4.0, 2.0, 2)
    # grading 만 관측 -> external 은 전체 평균 (sim pp_est fallback)
    learn(st, "grading", 1.0, 10)  # 0.1 s/pair
    assert p.key(b, clk())[1] == pytest.approx(0.4)
    learn(st, "external_refine", 3.0, 10)  # 0.3 s/pair
    assert p.key(a, clk())[1] == pytest.approx(1.0)
    assert p.key(b, clk())[1] == pytest.approx(1.2)
    q = [b, a]
    assert p.pick(q) is a and q == [b]


def test_hrrn_key_matches_sim_runtime():
    clk = Clock(20.0)
    p = RuntimeHRRN()
    st = bound(p, clk)
    learn(st, "grading", 1.0, 10)
    learn(st, "external_refine", 4.0, 10)
    old_big = mkjob("a", "external_refine", 10, 0.0, 1)  # r = 4, wait 20 -> 6.0
    new_small = mkjob("b", "grading", 10, 19.0, 2)  # r = 1, wait 1 -> 2.0
    assert p.key(old_big, clk())[1] == pytest.approx(-(20 + 4) / 4)
    assert p.key(new_small, clk())[1] == pytest.approx(-(1 + 1) / 1)
    assert p.pick([new_small, old_big]) is old_big
    clk.t = 5.0  # 대기가 짧으면 작은 job
    old_big.t_submit, new_small.t_submit = 4.0, 4.0
    assert p.pick([old_big, new_small]) is new_small


def test_dag_key_matches_sim_runtime():
    clk = Clock(0.0)
    p = RuntimeDAG(0.1)
    st = bound(p, clk)
    learn(st, "grading", 2.0, 10, n_jobs=1)  # svc grading 2.0, pp 0.2
    learn(st, "internal_refine", 1.0, 10, n_jobs=1)  # svc 1.0, pp 0.1
    learn(st, "external_refine", 6.0, 20, n_jobs=1)  # svc 6.0, pp 0.3
    st.n_dec, st.n_need_int, st.n_need_ext = 4, 3, 2  # p_int .75, p_ext .5
    st.begin_request("a", 0.0)
    st.begin_request("b", 8.0)
    clk.t = 10.0
    ga = mkjob("a", "grading", 10, 0.5, 1)
    gb = mkjob("b", "grading", 5, 8.5, 2)
    st.on_submit(ga, 0.5, True)
    st.on_submit(gb, 8.5, True)
    # 판정 전: cur + p_int*mi + p_ext*me
    want_a = 10 * 0.2 + 0.75 * 1.0 + 0.5 * 6.0 - 0.1 * 10.0
    want_b = 5 * 0.2 + 0.75 * 1.0 + 0.5 * 6.0 - 0.1 * 2.0
    assert p.key(ga, clk())[:2] == (0, pytest.approx(want_a))
    assert p.key(gb, clk())[:2] == (0, pytest.approx(want_b))
    # 판정 후 (a: correct -> internal 만)
    st.on_end(ga.__class__("x", "grading", [], False))  # 무관 job: 영향 없음
    ga.status = "done"
    st.on_end(ga)
    st.note_decision("a", need_int=True, need_ext=False)
    ia = mkjob("a", "internal_refine", 10, 10.0, 3)
    st.on_submit(ia, 10.0, True)
    assert p.key(ia, clk())[:2] == (0, pytest.approx(10 * 0.1 - 1.0))
    # 판정 전 speculative external (C) 은 뒤로
    eb = mkjob("b", "external_refine", 3, 9.0, 4)
    st.on_submit(eb, 9.0, True)
    assert p.key(eb, clk())[0] == 1
    st.note_decision("b", need_int=True, need_ext=True)
    assert p.key(eb, clk())[0] == 0


def test_runtime_keys_use_no_future_information():
    """판정 전 key 는 그 요청의 실제 (미래) 판정과 무관하고, 끝나지 않은 job 의 실제 시간은 쓰지
    않는다."""
    keys = []
    for eventual in ("correct", "incorrect"):
        clk = Clock(5.0)
        p = RuntimeDAG(0.1)
        st = bound(p, clk)
        learn(st, "grading", 1.0, 10)
        st.n_dec, st.n_need_int, st.n_need_ext = 2, 1, 1
        st.begin_request("r", 0.0)
        g = mkjob("r", "grading", 10, 0.0, 1)
        g.meta["eventual_action"] = eventual  # 정책이 읽으면 key 가 달라질 정보
        st.on_submit(g, 0.0, True)
        keys.append(p.key(g, clk()))
    assert keys[0] == keys[1]
    # 실제 실행: pair 수가 적지만 실제로는 매우 느린 job 을 SJF 가 먼저 고른다 (실제 시간을 모름)
    g = Gated(RuntimeSJF())
    try:
        slow_texts = texts("SLOW", 2)
        order, _ = g.run_order(
            [("x", "grading", texts("FAST", 6), False), ("y", "grading", slow_texts, False)]
        )
        assert order == ["SLOW", "FAST"]
    finally:
        g.close()


# ---------------------------------------------------------------- 실제 worker 선택 순서
def test_fifo_default_unchanged():
    g = Gated()
    try:
        assert g.svc.policy.name == "per_job_fifo" and not g.svc.memo_bypass
        order, jobs = g.run_order(
            [
                ("a", "external_refine", texts("A", 5), True),
                ("b", "grading", texts("B", 1), False),
                ("c", "internal_refine", texts("C", 3), True),
            ]
        )
        assert order == ["A", "B", "C"]
        assert all(j.sched_key is None and not j.bypassed for j in jobs)
        d = g.svc.describe()
        assert d["policy"] == "per_job_fifo" and d["memo_bypass"] is False
    finally:
        g.close()


def test_sjf_hrrn_dag_worker_order():
    sub = [
        ("a", "external_refine", texts("A", 5), True),
        ("b", "grading", texts("B", 1), False),
        ("c", "internal_refine", texts("C", 3), True),
    ]
    for pol, want in (
        (RuntimeSJF(), ["B", "C", "A"]),
        (RuntimeHRRN(), ["B", "C", "A"]),
        (RuntimeDAG(0.1), ["B", "C", "A"]),
    ):
        g = Gated(pol)
        try:
            order, jobs = g.run_order(sub)
            assert order == want, pol.name
            assert all(j.sched_key is not None for j in jobs)
        finally:
            g.close()


def test_dag_prefers_older_request_and_defers_speculative_external():
    clk = Clock(0.0)
    svc = T5Service(MockPairRunner(score_fn), policy=RuntimeDAG(1.0), clock=clk, keep_jobs=True)
    try:
        # worker 를 막지 않고 순수 key 만 본다: pick 은 worker 가 하므로 정책 객체로 직접 확인
        st, p = svc.sched, svc.policy
        st.begin_request("old", 0.0)
        st.begin_request("new", 9.0)
        clk.t = 10.0
        a = mkjob("old", "grading", 3, 9.5, 1)
        b = mkjob("new", "grading", 3, 9.5, 2)
        spec = mkjob("new", "external_refine", 1, 9.6, 3)
        for j in (a, b, spec):
            st.on_submit(j, j.t_submit, True)
        assert p.pick([b, spec, a]) is a  # 같은 작업량이면 오래된 요청
        assert p.pick([spec, b]) is b  # 판정 전 external 은 뒤로
    finally:
        svc.close()


# ---------------------------------------------------------------- memo bypass
def _run_req(svc, rid, docs, strips):
    g = svc.submit(rid, "grading", docs, False)
    gs = g.wait(5)
    s = svc.submit(rid, "internal_refine", strips, True)
    ss = s.wait(5)
    svc.release_request(rid)
    return gs, ss, g, s


def test_memo_bypass_scores_identical_and_only_full_hits():
    docs = ["q [SEP] GOOD a b c", "q [SEP] MID d e f", "q [SEP] bad g h i"]
    full = ["q [SEP]  GOOD a b c ", "q [SEP] MID d e f", "q [SEP] bad g h i  "]  # 공백만 다름
    partial = ["q [SEP] GOOD a b c", "q [SEP] NEW strip here x"]
    res = {}
    for name, kw in (
        ("nomemo", {}),
        ("memo", {"memo": True}),
        ("bypass", {"memo": True, "memo_bypass": True}),
    ):
        runner = MockPairRunner(score_fn)
        svc = T5Service(runner, **kw)
        r1 = _run_req(svc, "r1", docs, full)
        r2 = _run_req(svc, "r2", docs, partial)
        res[name] = (r1[0], r1[1], r2[0], r2[1])
        if name == "bypass":
            assert r1[3].bypassed and r1[3].n_forward == 0 and r1[3].busy_s == 0
            assert r1[3].n_memo_hits == 3 and r1[3].queue_wait_s == 0
            assert not r1[2].bypassed  # grading 은 memo 가 비어 있어 bypass 불가
            assert not r2[3].bypassed and r2[3].n_forward == 1 and r2[3].n_memo_hits == 1
            assert svc.n_bypassed == 1
            d = r1[3].to_dict()
            assert d["bypassed"] is True and d["n_forward"] == 0
        assert svc.idle(5)
        snap = svc.snapshot()
        assert snap["memo_requests"] == 0 and snap["sched_requests"] == 0
        svc.close()
    assert res["nomemo"] == res["memo"] == res["bypass"]


def test_memo_bypass_config_validation():
    with pytest.raises(ValueError):
        T5Service(MockPairRunner(score_fn), memo_bypass=True)
    with pytest.raises(ValueError):
        T5Service(MockPairRunner(score_fn), memo=True, memo_verify=True, memo_bypass=True)


def test_bypass_cancel_and_release_races():
    svc = T5Service(MockPairRunner(score_fn), memo=True, memo_bypass=True)
    try:
        g = svc.submit("r", "grading", ["q [SEP] GOOD a b c"], False)
        g.wait(5)
        s = svc.submit("r", "internal_refine", ["q [SEP] GOOD a b c"], True)
        assert s.bypassed and s.status == "done"
        assert svc.cancel(s) == "after_done"  # 이미 끝난 bypass job 취소는 효과 없음
        assert s.wait(1) == g.wait(1)
        svc.release_request("r")
        # release 뒤 늦은 submit: memo 재생성·bypass 없음, 정상 실행
        late = svc.submit("r", "internal_refine", ["q [SEP] GOOD a b c"], True)
        late.wait(5)
        assert not late.bypassed and late.n_forward == 1
        assert svc.idle(5)
        snap = svc.snapshot()
        assert snap["memo_requests"] == 0 and snap["sched_requests"] == 0
    finally:
        svc.close()


def test_cancel_queued_removes_from_policy_state():
    g = Gated(RuntimeDAG(0.1))
    try:
        svc = g.svc
        svc.begin_request("a")
        blocker = svc.submit("blk", "grading", ["q [SEP] blk x y z"], False)
        while blocker.status != "running":
            time.sleep(0.005)
        j = svc.submit("a", "external_refine", texts("A", 4), True)
        assert len(svc.sched.reqs["a"].open_jobs) == 1
        assert svc.cancel(j) == "removed_from_queue"
        assert svc.sched.reqs["a"].open_jobs == []
        g.gate.set()
        with pytest.raises(JobCancelled):
            j.wait(5)
        assert svc.idle(5)
        svc.release_request("a")
        svc.release_request("blk")
        assert svc.snapshot()["sched_requests"] == 0
        # 취소 job 은 통계에 안 들어간다
        assert svc.sched.pp["external_refine"][1] == 0
    finally:
        g.close()


@pytest.mark.parametrize("pol", ["fifo", "sjf", "hrrn", "dag"])
@pytest.mark.parametrize("bypass", [False, True])
def test_concurrent_requests_no_deadlock_or_leak(pol, bypass):
    runner = MockPairRunner(score_fn, seconds_per_pair=0.0005)
    svc = T5Service(runner, memo=True, memo_bypass=bypass, policy=build_policy(pol, 0.1))
    errors: list = []
    scores: dict = {}

    def client(k):
        rng = random.Random(k)
        try:
            rid = f"q{k}"
            svc.begin_request(rid)
            docs = [f"q{k} [SEP] {'GOOD' if m == 0 else 'bad'} d{m} x y" for m in range(6)]
            g = svc.submit(rid, "grading", docs, False)
            ext = svc.submit(rid, "external_refine", texts(f"E{k}", rng.randint(1, 6)), True)
            gs = g.wait(10)
            svc.note_decision(rid, need_int=True, need_ext=k % 2 == 0)
            if k % 2:
                svc.cancel(ext)
            else:
                ext.wait(10)
            s = svc.submit(rid, "internal_refine", [d + " " for d in docs], True)
            scores[k] = (gs, s.wait(10))
            if k % 3 == 0:
                svc.release_request(rid)
                late = svc.submit(rid, "external_refine", texts("L", 1), True)
                late.wait(10)
            svc.release_request(rid)
        except JobCancelled:
            pass
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    ts = [threading.Thread(target=client, args=(k,)) for k in range(24)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert not any(t.is_alive() for t in ts), "deadlock"
    assert not errors, errors
    assert svc.idle(10)
    snap = svc.snapshot()
    assert snap["queue_len"] == 0 and snap["running"] is None
    assert snap["memo_requests"] == 0 and snap["sched_requests"] == 0
    assert all(j.done.is_set() for j in svc.jobs)
    for gs, ss in scores.values():
        assert gs == ss  # internal (공백만 다른 같은 문서) 점수 = grading 점수
    if bypass:
        assert svc.n_bypassed == len(scores)
    svc.close()
    assert not svc._thread.is_alive()


# ---------------------------------------------------------------- Mock B/C/Cbn 회귀
def _rows(run_dir: Path) -> dict:
    out = {}
    for f in sorted(run_dir.glob("conds/*/queries.jsonl")):
        cond = json.loads((f.parent / "summary.json").read_text(encoding="utf-8"))["cond"]
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("warmup"):
                continue
            out[(cond["mode"], cond["concurrency"], r["index"])] = r
    return out


FIELDS = (
    "action",
    "scores",
    "flags",
    "internal_sha16",
    "evidence_id",
    "evidence_sha16",
    "prompt_sha16",
    "prediction",
)


@pytest.fixture(scope="module")
def policy_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c2sched")
    runs = {}
    for name, extra in (
        ("fifo", []),
        ("fifo_bypass", ["--set", "t5_service.memo_bypass=true"]),
        ("sjf", ["--set", "t5_service.policy=sjf", "--set", "t5_service.memo_bypass=true"]),
        ("hrrn", ["--set", "t5_service.policy=hrrn", "--set", "t5_service.memo_bypass=true"]),
        ("dag", ["--set", "t5_service.policy=dag", "--set", "t5_service.memo_bypass=true"]),
    ):
        runs[name] = _mock_c2(tmp, name, *extra, emode="runtime_e2e")
    return runs


def test_policy_runs_identical_branch_evidence_prompt(policy_runs):
    base = _rows(policy_runs["fifo"])
    assert len(base) == 3 * 2 * 9
    for name, d in policy_runs.items():
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        assert all(s["identity"]["all_identical"].values()), (name, s["identity"])
        rows = _rows(d)
        assert rows.keys() == base.keys()
        for k, r in rows.items():
            assert r["error"] is None, (name, k, r["error"])
            for f in FIELDS:
                assert r[f] == base[k][f], (name, k, f)
            assert r["generation_precondition"]["ok"], (name, k)


def test_policy_runs_leak_policy_and_bypass_recorded(policy_runs):
    want = {
        "fifo": ("per_job_fifo", False),
        "fifo_bypass": ("per_job_fifo", True),
        "sjf": ("sjf:r", True),
        "hrrn": ("hrrn:r", True),
        "dag": ("dag0.1:r", True),
    }
    for name, d in policy_runs.items():
        files = sorted(d.glob("conds/*/summary.json"))
        assert len(files) == 6, (name, files)  # B/C/Cbn x c1/c4
        for f in files:
            c = json.loads(f.read_text(encoding="utf-8"))
            assert c["leak"]["ok"], (name, f.parent.name, c["leak"])
            assert c["leak"]["sched_requests_left"] == 0
            t5 = c["t5_service"]
            assert (t5["policy"], t5["memo_bypass"]) == want[name]
            jobs = [
                json.loads(x)
                for x in (f.parent / "t5_jobs.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            byp = [j for j in jobs if j["bypassed"]]
            if want[name][1]:
                assert byp, (name, f.parent.name)  # internal refine 가 grading memo 로 끝남
                assert all(j["kind"] == "internal_refine" and j["n_forward"] == 0 for j in byp)
                assert all(j["busy_s"] == 0 for j in byp)
            else:
                assert not byp
            if name not in ("fifo", "fifo_bypass"):
                assert all(
                    j["sched_key"] is not None
                    for j in jobs
                    if not j["bypassed"] and j["n_pairs"] and j["status"] == "done"
                )
            # B / Cbn 은 Correct 에서 external 을 submit 하지 않는다 (정책과 무관)
            mode = c["cond"]["mode"]
            if mode in ("B", "Cbn"):
                assert c["correct_external_refine"]["n_jobs_submitted"] == 0


def test_smoke_check_and_analyze_trace_with_bypass(policy_runs, tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "c2_smoke_check_s", ROOT / "experiments" / "c2_gating" / "smoke_check.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rep = m.check(policy_runs["hrrn"])
    assert rep["all_ok"], [r for r in rep["checks"] if not r["ok"]]
