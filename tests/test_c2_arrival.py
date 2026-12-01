"""Fixed-arrival 실행 모드 + bypass 분석기 + tiny-T5 memo bypass (CPU).

실제 trace 가 없는 로컬: mock closed-loop run 을 synthetic trace 로 쓰고 (make_arrivals 추출 검증),
도착 시각 제어가 필요한 검증은 손으로 만든 arrival 파일을 쓴다. mock 시간은 latency 로 쓰지 않는다.
"""

import json
import sys
import threading
from pathlib import Path

import pytest

from rag.crag_official.evaluator import pair_text
from rag.crag_official.t5_service import T5Service

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_c2_gating import _load, _mock_c2, make_repo  # noqa: E402
from test_t5_backend_codepath import tiny_t5 as _tiny_t5_fixture  # noqa: E402

tiny_t5 = _tiny_t5_fixture
MODE_A = str(ROOT / "experiments/official_crag/configs/mode_a_llama2_7b_tp2.yaml")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _fa_run(tmp: Path, run_id: str, arrival: Path, scales: str, *extra, modes="B,C,Cbn"):
    c2run = _load("run")
    d = tmp / run_id
    d.mkdir(parents=True)
    repo, web = make_repo(d)
    return c2run.main(
        [
            "--mode-a-config",
            MODE_A,
            "--repo",
            str(repo),
            "--web-cache",
            str(web),
            "--mock",
            "--modes",
            modes,
            "--arrival-file",
            str(arrival),
            "--arrival-scales",
            scales,
            "--repeats",
            "1",
            "--purpose",
            "arrival",
            "--run-id",
            run_id,
            "--output-dir",
            str(d / "results"),
            "--set",
            "run.warmup_queries=2",
            "--set",
            "run.gpu_sample_ms=0",
            "--set",
            "t5_service.memo=true",
            *extra,
        ]
    )


def _write_arrivals(path: Path, offsets: list[float], indices: list[int]) -> Path:
    data = {
        "version": "arrivals.v1",
        "definition": "synthetic (test)",
        "source": {"run_dir": "synthetic", "mode": "B", "concurrency": 16},
        "origin_t_start": 0.0,
        "n": len(offsets),
        "arrivals": [
            {
                "seq": k,
                "request_id": f"q{i}",
                "index": i,
                "t_start_measured": o,
                "offset_s": o,
                "action_measured": None,
            }
            for k, (o, i) in enumerate(zip(offsets, indices, strict=True))
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# ---------------------------------------------------------------- make_arrivals (synthetic trace)
@pytest.fixture(scope="module")
def trace_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c2trace")
    return _mock_c2(tmp, "trace", limit="9", conc="4")


def test_make_arrivals_from_trace(trace_run, tmp_path):
    ma = _load("make_arrivals")
    p = ma.main(
        [
            str(trace_run),
            "--mode",
            "B",
            "--concurrency",
            "4",
            "--name",
            "t1",
            "--output-dir",
            str(tmp_path),
        ]
    )
    a = ma.load_arrivals(p)
    cond = next(d for d in (trace_run / "conds").iterdir() if "_B_c4_" in d.name)
    rows = sorted(
        (r for r in _jsonl(cond / "queries.jsonl") if not r.get("warmup") and not r["error"]),
        key=lambda r: r["t_start"],
    )
    assert a["n"] == len(rows) == 9
    assert [x["request_id"] for x in a["arrivals"]] == [r["request_id"] for r in rows]
    assert [x["index"] for x in a["arrivals"]] == [r["index"] for r in rows]
    o = rows[0]["t_start"]
    for x, r in zip(a["arrivals"], rows, strict=True):
        assert x["offset_s"] == pytest.approx(max(0.0, r["t_start"] - o))
        assert x["action_measured"] == r["action"]
    assert a["source"]["mode"] == "B" and len(a["source"]["queries_sha256"]) == 64
    # sim FixedArrivalSim 의 예정 시각 = max(0, offset x scale)
    for s in (0.0, 0.5, 1.0, 2.0):
        assert ma.scheduled_offsets(a, s) == [max(0.0, x["offset_s"] * s) for x in a["arrivals"]]
    assert all(t == 0.0 for t in ma.scheduled_offsets(a, 0.0))
    with pytest.raises(FileExistsError):  # 덮어쓰기 금지
        ma.main(
            [
                str(trace_run),
                "--mode",
                "B",
                "--concurrency",
                "4",
                "--name",
                "t1",
                "--output-dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(SystemExit):
        ma.extract(str(trace_run), "B", 16)  # 없는 셀


def test_load_arrivals_validates(tmp_path):
    ma = _load("make_arrivals")
    p = _write_arrivals(tmp_path / "a.json", [0.0, 0.2, 0.1], [0, 1, 2])
    with pytest.raises(SystemExit):
        ma.load_arrivals(p)  # 정렬 안 됨
    p = _write_arrivals(tmp_path / "b.json", [0.0, 0.1], [3, 3])
    with pytest.raises(SystemExit):
        ma.load_arrivals(p)  # index 중복


# ---------------------------------------------------------------- fixed-arrival 실행 (mock)
# 9 문항 (판정 3종 x 3). 간격 30ms < mock 요청 시간 (~150ms) -> 이전 요청이 끝나기 전에 다음 투입
OFFSETS = [0.0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24]
ORDER = [4, 0, 8, 2, 6, 1, 5, 3, 7]  # arrival 파일 순서 (index 정렬 순서가 아님)


@pytest.fixture(scope="module")
def fa_runs(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c2fa")
    arr = _write_arrivals(tmp / "arrivals.json", OFFSETS, ORDER)
    runs = {
        "fifo_bypass": _fa_run(
            tmp, "fifo_bypass", arr, "0,1,2", "--set", "t5_service.memo_bypass=true"
        ),
        "hrrn": _fa_run(
            tmp,
            "hrrn",
            arr,
            "0,1,2",
            "--set",
            "t5_service.memo_bypass=true",
            "--set",
            "t5_service.policy=hrrn",
        ),
        "dag": _fa_run(
            tmp,
            "dag",
            arr,
            "1",
            "--set",
            "t5_service.memo_bypass=true",
            "--set",
            "t5_service.policy=dag",
        ),
    }
    return runs, arr


def _conds(run_dir: Path):
    for d in sorted((run_dir / "conds").iterdir()):
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        rows = [r for r in _jsonl(d / "queries.jsonl") if not r.get("warmup")]
        yield d, s, rows


def test_fixed_arrival_schedule_order_and_records(fa_runs):
    runs, _ = fa_runs
    for name, rd in runs.items():
        n_cond = 0
        for d, s, rows in _conds(rd):
            n_cond += 1
            cond = s["cond"]
            scale = cond["arrival_scale"]
            assert cond["concurrency"] is None and "_fa" in d.name
            assert len(rows) == 9 and all(r["error"] is None for r in rows), name
            by_seq = sorted(rows, key=lambda r: r["arrival"]["seq"])
            assert [r["index"] for r in by_seq] == ORDER
            disp = [r["arrival"]["t_dispatched"] for r in by_seq]
            assert disp == sorted(disp)  # 예정 순서대로 투입
            for k, r in enumerate(by_seq):
                a = r["arrival"]
                assert a["t_scheduled"] == pytest.approx(OFFSETS[k] * scale)
                assert a["scale"] == scale and a["offset_s"] == OFFSETS[k]
                assert a["t_dispatched"] >= a["t_scheduled"] - 1e-6
                assert a["t_admitted"] >= a["t_dispatched"] - 1e-6
                assert a["t_exec_start"] >= a["t_admitted"] - 1e-6
                assert a["admission_delay_s"] == pytest.approx(a["t_admitted"] - a["t_scheduled"])
                assert a["admission_delay_s"] < 0.1  # 앞 요청이 안 끝나도 예정 시각에 투입
                assert a["e2e_from_scheduled"] == pytest.approx(r["t_end"] - a["t_scheduled"])
                assert a["e2e_exec"] == r["e2e_latency"]
                assert a["e2e_from_scheduled"] >= a["e2e_exec"] - 1e-6
            fa = s["arrival"]
            assert fa["dispatch_order_matches_schedule"] and fa["concurrency_limit"] is None
            assert fa["n_dispatched"] == 9 and fa["scale"] == scale
            for k in ("e2e_from_scheduled", "e2e_exec", "admission_delay_s"):
                assert set(fa[k]) >= {"mean", "p50", "p95", "p99", "max"}
            assert set(fa["by_action"]) == {"correct", "ambiguous", "incorrect"}
            assert fa["throughput_rps"] == pytest.approx(9 / fa["makespan_s"])
            # 동시 실행 수 제한 없음: scale 0 은 전부 동시에, 다른 scale 도 앞 요청과 겹친다
            if scale == 0:
                assert fa["max_in_flight"] >= 8
            else:
                assert fa["max_in_flight"] >= 2
                overl = sum(
                    1
                    for a, b in zip(by_seq, by_seq[1:], strict=False)
                    if b["arrival"]["t_admitted"] < a["t_end"]
                )
                assert overl > 0
            assert s["leak"]["ok"], (name, d.name, s["leak"])
        assert n_cond == (9 if name != "dag" else 3)


def test_fixed_arrival_same_order_times_across_policies(fa_runs):
    runs, arr = fa_runs
    sched = {}
    for rd in runs.values():
        plan = json.loads((rd / "plan.json").read_text(encoding="utf-8"))
        assert plan["indices"] == ORDER and plan["arrival_offsets_unscaled"] == OFFSETS
        assert all(o == ORDER for o in plan["orders"].values())
        for _, s, rows in _conds(rd):
            key = (s["cond"]["mode"], s["cond"]["arrival_scale"])
            v = sorted((r["arrival"]["seq"], r["index"], r["arrival"]["t_scheduled"]) for r in rows)
            sched.setdefault(key, []).append(v)
        meta = json.loads((rd / "run_meta.json").read_text(encoding="utf-8"))
        lm = meta["load_model"]
        assert lm["kind"] == "fixed_arrival" and lm["concurrency_limit"] is None
        assert lm["arrival_file"] == str(arr) and len(lm["arrival_sha256"]) == 64
        assert meta["git"]["commit"]  # 재현성: commit 기록
        assert (rd / "config.yaml").exists()
    for vs in sched.values():
        assert all(v == vs[0] for v in vs)


def test_fixed_arrival_identity_and_report(fa_runs, tmp_path):
    runs, _ = fa_runs
    base = {}
    for name, rd in runs.items():
        s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
        assert all(s["identity"]["all_identical"].values()), (name, s["identity"])
        for _, c, rows in _conds(rd):
            for r in rows:
                k = (c["cond"]["mode"], r["index"])
                v = (r["action"], r["scores"], r["evidence_sha16"], r["prompt_sha16"])
                assert base.setdefault(k, v) == v, (name, k)
    ar = _load("arrival_report")
    out = ar.main(
        [str(runs["fifo_bypass"]), str(runs["hrrn"]), "--name", "r1", "--output-dir", str(tmp_path)]
    )
    rep = json.loads((out / "arrival_report.json").read_text(encoding="utf-8"))
    assert rep["baseline"] == "per_job_fifo+bypass"
    cell = rep["cells"]["B/x1/r0"]
    assert set(cell) == {"per_job_fifo+bypass", "hrrn:r+bypass"}
    assert cell["per_job_fifo+bypass"]["vs_baseline"]["paired_diff_mean_s"] == 0.0
    assert cell["hrrn:r+bypass"]["vs_baseline"]["n_paired"] == 9
    assert "p99" in (out / "arrival_report.md").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        ar.main([str(runs["fifo_bypass"]), "--name", "r1", "--output-dir", str(tmp_path)])
    # closed-loop 전용 도구는 fixed-arrival run 을 명시적으로 거부
    qr = _load("quick_report")
    with pytest.raises(SystemExit):
        qr.load_cells([str(runs["hrrn"])])


def test_fixed_arrival_cli_guards(tmp_path):
    arr = _write_arrivals(tmp_path / "a.json", [0.0, 0.1], [0, 1])
    with pytest.raises(SystemExit):
        _fa_run(tmp_path, "g1", arr, "1", "--limit", "3")
    c2run = _load("run")
    with pytest.raises(SystemExit):
        _fa_run(tmp_path, "g2", arr, "1,1")  # 중복 scale
    with pytest.raises(SystemExit):
        _fa_run(tmp_path, "g3", arr, "-1")
    repo, web = make_repo(tmp_path / "g4x")
    with pytest.raises(SystemExit):  # scales 만 단독
        c2run.main(
            [
                "--mode-a-config",
                MODE_A,
                "--repo",
                str(repo),
                "--web-cache",
                str(web),
                "--mock",
                "--arrival-scales",
                "1",
                "--output-dir",
                str(tmp_path / "o"),
            ]
        )


def test_fixed_arrival_run_id_not_overwritten(tmp_path):
    arr = _write_arrivals(tmp_path / "a.json", [0.0, 0.05, 0.1], [0, 1, 2])
    rd = _fa_run(tmp_path, "once", arr, "1", modes="B")
    assert rd.exists()
    c2run = _load("run")
    repo, web = make_repo(tmp_path / "again")
    with pytest.raises((FileExistsError, SystemExit)):
        c2run.main(
            [
                "--mode-a-config",
                MODE_A,
                "--repo",
                str(repo),
                "--web-cache",
                str(web),
                "--mock",
                "--modes",
                "B",
                "--arrival-file",
                str(arr),
                "--arrival-scales",
                "1",
                "--purpose",
                "arrival",
                "--run-id",
                "once",
                "--output-dir",
                str(tmp_path / "once" / "results"),
                "--set",
                "run.warmup_queries=2",
                "--set",
                "run.gpu_sample_ms=0",
            ]
        )


# ---------------------------------------------------------------- closed-loop 회귀
def test_closed_loop_plan_unchanged():
    c2run = _load("run")
    p = c2run.make_plan(["B", "C"], [1, 4], 1, 42, "fixed")
    assert [x["cond_id"] for x in p] == ["00_B_c1_r0", "01_C_c1_r0", "02_B_c4_r0", "03_C_c4_r0"]
    assert all("arrival_scale" not in x for x in p)
    q = c2run.make_plan(["B", "C"], [1, 4], 2, 42, "shuffled")
    assert q == c2run.make_plan(["B", "C"], [1, 4], 2, 42, "shuffled")


def test_closed_loop_run_has_no_arrival_and_meta(trace_run):
    meta = json.loads((trace_run / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["load_model"] == {"kind": "closed_loop", "concurrency": [4]}
    for _, s, rows in _conds(trace_run):
        assert "arrival" not in s and s["cond"]["concurrency"] == 4
        assert all("arrival" not in r for r in rows)
        assert s["leak"]["ok"]


# ---------------------------------------------------------------- bypass 와 분석기
@pytest.fixture(scope="module")
def bypass_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("c2byp")
    return _mock_c2(tmp, "byp", "--set", "t5_service.memo_bypass=true", limit="9", conc="1,4")


def test_analyzers_exclude_bypass_from_t5_occupancy(bypass_run):
    import analyze_trace as at
    import quick_report as qr
    import sim_sched as sim
    import sim_whatif as sw

    cells = qr.load_cells([str(bypass_run)])
    n_byp = 0
    for (mode, _c), cell in cells.items():
        byp = [j for j in cell["jobs"] if j.get("bypassed")]
        n_byp += len(byp)
        assert all(j["busy_s"] == 0 and j["n_forward"] == 0 for j in byp)
        # condition_summary: busy 합 = worker 를 거친 job 만, queue 대기 분포에 bypass 없음
        s = cell["summary"]
        assert s["t5"]["n_bypassed"] == len(byp)
        worker = [j for j in cell["jobs"] if not j.get("bypassed")]
        assert s["t5"]["busy_total_s"] == pytest.approx(sum(j["busy_s"] or 0 for j in worker))
        nq = sum(
            1
            for j in worker
            if j["kind"] == "internal_refine"
            and (j["status"] != "cancelled" or j.get("t_start") is not None)
        )
        assert s["t5"]["queue_wait_s"].get("internal_refine", {"n": 0})["n"] == nq
        # analyze_trace: worker 실행 구간에 bypass 없음
        tr = at.Trace(cell) if hasattr(at, "Trace") else None
        if tr is not None:
            assert not any(j.get("bypassed") for j in tr.ran)
        # sim_sched: switch gap 은 worker job 만, bypass job 은 memo_only (caller 시간)
        assert sim.switch_gap(cell["jobs"]) == sim.switch_gap(worker)
        specs, _ = sim.build_specs(cell, mode)
        for sp in specs:
            if sp.internal is not None:
                jids = next(r for r in cell["rows"] if r["request_id"] == sp.rid)[
                    "internal_refine_jobs"
                ]
                is_byp = all(j["bypassed"] for j in cell["jobs"] if j["job_id"] in jids)
                assert sp.internal.memo_only == is_byp
    assert n_byp > 0
    # sim_whatif 의 T5 구간 / quick_report.contention 은 n_forward / forward_s 로 이미 bypass 제외
    for cell in cells.values():
        u = sw.t5_intervals(cell)
        worker_iv = [
            (j["t_start"], j["t_end"]) for j in cell["jobs"] if (j.get("n_forward") or 0) > 0
        ]
        assert u == qr.union(worker_iv)


# ---------------------------------------------------------------- tiny T5 memo bypass
def test_tiny_t5_memo_bypass_identical_and_threadsafe(tiny_t5):
    from rag.crag_official.evaluator import T5EvaluatorBackend
    from rag.crag_official.t5_service import T5PairRunner

    be = T5EvaluatorBackend(tiny_t5, device="cpu")
    docs = ["the city of the politician born", "occupation of the", "the question was a"]
    long = " ".join(["occupation"] * 700)  # truncation 차이로 텐서가 달라짐 -> miss
    g_texts = [pair_text("the question", d) for d in [*docs, long]]
    s_full = [pair_text("the question", f" {d} ") for d in docs]  # 앞뒤 공백 -> 같은 텐서
    s_part = [*s_full, pair_text("the question", long)]

    def run(**kw):
        svc = T5Service(T5PairRunner(be), **kw)
        out = []
        for rid in ("a", "b"):
            g = svc.submit(rid, "grading", g_texts, False)
            gs = g.wait(60)
            f = svc.submit(rid, "internal_refine", s_full, True)
            p = svc.submit(rid, "internal_refine", s_part, True)
            out.append((gs, f.wait(60), p.wait(60), f.bypassed, p.bypassed, p.n_forward))
            svc.release_request(rid)
        assert svc.idle(30)
        snap = svc.snapshot()
        assert snap["memo_requests"] == 0 and snap["sched_requests"] == 0
        svc.close()
        return out

    plain = run()
    memo = run(memo=True)
    byp = run(memo=True, memo_bypass=True)
    for x, y, z in zip(plain, memo, byp, strict=True):
        assert x[:3] == y[:3] == z[:3]  # 점수 비트 단위 동일
        assert z[3] is True and z[4] is False and z[5] == 1  # 전부 hit 만 우회, 긴 문서는 forward
        assert y[3] is False and x[3] is False
        assert z[1] == z[0][:3]  # internal (공백 차이) = grading 점수

    # 여러 thread 가 동시에 bypass 확인 토큰화 (caller) + worker 토큰화: 오류 없이 같은 점수
    svc = T5Service(T5PairRunner(be), memo=True, memo_bypass=True)
    errs, res = [], {}

    def client(k):
        try:
            rid = f"r{k}"
            g = svc.submit(rid, "grading", g_texts, False).wait(60)
            s = svc.submit(rid, "internal_refine", s_part, True).wait(60)
            f = svc.submit(rid, "internal_refine", s_full, True)
            res[k] = (g, f.wait(60), s, f.bypassed)
            svc.release_request(rid)
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))

    ts = [threading.Thread(target=client, args=(k,)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert not errs, errs
    assert not any(t.is_alive() for t in ts)
    for g, f, s, b in res.values():
        assert (g, f, s) == byp[0][:3] and b
    assert svc.idle(30) and svc.snapshot()["memo_requests"] == 0
    svc.close()


# ---------------------------------------------------------------- 서버 gate: subset / check_sched
def test_make_arrivals_subset(fa_runs, tmp_path):
    import make_arrivals as ma

    _, arr = fa_runs
    p = ma.main(
        ["--subset-of", str(arr), "--first", "4", "--name", "s4", "--output-dir", str(tmp_path)]
    )
    a = ma.load_arrivals(p)
    full = ma.load_arrivals(arr)
    assert a["n"] == 4 and a["arrivals"] == full["arrivals"][:4]
    assert a["source"]["subset_of_sha256"] == full["sha256"]
    for bad in (
        ["--subset-of", str(arr), "--first", "0"],
        ["--subset-of", str(arr)],
        [str(arr), "--first", "2"],
    ):
        with pytest.raises(SystemExit):
            ma.main([*bad, "--name", "x", "--output-dir", str(tmp_path)])


def test_check_sched_pass_and_fail(fa_runs, bypass_run, tmp_path):
    import shutil

    import check_sched as cs

    runs, arr = fa_runs
    # fixed-arrival: 정책·bypass·arrival·baseline 모두 맞으면 PASS
    rep = cs.check(
        runs["hrrn"],
        baseline=runs["fifo_bypass"],
        arrivals=arr,
        expect_policy="hrrn",
        expect_bypass=True,
        adm_max=0.5,
    )
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    names = " ".join(c["check"] for c in rep["checks"])
    for k in (
        "admission delay",
        "투입 순서",
        "arrival 파일 sha256",
        "baseline",
        "누수",
        "정책 key",
    ):
        assert k in names
    assert rep["info"]["n_bypassed"] and rep["info"]["admission_delay"]
    # 기대 정책·bypass 가 다르거나 admission 한도가 너무 작으면 FAIL
    for kw in ({"expect_policy": "sjf"}, {"expect_bypass": False}, {"adm_max": 0.0}):
        r = cs.check(runs["hrrn"], arrivals=arr, **kw)
        assert not r["ok"], kw
    assert cs.check(runs["dag"], expect_policy="dag", dag_alpha=0.1)["ok"]
    assert not cs.check(runs["dag"], expect_policy="dag", dag_alpha=0.3)["ok"]
    # closed-loop: 세 판정·smoke_check 까지
    rep = cs.check(
        bypass_run,
        expect_policy="fifo",
        expect_bypass=True,
        require_all_actions=True,
        require_smoke_check=True,
    )
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    # baseline 과 evidence 가 다르면 FAIL (사본의 한 행을 변조)
    cp = tmp_path / "tampered"
    shutil.copytree(runs["fifo_bypass"], cp)
    q = sorted((cp / "conds").iterdir())[0] / "queries.jsonl"
    lines = q.read_text(encoding="utf-8").splitlines()
    for k, line in enumerate(lines):
        r = json.loads(line)
        if not r.get("warmup"):
            r["evidence_sha16"] = "0" * 16
            r["scores"] = [s + 1e-3 for s in r["scores"]]
            lines[k] = json.dumps(r)
            break
    q.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = cs.check(runs["hrrn"], baseline=cp, arrivals=arr)
    bad = [c for c in rep["checks"] if not c["ok"]]
    assert bad and all("baseline" in c["check"] for c in bad)
    assert (
        "scores" in bad[0]["detail"]["mismatch"]
        and "evidence_sha16" in bad[0]["detail"]["mismatch"]
    )
    # CLI: 결과 파일 (json / md / status) 를 만들고, 다시 부르면 덮어쓰지 않고 기존 판정 사용
    rd = tmp_path / "cli"
    shutil.copytree(runs["hrrn"], rd)
    assert (
        cs.main(
            [str(rd), "--arrivals", str(arr), "--expect-policy", "hrrn", "--expect-bypass", "1"]
        )
        == 0
    )
    assert (rd / "sched_check.status").read_text().strip() == "PASS"
    before = (rd / "sched_check.json").read_text(encoding="utf-8")
    assert cs.main([str(rd), "--expect-policy", "sjf"]) == 0  # 기존 판정 재사용
    assert (rd / "sched_check.json").read_text(encoding="utf-8") == before
    rd2 = tmp_path / "cli2"
    shutil.copytree(runs["hrrn"], rd2)
    assert cs.main([str(rd2), "--expect-policy", "sjf"]) == 1
    assert (rd2 / "sched_check.status").read_text().strip() == "FAIL"
