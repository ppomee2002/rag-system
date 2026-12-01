"""analyze_fa.py (fixed-arrival 정책 진단, CPU) — mock trace -> arrival -> 정책별 FA run -> 분석."""

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_c2_arrival import _fa_run  # noqa: E402
from test_c2_gating import _mock_c2  # noqa: E402

POLS = {
    "fifo": [],
    "fifo_bypass": ["--set", "t5_service.memo_bypass=true"],
    "sjf": ["--set", "t5_service.policy=sjf", "--set", "t5_service.memo_bypass=true"],
    "hrrn": ["--set", "t5_service.policy=hrrn", "--set", "t5_service.memo_bypass=true"],
}


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    import make_arrivals as ma

    tmp = tmp_path_factory.mktemp("afa")
    trace = _mock_c2(tmp, "trace", limit="9", conc="4")
    arr = ma.main(
        [
            str(trace),
            "--mode",
            "B",
            "--concurrency",
            "4",
            "--name",
            "a",
            "--output-dir",
            str(tmp / "arr"),
        ]
    )
    runs = {k: _fa_run(tmp, f"fa_{k}", arr, "1", *v, modes="B") for k, v in POLS.items()}
    return tmp, trace, arr, runs


def test_analyze_fa_end_to_end(chain):
    import analyze_fa as af

    tmp, trace, _, runs = chain
    out = af.main(
        [
            *(str(runs[k]) for k in POLS),
            "--trace",
            str(trace),
            "--trace-concurrency",
            "4",
            "--name",
            "diag",
            "--output-dir",
            str(tmp / "o"),
        ]
    )
    d = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    labs = ["fifo", "fifo+bypass", "sjf:r+bypass", "hrrn:r+bypass"]
    assert list(d["runs"]) == labs and d["baseline"] == "fifo"
    for lab in labs:
        t = d["t5"][lab]
        # forward <= worker busy, kind 합 = all, bypass 는 internal 에만
        assert t["all"]["forward_s"] <= t["all"]["worker_busy_s"] + 1e-9
        assert t["all"]["n_pairs"] == sum(t[k]["n_pairs"] for k in af.KINDS)
        assert t["grading"]["n_bypassed"] == t["external_refine"]["n_bypassed"] == 0
        assert (t["internal_refine"]["n_bypassed"] > 0) == lab.endswith("+bypass")
        assert t["worker"]["busy_union_s"] <= t["worker"]["makespan_s"]
        # critical path 구간 합 = e2e(sched) (job 1 개씩이라 잔차 ~0)
        assert d["critical_path_mean"][lab]["residual_abs_max_s"] < 1e-6
        assert len(d["worst"][lab]) == 5
        assert d["collected"][lab]["gpu_csv"] is False
        assert d["gpu"][lab]["collected"] is False
        assert d["overlap"][lab]["t5_overlap_all_frac"] is not None
        assert set(d["branch"][lab]) == {"correct", "ambiguous", "incorrect"}
    # 기준 자신과의 paired 차이 0, 같은 job 서비스 비 = 1
    assert d["paired_vs_fifo"]["fifo"]["mean_diff_s"] == 0
    assert d["paired_vs_fifo_bypass"]["fifo+bypass"]["n_worse"] == 0
    g = d["same_job_service_vs_fifo"]["fifo"]["grading"]
    assert g["forward_per_pair_ratio_p50"] == pytest.approx(1.0)
    assert d["start_order_spearman_vs_fifo_bypass"]["fifo+bypass"] == pytest.approx(1.0)
    # sim 재실행 (FixedArrivalSim) 이 모든 정책에 대해 돌고 실측과 같은 요청 수를 비교
    s = d["sim"]
    assert set(s["policies"]) == set(labs)
    for v in s["policies"].values():
        assert v["sim"]["n"] == v["real"]["n"] == 9
        assert v["mean_abs_err_s"] is not None
    assert set(s["service_vs_trace"]["fifo"]["job_service_ratio_real_over_trace_p50"]) <= set(
        af.KINDS
    )
    # 보고서·CSV
    md = (out / "report.md").read_text(encoding="utf-8")
    for h in ("## 1.", "## 6. Critical path", "## 9. 최악 요청", "## 12. 시뮬레이션", "미수집"):
        assert h in md
    rows = (out / "requests.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 1 + 4 * 9
    jobs = (out / "jobs.csv").read_text(encoding="utf-8").splitlines()
    assert len(jobs) > 1 + 4 * 9
    with pytest.raises(FileExistsError):  # 덮어쓰기 금지
        af.main([str(runs["fifo"]), "--name", "diag", "--output-dir", str(tmp / "o")])


def test_fixed_arrival_sim_matches_user_definition(chain):
    """analyze_fa 의 FixedArrivalSim: 예정 도착 = max(0, (t_start - origin) x scale),
    완료 시 admit 없음."""
    import analyze_fa as af
    from quick_report import load_cells
    from sim_sched import build_specs

    tmp, trace, arr, runs = chain
    d = af.sim_compare(str(trace), 4, [af.load_fa(str(runs["fifo"]))])
    v = d["policies"]["fifo"]
    assert v["sim"]["n"] == 9
    # arrival 파일 offset = trace build_specs 의 t_start - origin (sim 과 같은 도착 정의)
    cell = load_cells([str(trace)])[("B", 4)]
    specs, _ = build_specs(cell, "B")
    assert len(specs) == 9
    a = json.loads(Path(arr).read_text(encoding="utf-8"))
    origin = min(s.t_start for s in specs)
    assert sorted(x["offset_s"] for x in a["arrivals"]) == pytest.approx(
        sorted(s.t_start - origin for s in specs)
    )


def test_analyze_fa_rejects_closed_loop_and_mixed(chain, tmp_path):
    import analyze_fa as af

    tmp, trace, _, runs = chain
    with pytest.raises(SystemExit):
        af.load_fa(str(trace))  # closed-loop run 거부
    with pytest.raises(SystemExit):
        af.analyze([str(runs["fifo"]), str(runs["fifo"])], None, 4, None)  # label 중복


def test_gpu_csv_alignment(chain, tmp_path):
    import shutil

    import analyze_fa as af

    _, _, _, runs = chain
    rd = tmp_path / "g"
    shutil.copytree(runs["fifo"], rd)
    run = af.load_fa(str(rd))
    cond = Path(run["cond_dir"])
    t0u = run["summary"]["t0_unix"]
    jobs = [j for j in run["jobs"] if af.ran(j)]
    j = max(jobs, key=lambda j: j["t_end"] - j["t_start"])
    mid = (j["t_start"] + j["t_end"]) / 2
    lines = []
    for t, util in ((mid, 90.0), (run["summary"]["arrival"]["makespan_s"] + 5, 0.0)):
        ts = datetime.fromtimestamp(t0u + t).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]
        lines.append(f"{ts}, 1, {util}, 1000")
    (cond / "gpu.csv").write_text("\n".join(lines), encoding="utf-8")
    g = af.gpu_stats(af.load_fa(str(rd)))
    assert g["collected"] and g["gpu1"]["n"] == 2
    ph = g["gpu1"]["util_mean_by_phase"]
    assert ph["idle"] == 0.0
    assert any(k.startswith("t5") and v == 90.0 for k, v in ph.items())


def test_contrast_vs_fifo(chain):
    import analyze_fa as af

    _, _, _, runs = chain
    d = af.analyze([str(runs[k]) for k in POLS], None, 4, None)
    c = d["contrast_vs_fifo"]
    assert set(c) == {"fifo", "fifo+bypass", "sjf:r+bypass", "hrrn:r+bypass"}
    assert c["fifo"]["d_makespan_s"] == 0 and c["fifo"]["d_t5_forward_s"] == 0
    assert c["fifo"]["generation_wall_ratio_p50"] == pytest.approx(1.0)
    # bypass 는 forward 하던 internal pair 를 없애므로 forward pair 수가 늘지 않는다
    assert c["fifo+bypass"]["d_forward_pairs"] <= 0
    assert "### 기준 (fifo) 대비 핵심 대조" in af.render(d)
