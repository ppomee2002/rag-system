"""experiments/prelim/crag_cost.py mock 테스트 (c2_gating --mock run 위에서)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from test_c2_gating import make_repo

    c2run = _load(ROOT / "experiments/c2_gating/run.py", "c2_run_for_prelim")
    tmp = tmp_path_factory.mktemp("cc")
    repo, web = make_repo(tmp)
    out = {}
    for memo in ("true", "false"):
        out[memo] = c2run.main(
            [
                "--mode-a-config",
                str(ROOT / "experiments/official_crag/configs/mode_a_llama2_7b_tp2.yaml"),
                "--repo",
                str(repo),
                "--web-cache",
                str(web),
                "--limit",
                "9",
                "--mock",
                "--modes",
                "B,C,Cbn",
                "--concurrency",
                "1,4",
                "--repeats",
                "1",
                "--purpose",
                "smoke",
                "--output-dir",
                str(tmp / f"results_{memo}"),
                "--set",
                "run.warmup_queries=2",
                "--set",
                "run.gpu_sample_ms=0",
                "--set",
                f"t5_service.memo={memo}",
            ]
        )
    return tmp, out


def test_crag_cost_on_mock(runs):
    tmp, out = runs
    cc = _load(ROOT / "experiments/prelim/crag_cost.py", "prelim_crag_cost")
    d = cc.main(
        [
            "--runs",
            str(out["true"]),
            "--runs-alt",
            f"memo_off={out['false']}",
            "--name",
            "t",
            "--out-root",
            str(tmp / "an"),
        ]
    )
    data = json.loads((d / "cost.json").read_text(encoding="utf-8"))
    b1 = data["cost"]["B@c1"]
    assert b1["config"]["memo"] is True
    r = b1["reuse"]
    assert r["status"] == "ok" and r["realized_in_this_run"] is True
    assert r["dup_pairs"] == b1["by_kind"]["internal_refine"]["memo_hits"]
    assert 0 < r["A_share_of_forward_pairs"] < 1
    assert r["C_latency"]["all"]["share_of_e2e_sum"] is not None
    v = data["sim_validation"]["B@c1"]
    assert v["n"] == 9 and "trusted" in v and v["measured"]["throughput"] > 0
    bp = data["bypass"]["B@c1"]
    assert bp["paired_bypass_minus_fifo"]["n"] == 9
    assert "Oracle_sim" in data["spec"]["c1"]["sim"]["by_trace"]["B"]["sim_mean_e2e"]
    mm = data["memo_measured"]["cells"]["B@c1"]
    assert mm["workload_same_questions_and_actions"] is True
    assert (d / "report.md").exists() and (d / "fig5_t5_stage_share.png").exists()


def test_inventory_on_mock(runs, capsys):
    tmp, out = runs
    inv = _load(ROOT / "experiments/prelim/inventory.py", "prelim_inventory")
    res = inv.main(["--results", str(tmp / "results_true"), "--json"])
    conds = res["c2_conds"]
    assert len(conds) == 6 and {c["t5_policy"] for c in conds} == {"per_job_fifo"}
    assert all(c["memo"] is True and c["source"] == "GPU_measured" for c in conds)
