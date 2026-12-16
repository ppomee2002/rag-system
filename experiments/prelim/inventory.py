# ruff: noqa: E501
"""results/ 아래 기존 run 을 읽기 전용으로 목록화한다 (파일을 만들거나 고치지 않는다. 출력은 stdout).

    uv run python experiments/prelim/inventory.py                      # 표 출력
    uv run python experiments/prelim/inventory.py --json > inv.json     # 기계 판독용
    uv run python experiments/prelim/inventory.py --find 284,517,163,616,165,562,313.5

판별 근거
  [GPU 실측] c2_gating cond 폴더 (conds/<cond>/summary.json + t5_jobs.jsonl). 조건의 T5 queue 정책은
             summary.json `t5_service.policy` (런타임 구현은 모든 브랜치에서 per_job_fifo 하나뿐),
             memo / memo_verify / batch_size 도 같은 곳. mode (B/C/Cbn), concurrency 는 `cond`.
  [CPU 시뮬레이션] analysis/<name>/sim.json (sim_sched.py) 또는 whatif (sim_whatif.py).
             key 예: "B/measured" (= 실측 trace 를 그대로 옮긴 값), "B/fifo" (sim), "B/fifo+bypass" (sim),
             "B/sjf+bypass", "B/dag0.1:r+bypass" (sim).
  [LLM 스케줄링 실측] crag_system run (config.yaml scheduler.policy: fcfs / sjf_pred / srpt_est) — T5 가 아니라
             vLLM 호출 순서 정책이며 C2 T5 queue 와 다른 실험.
--find 는 숫자 (mean / p95) 가 ±tol 안에 있는 항목을 출처 종류와 함께 보여준다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001 - 읽기 실패도 목록에 남긴다
        return {"_error": f"{type(e).__name__}: {e}"[:200]}


def _yaml(p: Path):
    try:
        import yaml

        return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)[:200]}


def c2_conds(results: Path) -> list[dict]:
    out = []
    for s in sorted(results.glob("c2_gating/**/conds/*/summary.json")):
        d = s.parent
        run = d.parent.parent
        sm = _json(s)
        cfg = _yaml(run / "config.yaml") if (run / "config.yaml").exists() else {}
        meta = _json(run / "run_meta.json") if (run / "run_meta.json").exists() else {}
        cond = sm.get("cond") or {}
        t5 = sm.get("t5_service") or {}
        t5s = sm.get("t5") or {}
        e2e = sm.get("e2e") or {}
        out.append(
            {
                "source": "GPU_measured",
                "run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),
                "cond": d.name,
                "mode": cond.get("mode"),
                "concurrency": cond.get("concurrency"),
                "rep": cond.get("rep"),
                "t5_policy": t5.get("policy"),
                "memo": t5.get("memo"),
                "memo_verify": t5.get("memo_verify"),
                "batch_size": t5.get("batch_size"),
                "n_ok": sm.get("n_ok"),
                "n_errors": sm.get("n_errors"),
                "e2e_mean": e2e.get("mean"),
                "e2e_p95": e2e.get("p95"),
                "throughput_rps": sm.get("throughput_rps"),
                "makespan_s": sm.get("makespan_s"),
                "memo_hits": t5s.get("memo_hits"),
                "n_forward_pairs": t5s.get("n_forward_pairs"),
                "action_counts": sm.get("action_counts"),
                "has_t5_jobs": (d / "t5_jobs.jsonl").exists(),
                "purpose": (cfg.get("run") or {}).get("purpose"),
                "experiment_mode": (cfg.get("gating") or {}).get("experiment_mode"),
                "git_commit": ((meta.get("git") or {}).get("commit") or "")[:10],
                "git_branch": (meta.get("git") or {}).get("branch"),
                "placement": (meta.get("placement") or {}).get("label")
                if isinstance(meta.get("placement"), dict)
                else meta.get("placement"),
                "timestamp_utc": meta.get("timestamp_utc"),
            }
        )
    return out


def sims(results: Path) -> list[dict]:
    out = []
    for p in sorted(results.glob("**/sim.json")) + sorted(results.glob("**/whatif*.json")):
        data = _json(p)
        for ck, cd in (data.get("cells") or {}).items():
            for key, v in (cd.get("policies") or {}).items():
                out.append(
                    {
                        "source": "measured_trace_copy"
                        if key.endswith("/measured")
                        else "CPU_simulation",
                        "file": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                        "runs": data.get("runs"),
                        "cell": ck,
                        "policy": key,
                        "mean": v.get("mean"),
                        "p95": v.get("p95"),
                        "throughput": v.get("throughput"),
                    }
                )
            for m, val in (cd.get("validation") or {}).items():
                out.append(
                    {
                        "source": "sim_validation",
                        "file": str(p),
                        "cell": ck,
                        "policy": f"{m}/fifo vs measured",
                        "mean": val.get("sim_mean"),
                        "measured_mean": val.get("measured_mean"),
                        "p95": val.get("sim_p95"),
                        "measured_p95": val.get("measured_p95"),
                        "rel_err_mean": val.get("rel_err_mean"),
                        "per_request_mae_s": val.get("per_request_mae_s"),
                    }
                )
    return out


def crag_system(results: Path) -> list[dict]:
    out = []
    for cfgp in sorted(results.glob("crag_system/**/config.yaml")):
        cfg = _yaml(cfgp)
        sch = cfg.get("scheduler") or {}
        out.append(
            {
                "source": "GPU_measured_LLM_scheduling",
                "run": str(cfgp.parent),
                "scheduler_policy": sch.get("policy"),
                "grader": (cfg.get("grader") or {}).get("type"),
                "note": "vLLM 호출 순서 정책 (T5 queue 아님)",
            }
        )
    return out


def other_c2(results: Path) -> list[dict]:
    """check_memo / mode_a_ref / analysis 폴더 (참고)."""
    out = []
    for sub in ("check_memo", "mode_a_ref", "analysis", "reverify"):
        for d in sorted((results / "c2_gating" / sub).glob("*")):
            if d.is_dir():
                out.append(
                    {"kind": sub, "dir": str(d), "files": sorted(x.name for x in d.iterdir())[:12]}
                )
    return out


def find(rows: list[dict], targets: list[float], tol: float) -> list[dict]:
    hits = []
    for r in rows:
        for k in ("mean", "p95", "e2e_mean", "e2e_p95"):
            v = r.get(k)
            if not isinstance(v, (int, float)):
                continue
            for t in targets:
                if abs(v - t) <= tol * t:
                    hits.append(
                        {
                            "target": t,
                            "field": k,
                            "value": v,
                            **{
                                x: r.get(x)
                                for x in (
                                    "source",
                                    "run",
                                    "file",
                                    "cond",
                                    "cell",
                                    "policy",
                                    "mode",
                                    "concurrency",
                                    "memo",
                                    "t5_policy",
                                )
                            },
                        }
                    )
    return sorted(hits, key=lambda h: h["target"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--find", default=None, help="쉼표로 구분한 숫자 (초)")
    ap.add_argument("--tol", type=float, default=0.01, help="상대 허용 오차 (기본 1%%)")
    a = ap.parse_args(argv)
    res = Path(a.results)
    inv = {
        "c2_conds": c2_conds(res),
        "sims": sims(res),
        "crag_system": crag_system(res),
        "c2_other": other_c2(res),
    }
    if a.find:
        inv["find"] = find(
            inv["c2_conds"] + inv["sims"], [float(x) for x in a.find.split(",")], a.tol
        )
    if a.json:
        json.dump(inv, sys.stdout, indent=1, ensure_ascii=False, default=str)
        return inv
    print("## [GPU 실측] c2_gating 조건 (T5 queue 정책은 summary.json t5_service.policy)")
    print(
        "run | cond | mode | c | policy | memo | verify | bs | n | mean | p95 | thr | purpose | commit"
    )
    for r in inv["c2_conds"]:
        print(
            " | ".join(
                str(r[k]) if not isinstance(r[k], float) else f"{r[k]:.2f}"
                for k in (
                    "run",
                    "cond",
                    "mode",
                    "concurrency",
                    "t5_policy",
                    "memo",
                    "memo_verify",
                    "batch_size",
                    "n_ok",
                    "e2e_mean",
                    "e2e_p95",
                    "throughput_rps",
                    "purpose",
                    "git_commit",
                )
            )
        )
    pol = {r["t5_policy"] for r in inv["c2_conds"]}
    print(f"-> 실측 run 의 T5 queue 정책 종류: {sorted(map(str, pol))}")
    print("\n## [CPU 시뮬레이션 / 실측 trace 복사] sim_sched 결과")
    for r in inv["sims"]:
        print(
            " | ".join(
                f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in r.items()
                if k != "runs"
            )
        )
    print("\n## [LLM 스케줄링 실측] crag_system")
    for r in inv["crag_system"]:
        print(r)
    print("\n## 기타 c2 폴더")
    for r in inv["c2_other"]:
        print(r)
    if a.find:
        print(f"\n## --find {a.find} (±{a.tol:.0%})")
        for h in inv["find"]:
            print(h)
    return inv


if __name__ == "__main__":
    main()
