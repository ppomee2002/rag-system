"""Fixed-arrival run 비교 (CPU): 정책·bypass 별 run 을 같은 (mode, scale) 셀끼리 비교.

    uv run python experiments/c2_gating/arrival_report.py <fifo_bypass_run> <sjf_run> <hrrn_run> \
        <dag_run> --name htmlp_q1_fa_policies
-> results/c2_gating/analysis/<name>/{arrival_report.md, arrival_report.json} (이미 있으면 실패)

첫 run 이 기준 (보통 FIFO + memo bypass). 모든 run 은 같은 arrival 파일 (sha256) 이어야 한다
(= 같은 요청 순서·도착 시각). 지표:
  e2e(sched)  종료 - 예정 도착 (sim 의 e2e 기준)       e2e(exec)  pipeline 시작 -> 종료
  admission   실제 투입 - 예정 도착                     throughput = 완료 수 / makespan
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import read_jsonl  # noqa: E402
from c2_metrics import mean, pct  # noqa: E402

ROOT = HERE.parents[1]
STATS = ("mean", "p50", "p95", "p99", "max")


def load_run(rd: str) -> dict:
    cells = {}
    meta = None
    for d in sorted((Path(rd) / "conds").iterdir()):
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        if "arrival" not in s:
            raise SystemExit(f"{d}: closed-loop 조건 (fixed-arrival run 만)")
        key = (s["cond"]["mode"], float(s["cond"]["arrival_scale"]), int(s["cond"]["rep"]))
        rows = [r for r in read_jsonl(d / "queries.jsonl") if not r.get("warmup")]
        cells[key] = {"summary": s, "rows": rows}
        t5 = s["t5_service"]
        m = (t5["policy"], t5.get("memo_bypass", False), s["arrival"]["arrival_sha256"])
        if meta is not None and meta != m:
            raise SystemExit(f"{rd}: 조건마다 정책/arrival 이 다름 {meta} != {m}")
        meta = m
    return {
        "dir": str(rd),
        "label": f"{meta[0]}{'+bypass' if meta[1] else ''}",
        "arrival_sha256": meta[2],
        "cells": cells,
    }


def _rel(a, b):
    return None if a is None or b in (None, 0) else (a - b) / b


def compare(runs: list[dict]) -> dict:
    shas = {r["arrival_sha256"] for r in runs}
    if len(shas) != 1:
        raise SystemExit(f"arrival 파일이 run 마다 다름: {shas}")
    base = runs[0]
    out = {"baseline": base["label"], "arrival_sha256": shas.pop(), "cells": {}}
    for key in sorted(base["cells"]):
        per = {}
        b_rows = {r["index"]: r for r in base["cells"][key]["rows"] if not r.get("error")}
        for run in runs:
            c = run["cells"].get(key)
            if c is None:
                continue
            fa = c["summary"]["arrival"]
            rows = {r["index"]: r for r in c["rows"] if not r.get("error")}
            paired = [
                rows[i]["arrival"]["e2e_from_scheduled"]
                - b_rows[i]["arrival"]["e2e_from_scheduled"]
                for i in rows
                if i in b_rows
            ]
            bfa = base["cells"][key]["summary"]["arrival"]
            per[run["label"]] = {
                "dir": run["dir"],
                "e2e_sched": {k: fa["e2e_from_scheduled"][k] for k in STATS},
                "e2e_exec": {k: fa["e2e_exec"][k] for k in STATS},
                "admission_delay_max": fa["admission_delay_s"]["max"],
                "throughput_rps": fa["throughput_rps"],
                "makespan_s": fa["makespan_s"],
                "max_in_flight": fa["max_in_flight"],
                "by_action_e2e_sched": {
                    a: {k: v["e2e_from_scheduled"][k] for k in ("mean", "p95")}
                    for a, v in fa["by_action"].items()
                },
                "vs_baseline": {
                    "mean_rel": _rel(
                        fa["e2e_from_scheduled"]["mean"], bfa["e2e_from_scheduled"]["mean"]
                    ),
                    "p95_rel": _rel(
                        fa["e2e_from_scheduled"]["p95"], bfa["e2e_from_scheduled"]["p95"]
                    ),
                    "paired_diff_mean_s": mean(paired),
                    "paired_diff_p50_s": pct(paired, 0.5),
                    "n_paired": len(paired),
                },
            }
        out["cells"][f"{key[0]}/x{key[1]:g}/r{key[2]}"] = per
    return out


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def pc(x):
    return "-" if x is None else f"{100 * x:+.1f}%"


def render(data: dict) -> str:
    L = [
        "# Fixed-arrival 정책 비교",
        "",
        f"기준: **{data['baseline']}**, arrival sha256 `{data['arrival_sha256'][:16]}`",
        "",
        "e2e(sched) = 종료 - 예정 도착 / e2e(exec) = pipeline 시작 -> 종료. mock run 의 값은 "
        "latency 로 쓰지 않는다.",
        "",
    ]
    for cell, per in data["cells"].items():
        L += [
            f"## {cell}",
            "",
            "| 정책 | mean | p50 | p95 | p99 | max | exec mean | exec p95 | adm max | thr/s | "
            "makespan | in-flight | Δmean | Δp95 |",
            "|---|" + "---:|" * 14,
        ]
        for lab, v in per.items():
            e, x = v["e2e_sched"], v["e2e_exec"]
            L.append(
                f"| {lab} | {f(e['mean'])} | {f(e['p50'])} | {f(e['p95'])} | {f(e['p99'])} | "
                f"{f(e['max'])} | {f(x['mean'])} | {f(x['p95'])} | "
                f"{f(v['admission_delay_max'], 4)} | {f(v['throughput_rps'])} | "
                f"{f(v['makespan_s'])} | {v['max_in_flight']} | "
                f"{pc(v['vs_baseline']['mean_rel'])} | {pc(v['vs_baseline']['p95_rel'])} |"
            )
        L += ["", "분기별 e2e(sched) mean / p95:", ""]
        for lab, v in per.items():
            s = ", ".join(
                f"{a} {f(d['mean'])}/{f(d['p95'])}" for a, d in v["by_action_e2e_sched"].items()
            )
            L.append(f"- {lab}: {s}")
        L.append("")
    return "\n".join(L)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--output-dir", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    data = compare([load_run(r) for r in a.runs])
    out = Path(a.output_dir) / "c2_gating" / "analysis" / a.name
    out.mkdir(parents=True, exist_ok=False)
    with open(out / "arrival_report.json", "x", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2, ensure_ascii=False))
    with open(out / "arrival_report.md", "x", encoding="utf-8") as fh:
        fh.write(render(data))
    print(f"saved -> {out}")
    return out


if __name__ == "__main__":
    main()
