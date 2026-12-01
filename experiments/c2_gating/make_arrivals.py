"""기존 closed-loop trace 의 한 셀 (기본 B / c16) 에서 요청 순서와 도착 시각을 뽑는다 (CPU).

Fixed-arrival 정의 (sim_arrival.py 의 FixedArrivalSim 과 같음):
  specs = build_specs(cell) 를 t_start 로 정렬, origin = 첫 요청 t_start,
  요청 k 의 예정 도착 = max(0, (t_start_k - origin) x arrival_scale).
  이전 요청의 완료와 무관하게 예정 시각에 투입 (동시 실행 수 제한 없음).
여기서는 scale 을 곱하기 전 offset (= t_start - origin) 만 저장하고, scale 은 run.py
(--arrival-scales) 가 곱한다. 모든 정책·mode 가 같은 파일을 쓰면 요청 순서와 도착 시각이 같다.

    uv run python experiments/c2_gating/make_arrivals.py \
        results/c2_gating/controlled_replay/quick/htmlp_q1_c16_q32 --mode B --concurrency 16 \
        --name htmlp_q1_B_c16
-> results/c2_gating/arrivals/<name>/arrivals.json (이미 있으면 실패, 덮어쓰지 않음)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ROOT = HERE.parents[1]
VERSION = "arrivals.v1"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def extract(run_dir: str, mode: str = "B", concurrency: int = 16) -> dict:
    # run.py 는 load_arrivals 만 쓰므로 분석 모듈은 여기서만 import
    from quick_report import load_cells
    from sim_sched import build_specs

    cells = load_cells([run_dir])
    key = (mode, int(concurrency))
    if key not in cells:
        raise SystemExit(f"셀 {key} 없음. 있는 셀: {sorted(cells)}")
    cell = cells[key]
    specs, _ = build_specs(cell, mode)
    specs = sorted(specs, key=lambda s: s.t_start)  # FixedArrivalSim.run 과 같은 정렬 (stable)
    if not specs:
        raise SystemExit("요청 없음")
    origin = specs[0].t_start
    n_err = sum(1 for r in cell["rows"] if r.get("error"))
    qpath = Path(cell["dir"]) / "queries.jsonl"
    return {
        "version": VERSION,
        "definition": "offset = t_start - origin (첫 요청). 예정 도착 = max(0, offset x scale)",
        "source": {
            "run_dir": str(run_dir),
            "cell_dir": cell["dir"],
            "mode": mode,
            "concurrency": int(concurrency),
            "queries_sha256": sha256_file(qpath),
            "n_error_rows_excluded": n_err,
            "cond_id": cell["summary"]["cond"].get("cond_id"),
        },
        "origin_t_start": origin,
        "n": len(specs),
        "arrivals": [
            {
                "seq": k,
                "request_id": s.rid,
                "index": s.index,
                "t_start_measured": s.t_start,
                "offset_s": max(0.0, s.t_start - origin),
                "action_measured": s.action,
            }
            for k, s in enumerate(specs)
        ],
    }


def load_arrivals(path: str | Path) -> dict:
    a = json.loads(Path(path).read_text(encoding="utf-8"))
    if a.get("version") != VERSION:
        raise SystemExit(f"arrival 파일 version {a.get('version')} != {VERSION}")
    arr = a["arrivals"]
    if [x["seq"] for x in arr] != list(range(len(arr))):
        raise SystemExit("arrival seq 가 0..n-1 순서가 아님")
    if any(b["offset_s"] < x["offset_s"] for x, b in zip(arr, arr[1:], strict=False)):
        raise SystemExit("arrival offset 이 정렬되어 있지 않음")
    idx = [x["index"] for x in arr]
    if len(set(idx)) != len(idx):
        raise SystemExit("arrival index 중복")
    a["sha256"] = sha256_file(Path(path))
    a["path"] = str(path)
    return a


def scheduled_offsets(arrivals: dict, scale: float) -> list[float]:
    if scale < 0:
        raise ValueError("arrival_scale >= 0")
    return [max(0.0, x["offset_s"] * scale) for x in arrivals["arrivals"]]


def subset(path: str | Path, first: int) -> dict:
    """기존 arrival 파일의 앞 N 개 (도착 순서·offset 그대로). 소수 요청 smoke 용."""
    a = load_arrivals(path)
    if not 0 < first <= a["n"]:
        raise SystemExit(f"--first 1..{a['n']} (got {first})")
    arr = a["arrivals"][:first]
    return {
        "version": VERSION,
        "definition": a["definition"],
        "source": {
            **a["source"],
            "subset_of": str(path),
            "subset_of_sha256": a["sha256"],
            "subset_first": first,
        },
        "origin_t_start": a["origin_t_start"],
        "n": len(arr),
        "arrivals": arr,
    }


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?", help="closed-loop trace run (--subset-of 이면 생략)")
    ap.add_argument("--mode", default="B")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--subset-of", default=None, help="기존 arrivals.json 에서 앞 --first 개만")
    ap.add_argument("--first", type=int, default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--output-dir", default=str(ROOT / "results"))
    a = ap.parse_args(argv)
    if a.subset_of:
        if a.run_dir or a.first is None:
            raise SystemExit("--subset-of 는 --first 와 함께, run_dir 없이")
        data = subset(a.subset_of, a.first)
    else:
        if not a.run_dir or a.first is not None:
            raise SystemExit("run_dir 필요 (--first 는 --subset-of 전용)")
        data = extract(a.run_dir, a.mode, a.concurrency)
    out = Path(a.output_dir) / "c2_gating" / "arrivals" / a.name
    out.mkdir(parents=True, exist_ok=False)  # 기존 결과 덮어쓰기 금지
    p = out / "arrivals.json"
    with open(p, "x", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, ensure_ascii=False))
    offs = [x["offset_s"] for x in data["arrivals"]]
    acts: dict = {}
    for x in data["arrivals"]:
        acts[x["action_measured"]] = acts.get(x["action_measured"], 0) + 1
    print(f"{data['n']} arrivals, span {offs[-1]:.3f}s, actions {acts} -> {p}")
    return p


if __name__ == "__main__":
    main()
