"""Quick Go/No-go 질문 집합: Mid workload 에서 action 비율을 유지한 작은 부분집합 (seed 고정).

Mid 집합 (make_workload_sets.py 결과의 mid.txt) 의 MODE A 판정 비율을 크기별로 최대 나머지법
(largest remainder) 으로 나눠, action 별로 seed 고정 순열의 **앞쪽** 을 뽑는다.
그래서 작은 집합은 큰
집합의 부분집합이다 (기본 q20 ⊂ q64 -> web 기록을 한 번만 만들면 된다).

    uv run python experiments/c2_gating/make_quick_sets.py \
        --mid results/c2_gating/workload_sets/s1_ratio200/mid.txt \
        --scores results/official_crag/mode_a/score/20261126_072612 --sizes 20,64 --name q1
-> results/c2_gating/workload_sets/<name>_quick/{q20.txt, q64.txt, manifest.json}
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import ACTIONS, read_jsonl  # noqa: E402

from rag.telemetry.run_meta import create_run_dir, write_new  # noqa: E402


def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """비율 유지 정수 배분 (최대 나머지법, 동률은 ACTIONS 순서)."""
    total = sum(counts.values())
    if n > total:
        raise ValueError(f"요청 {n} > 집합 {total}")
    quota = {a: n * counts.get(a, 0) / total for a in ACTIONS}
    out = {a: int(quota[a]) for a in ACTIONS}
    rest = sorted(ACTIONS, key=lambda a: (-(quota[a] - out[a]), ACTIONS.index(a)))
    for a in rest[: n - sum(out.values())]:
        out[a] += 1
    return out


def nested_subsets(
    mid: list[int], action_of: dict[int, str], sizes: list[int], seed: int
) -> tuple[dict[int, list[int]], dict]:
    counts = Counter(action_of[i] for i in mid)
    rng = random.Random(seed)
    pools = {a: rng.sample(sorted(i for i in mid if action_of[i] == a), counts[a]) for a in ACTIONS}
    sets, comps = {}, {}
    for n in sorted(sizes):
        comp = allocate(dict(counts), n)
        sets[n] = sorted(i for a in ACTIONS for i in pools[a][: comp[a]])
        comps[n] = comp
    ss = sorted(sizes)
    nested = all(set(sets[a]) <= set(sets[b]) for a, b in zip(ss, ss[1:], strict=False))
    return sets, {
        "mid_action_counts": dict(counts),
        "compositions": {str(k): v for k, v in comps.items()},
        "ratios": {str(k): {a: v[a] / k for a in ACTIONS} for k, v in comps.items()},
        "nested": nested,
        "seed": seed,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mid", required=True, help="mid.txt (make_workload_sets.py) 또는 run 의 plan.json"
    )
    ap.add_argument("--scores", required=True, help="MODE A score run")
    ap.add_argument("--sizes", default="20,64")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", required=True)
    a = ap.parse_args(argv)
    text = Path(a.mid).read_text(encoding="utf-8")
    # run.py 의 plan.json (indices) 도 받는다 (예: s1 smoke 12문항 -> 판정별 2문항)
    mid = json.loads(text)["indices"] if a.mid.endswith(".json") else [int(x) for x in text.split()]
    action_of = {int(r["index"]): r["action"] for r in read_jsonl(Path(a.scores) / "scores.jsonl")}
    sizes = [int(x) for x in a.sizes.split(",")]
    sets, info = nested_subsets(mid, action_of, sizes, a.seed)
    d = create_run_dir("c2_gating/workload_sets", "results", f"{a.name}_quick")
    for n, idx in sets.items():
        write_new(d / f"q{n}.txt", "\n".join(map(str, idx)) + "\n")
    manifest = {
        **info,
        "source_mid": a.mid,
        "scores_run": a.scores,
        "files": {str(n): str(d / f"q{n}.txt") for n in sets},
        "action_counts": {str(n): dict(Counter(action_of[i] for i in v)) for n, v in sets.items()},
        "purpose": "Quick Go/No-go (예비, 반복 1). 최종 결과용 집합 아님",
    }
    write_new(d / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"saved -> {d}")


if __name__ == "__main__":
    main()
