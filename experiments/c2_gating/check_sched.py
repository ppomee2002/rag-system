"""T5 정책 / memo bypass / fixed-arrival run 의 통과 판정 (CPU, 서버 스크립트의 gate).

    uv run python experiments/c2_gating/check_sched.py <run_dir> \
        [--baseline <run_dir>] [--arrivals arrivals.json] \
        [--expect-policy hrrn] [--expect-bypass 1] [--adm-max 0.5] [--require-all-actions]
-> <run_dir>/sched_check.{json,md} (이미 있으면 그 결과를 다시 출력, 덮어쓰지 않음). 실패 시 exit 1.

판정 (조건마다, 실패 1 개라도 있으면 FAIL):
  오류 0 / 요청 수, 누수 (leak.ok), generation 선행 조건,
  B·Cbn 의 Correct external 0·판정 전 submit 0, 정책·bypass 설정 = 기대값,
  bypass job 성질 (internal_refine, forward 0, busy 0), 비 FIFO 의 sched_key,
  run 내 동일성 (action / evidence / prompt), MODE A score run 판정 일치 (reference 가 있을 때),
  --baseline: 같은 index·mode 의 action / scores (|diff| <= --score-tol) / evidence / prompt 일치,
  fixed-arrival: 투입 순서 = 예정 순서, admission delay max <= --adm-max,
                 예정 시각 = offset x scale, arrival 파일 sha256 일치,
                 판정 = arrival 파일의 측정 판정 (action_measured).
  --require-all-actions: 세 판정 모두 실행. --require-smoke-check: smoke_check.py all_ok.
참고 (판정 제외): prediction 일치 (vLLM batching), smoke_check.py (옵션 없을 때), n_bypassed.
결과 파일: sched_check.json / sched_check.md / sched_check.status (PASS|FAIL 한 줄, 셸 스크립트용).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from c2_data import read_jsonl  # noqa: E402

ACTIONS = ("correct", "ambiguous", "incorrect")
POLICY_NAME = {"fifo": "per_job_fifo", "sjf": "sjf:r", "hrrn": "hrrn:r"}  # dag 는 alpha 포함


def load(rd: Path) -> dict:
    s = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    conds = {}
    for d in sorted((rd / "conds").iterdir()):
        cs = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        conds[d.name] = {
            "summary": cs,
            "rows": [r for r in read_jsonl(d / "queries.jsonl") if not r.get("warmup")],
            "jobs": read_jsonl(d / "t5_jobs.jsonl"),
        }
    plan = json.loads((rd / "plan.json").read_text(encoding="utf-8"))
    return {"dir": str(rd), "summary": s, "conds": conds, "plan": plan}


def _policy_ok(name: str, want: str, alpha: float) -> bool:
    if want == "dag":
        return name == f"dag{alpha:g}:r"
    return name == POLICY_NAME[want]


def check(
    rd: Path,
    baseline: Path | None = None,
    arrivals: Path | None = None,
    expect_policy: str | None = None,
    expect_bypass: bool | None = None,
    dag_alpha: float = 0.1,
    adm_max: float = 0.5,
    score_tol: float = 1e-5,
    require_all_actions: bool = False,
    require_smoke_check: bool = False,
) -> dict:
    run = load(rd)
    res: list[dict] = []
    info: dict = {}

    def add(name, ok, detail=None):
        res.append({"check": name, "ok": bool(ok), "detail": detail})

    arr = None
    if arrivals is not None:
        from make_arrivals import load_arrivals

        arr = load_arrivals(arrivals)
    base_rows: dict = {}
    if baseline is not None:
        b = load(baseline)
        for c in b["conds"].values():
            m = c["summary"]["cond"]["mode"]
            for r in c["rows"]:
                if not r.get("error"):
                    base_rows.setdefault((m, r["index"]), r)
        info["baseline"] = str(baseline)

    for cid, c in run["conds"].items():
        s, rows, jobs = c["summary"], c["rows"], c["jobs"]
        mode = s["cond"]["mode"]
        n_exp = len(run["plan"]["indices"])
        add(
            f"[{cid}] 오류 0, 요청 {n_exp} 개",
            s["n_errors"] == 0 and len(rows) == n_exp,
            {"n": len(rows), "errors": s["errors"]},
        )
        missing = [a for a in ACTIONS if not s["action_counts"].get(a)]
        if require_all_actions:
            add(f"[{cid}] 세 판정 모두 실행", not missing, s["action_counts"])
        info.setdefault("action_counts", {})[cid] = s["action_counts"]
        add(f"[{cid}] 누수 없음 (leak.ok)", s["leak"]["ok"], s["leak"])
        gp = s["generation_precondition"]
        add(
            f"[{cid}] correction 완료 후 generation (전 요청)",
            gp["n_checked"] == s["n_ok"] and gp["n_violations"] == 0,
            gp,
        )
        if mode in ("B", "Cbn"):
            ce = s["correct_external_refine"]
            add(
                f"[{cid}] Correct external refine 0, 판정 전 external submit 0",
                ce["n_jobs_submitted"] == 0 and s["external_submit_before_decision"] == 0,
                {"correct_external_refine": ce, "early": s["external_submit_before_decision"]},
            )
        t5 = s["t5_service"]
        if expect_policy is not None:
            add(
                f"[{cid}] 정책 = {expect_policy}",
                _policy_ok(t5["policy"], expect_policy, dag_alpha),
                t5["policy"],
            )
        if expect_bypass is not None:
            add(
                f"[{cid}] memo_bypass = {expect_bypass}",
                bool(t5.get("memo_bypass")) == expect_bypass,
                t5.get("memo_bypass"),
            )
        byp = [j for j in jobs if j.get("bypassed")]
        bad = [
            j["job_id"]
            for j in byp
            if j["kind"] != "internal_refine" or j["n_forward"] or j["busy_s"]
        ]
        add(
            f"[{cid}] bypass job = internal_refine, forward 0, busy 0"
            + ("" if t5.get("memo_bypass") else " (bypass off -> 0 개)"),
            not bad and (t5.get("memo_bypass") or not byp),
            {"n_bypassed": len(byp), "bad": bad[:10]},
        )
        info.setdefault("n_bypassed", {})[cid] = len(byp)
        add(
            f"[{cid}] memo mismatch 0",
            s["t5"]["memo_mismatch"] == 0,
            {k: s["t5"][k] for k in ("memo_hits", "memo_mismatch")},
        )
        if t5["policy"] != "per_job_fifo":
            nokey = [
                j["job_id"]
                for j in jobs
                if j["status"] == "done"
                and not j.get("bypassed")
                and j["n_pairs"]
                and j.get("sched_key") is None
            ]
            add(f"[{cid}] 정책 key 기록 (queue job 전부)", not nokey, nokey[:10])
        # ---- baseline 과 같은 index 비교
        if base_rows:
            mism = defaultdict(list)
            max_sd, n_cmp, n_exact = 0.0, 0, 0
            for r in rows:
                br = base_rows.get((mode, r["index"]))
                if br is None or r.get("error"):
                    continue
                n_cmp += 1
                for k in ("action", "evidence_id", "evidence_sha16", "prompt_sha16"):
                    if r[k] != br[k]:
                        mism[k].append(r["index"])
                if len(r["scores"]) != len(br["scores"]):
                    mism["scores_len"].append(r["index"])
                    continue
                sd = max(
                    (abs(x - y) for x, y in zip(r["scores"], br["scores"], strict=True)),
                    default=0.0,
                )
                max_sd = max(max_sd, sd)
                n_exact += r["scores"] == br["scores"]
                if sd > score_tol:
                    mism["scores"].append(r["index"])
            add(
                f"[{cid}] baseline 과 판정·score·evidence·prompt 일치 ({n_cmp} 문항)",
                n_cmp == len(rows) and not mism,
                {
                    "n_compared": n_cmp,
                    "mismatch": dict(mism),
                    "max_score_abs_diff": max_sd,
                    "n_scores_bit_identical": n_exact,
                },
            )
        # ---- fixed-arrival
        fa = s.get("arrival")
        if arr is not None:
            add(f"[{cid}] fixed-arrival 조건", fa is not None, s["cond"])
        if fa is not None:
            scale = s["cond"]["arrival_scale"]
            add(f"[{cid}] 투입 순서 = 예정 순서", fa["dispatch_order_matches_schedule"])
            add(f"[{cid}] 투입 수 = 요청 수", fa["n_dispatched"] == len(rows), fa["n_dispatched"])
            amax = fa["admission_delay_s"]["max"]
            add(
                f"[{cid}] admission delay max <= {adm_max}s",
                amax is not None and amax <= adm_max,
                fa["admission_delay_s"],
            )
            add(f"[{cid}] concurrency 제한 없음", fa["concurrency_limit"] is None)
            info.setdefault("admission_delay", {})[cid] = fa["admission_delay_s"]
            info.setdefault("max_in_flight", {})[cid] = fa["max_in_flight"]
            if arr is not None:
                add(
                    f"[{cid}] arrival 파일 sha256 일치",
                    fa["arrival_sha256"] == arr["sha256"],
                    {"run": fa["arrival_sha256"], "file": arr["sha256"]},
                )
                want = {x["index"]: x for x in arr["arrivals"]}
                bad_t, bad_a = [], []
                for r in rows:
                    a = r.get("arrival") or {}
                    x = want.get(r["index"])
                    if (
                        x is None
                        or a.get("seq") != x["seq"]
                        or abs(a.get("t_scheduled", -1) - x["offset_s"] * scale) > 1e-9
                    ):
                        bad_t.append(r["index"])
                    elif x.get("action_measured") and r.get("action") != x["action_measured"]:
                        bad_a.append(
                            {
                                "index": r["index"],
                                "run": r.get("action"),
                                "trace": x["action_measured"],
                            }
                        )
                add(f"[{cid}] 요청 순서·예정 시각 = arrival 파일", not bad_t, bad_t[:10])
                add(f"[{cid}] 판정 = 원 trace 판정 (action_measured)", not bad_a, bad_a[:10])
    ident = run["summary"]["identity"]
    for k in ("action", "evidence_id", "evidence_sha16", "prompt_sha16"):
        add(f"run 내 조건 간 {k} 일치", ident["all_identical"][k], ident["n_mismatch"][k])
    info["prediction_mismatch_in_run"] = ident["n_mismatch"]["prediction"]
    for cid, r in (run["summary"].get("reference") or {}).items():
        if "action_mismatch" in r:
            add(
                f"[{cid}] MODE A score run 판정 일치",
                r["action_mismatch"] == 0,
                {k: r.get(k) for k in ("action_mismatch", "max_score_abs_diff")},
            )
    try:
        from smoke_check import check as smoke

        sc = smoke(rd)
        info["smoke_check_all_ok"] = sc["all_ok"]
        info["smoke_check_failed"] = [x["check"] for x in sc["checks"] if not x["ok"]][:20]
    except Exception as e:  # noqa: BLE001 - 참고 정보
        info["smoke_check_error"] = repr(e)[:300]
    if require_smoke_check:
        add(
            "smoke_check.py all_ok",
            info.get("smoke_check_all_ok") is True,
            info.get("smoke_check_failed") or info.get("smoke_check_error"),
        )
    return {"run": str(rd), "ok": all(r["ok"] for r in res), "checks": res, "info": info}


def render(rep: dict) -> str:
    L = [f"# sched_check: {'PASS' if rep['ok'] else 'FAIL'}", "", f"run: `{rep['run']}`", ""]
    for r in rep["checks"]:
        L.append(f"- {'OK  ' if r['ok'] else 'FAIL'} {r['check']}")
    L += [
        "",
        "## 참고 (판정 제외)",
        "",
        "```",
        json.dumps(rep["info"], indent=1, default=str),
        "```",
    ]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--arrivals", default=None)
    ap.add_argument("--expect-policy", choices=["fifo", "sjf", "hrrn", "dag"], default=None)
    ap.add_argument("--expect-bypass", type=int, choices=[0, 1], default=None)
    ap.add_argument("--dag-alpha", type=float, default=0.1)
    ap.add_argument("--adm-max", type=float, default=0.5)
    ap.add_argument("--score-tol", type=float, default=1e-5)
    ap.add_argument("--require-all-actions", action="store_true")
    ap.add_argument(
        "--require-smoke-check", action="store_true", help="smoke_check.py all_ok 도 판정"
    )
    a = ap.parse_args(argv)
    rd = Path(a.run_dir)
    out = rd / "sched_check.json"
    if out.exists():  # 덮어쓰지 않음: 기존 판정을 그대로 쓴다
        rep = json.loads(out.read_text(encoding="utf-8"))
        print(f"(기존 판정) {'PASS' if rep['ok'] else 'FAIL'} {rd}")
        return 0 if rep["ok"] else 1
    rep = check(
        rd,
        Path(a.baseline) if a.baseline else None,
        Path(a.arrivals) if a.arrivals else None,
        a.expect_policy,
        None if a.expect_bypass is None else bool(a.expect_bypass),
        a.dag_alpha,
        a.adm_max,
        a.score_tol,
        a.require_all_actions,
        a.require_smoke_check,
    )
    rep["args"] = vars(a)
    with open(out, "x", encoding="utf-8") as f:
        f.write(json.dumps(rep, indent=2, ensure_ascii=False, default=str))
    with open(rd / "sched_check.md", "x", encoding="utf-8") as f:
        f.write(render(rep))
    with open(rd / "sched_check.status", "x", encoding="utf-8") as f:  # 셸 스크립트가 읽는 한 줄
        f.write("PASS\n" if rep["ok"] else "FAIL\n")
    print(("PASS " if rep["ok"] else "FAIL ") + str(rd))
    for r in rep["checks"]:
        if not r["ok"]:
            print(f"  - {r['check']}: {json.dumps(r['detail'], default=str)[:300]}")
    i = rep["info"]
    print(f"  n_bypassed={i.get('n_bypassed')} smoke_check_all_ok={i.get('smoke_check_all_ok')}")
    if "admission_delay" in i:
        print(f"  admission_delay_max={ {k: v['max'] for k, v in i['admission_delay'].items()} }")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
