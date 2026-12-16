"""Vanilla RAG Fixed-K 실험 (PopQA, 기존 MODE A Vanilla RAG 와 같은 generator·prompt·평가).

기존 Vanilla RAG = experiments/official_crag/mode_a.py generate --method rag
  - 문단: rag_paragraph(passages[:10]) (" [sep] " 결합), prompt v3_2024_10, completions API (chat
    template 없음), temperature 0, top_p 1, max_tokens 100, postprocess_answer, official_match
이 스크립트는 같은 질문의 Contriever top-10 (test_popqa.txt) 을 **다시 검색하지 않고** 순서대로
앞 K 개만 넣는다 (K=10 이면 기존 RAG 와 같은 prompt). retrieval latency 는 측정하지 않는다
(재생) -> null. e2e_latency 는 retrieval 을 제외한 prompt 구성 + generation 요청 시간이다.

결과: results/prelim/fixed_k/<run_id>/
  plan.json        질문 index, K 목록, 실행 순서, warmup index (resume 시 그대로 사용)
  config.yaml / run_meta.json
  questions.jsonl  질문별 입력 정보 (문서 id / 점수 / 길이 등, 분석용)
  rows.jsonl       (질문, K) 단위 결과. incremental append. 재시도 실패 행도 남는다
  warmup.jsonl     warmup 요청 (집계 제외)
  k10_check.json   K=10 결과 vs 기존 Vanilla RAG run (같은 질문) 비교

  # smoke (5문항)
  uv run python experiments/prelim/fixed_k.py --smoke --answers $ANSWERS
  # 본 실행 (100문항, K=1,3,5,10)
  uv run python experiments/prelim/fixed_k.py --answers $ANSWERS --n 100 --ks 1,3,5,10
  # 중단 후 이어서
  uv run python experiments/prelim/fixed_k.py --answers $ANSWERS \
      --resume results/prelim/fixed_k/<run>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fk_common import (  # noqa: E402
    DEFAULT_REPO,
    REFERENCE_CONFIG,
    REFERENCE_RAG_PREDS,
    RESULTS_SUB,
    ROOT,
    build_order,
    done_keys,
    final_rows,
    load_inputs,
    read_jsonl,
    sample_indices,
    warmup_indices,
)

from rag.config import load_layered_config  # noqa: E402
from rag.crag_official import generation as offgen  # noqa: E402
from rag.eval.metrics import accuracy  # noqa: E402
from rag.llm.engine import LLMRequest  # noqa: E402
from rag.telemetry.run_meta import (  # noqa: E402
    JsonlWriter,
    collect_run_metadata,
    create_run_dir,
    write_new,
    write_run_files,
)
from rag.utils.timing import StageTimer, stopwatch  # noqa: E402

LLM_COMPARE_KEYS = ("model", "api", "temperature", "top_p", "max_tokens", "extra_body", "seed")
RETRIEVAL_NOTE = (
    "replay: 기존 Contriever top-10 (test_popqa.txt) 재사용, 검색 미수행 "
    "-> retrieval_latency=null. "
    "e2e_latency 는 검색 시간을 포함하지 않는다"
)


def _server_max_len(describe: dict) -> int | None:
    try:
        return int(describe["models"]["data"][0]["max_model_len"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def run_one(engine, item: dict, k: int, cfg: dict, retries: int, sleep=time.sleep) -> dict:
    """(질문, K) 하나 실행. 실패하면 retries 번까지 다시 시도. 마지막 실패는 error 행."""
    llm = cfg["llm"]
    passages = item["passages"][:k]
    attempts, err = 0, None
    while attempts <= retries:
        attempts += 1
        timer = StageTimer()
        try:
            with stopwatch() as sw:
                paragraph = offgen.rag_paragraph(item["passages"], n_docs=k)
                prompt = offgen.format_popqa_prompt(
                    item["question"], paragraph, cfg["prompt_version"]
                )
                with timer.stage("generation"):
                    t0 = time.perf_counter()
                    resp = engine.complete(
                        LLMRequest(prompt=prompt, kind="generate", max_tokens=llm["max_tokens"])
                    )
            pred = offgen.postprocess_answer(resp.text)
            ttft = None if resp.t_first_token is None else resp.t_first_token - t0
            max_len = cfg.get("_server_max_model_len")
            in_tok = resp.prompt_tokens
            return {
                "question_index": item["index"],
                "question_id": item["question_id"],
                "question": item["question"],
                "gold_answers": item["answers"],
                "K": k,
                "doc_positions": list(range(len(passages))),
                "doc_ids": None if item["doc_ids"] is None else item["doc_ids"][:k],
                "retrieval_scores": None
                if item["retrieval_scores"] is None
                else item["retrieval_scores"][:k],
                "doc_sha1": item["doc_sha1"][:k],
                "actual_input_doc_count": sum(1 for p in passages if p.strip()),
                "empty_doc_count": sum(1 for p in passages if not p.strip()),
                "prompt_chars": len(prompt),
                "prediction": pred,
                "raw_output": resp.text,
                "official_match": offgen.official_match(pred, item["answers"]),
                "acc_normalized": int(accuracy(pred, item["answers"])),
                "input_tokens": in_tok,
                "output_tokens": resp.completion_tokens,
                "finish_reason": resp.finish_reason,
                # client 는 prompt 를 자르지 않는다 (공식 v3 경로도 동일). 한도 초과는 오류 행
                "prompt_truncated_client": False,
                "server_max_model_len": max_len,
                "exceeds_context": None
                if (max_len is None or in_tok is None)
                else in_tok + llm["max_tokens"] > max_len,
                "retrieval_mode": "replay_top10",
                "retrieval_latency": None,
                "generation_latency": timer.totals["generation"],
                "ttft": ttft,
                "e2e_latency": sw["elapsed"],
                "e2e_includes_retrieval": False,
                "attempts": attempts,
                "error": None,
                "request_id": resp.request_id,
                "model": resp.model,
            }
        except Exception as e:  # noqa: BLE001 - 재시도 후 error 행으로 남긴다
            err = f"{type(e).__name__}: {e}"[:500]
            if attempts <= retries:
                sleep(min(2**attempts, 30))
    return {
        "question_index": item["index"],
        "question_id": item["question_id"],
        "question": item["question"],
        "gold_answers": item["answers"],
        "K": k,
        "official_match": None,
        "acc_normalized": None,
        "attempts": attempts,
        "error": err,
    }


def k10_check(run_dir: Path, ref_preds: str | Path | None, cfg: dict) -> dict:
    """K=10 결과가 기존 Vanilla RAG (MODE A generate rag) 와 비교 가능한지."""
    rows = [r for r in final_rows(run_dir) if r["K"] == 10 and r.get("error") is None]
    out: dict = {"n_k10_rows": len(rows), "reference_preds": str(ref_preds) if ref_preds else None}
    if not rows:
        out["verdict"] = "no_k10_rows"
        return out
    if not ref_preds:
        out["verdict"] = "no_reference"
        return out
    rp = Path(ref_preds)
    rp = rp if rp.is_absolute() else ROOT / rp
    if not (rp / "preds.jsonl").exists():
        out["verdict"] = "reference_missing"
        return out
    ref = {int(r["index"]): r for r in read_jsonl(rp / "preds.jsonl")}
    ref_cfg = {}
    if (rp / "config.yaml").exists():
        ref_cfg = yaml.safe_load((rp / "config.yaml").read_text(encoding="utf-8")) or {}
    rl, ml = ref_cfg.get("llm") or {}, cfg["llm"]
    out["llm_diff"] = {
        k: [rl.get(k), ml.get(k)] for k in LLM_COMPARE_KEYS if rl.get(k) != ml.get(k)
    }
    out["prompt_version"] = [
        ref_cfg.get("prompt_version") or "v3_2024_10",
        cfg["prompt_version"],
    ]
    out["reference_method"] = ref_cfg.get("method")
    same_pred = same_tok = same_match = n = 0
    diffs = []
    for r in rows:
        x = ref.get(r["question_index"])
        if x is None:
            continue
        n += 1
        same_pred += x["prediction"] == r["prediction"]
        same_tok += x.get("prompt_tokens") == r["input_tokens"]
        m_ref = offgen.official_match(x["prediction"], r["gold_answers"])
        same_match += m_ref == r["official_match"]
        if x["prediction"] != r["prediction"] and len(diffs) < 20:
            diffs.append(
                {"index": r["question_index"], "ref": x["prediction"], "new": r["prediction"]}
            )
    out.update(
        n_compared=n,
        prediction_identical=same_pred,
        prompt_tokens_identical=same_tok,
        official_match_identical=same_match,
        ref_official_match=sum(
            offgen.official_match(ref[r["question_index"]]["prediction"], r["gold_answers"])
            for r in rows
            if r["question_index"] in ref
        ),
        new_official_match=sum(r["official_match"] for r in rows if r["question_index"] in ref),
        prediction_diffs=diffs,
    )
    ok = n and same_tok == n and not out["llm_diff"] and out["reference_method"] == "rag"
    out["verdict"] = (
        "comparable_identical"
        if ok and same_pred == n
        else ("comparable_prompt_same_output_differs" if ok else "not_comparable_check_diff")
    )
    return out


def parse_ks(s: str) -> list[int]:
    ks = sorted({int(x) for x in s.replace(" ", "").split(",") if x})
    if not ks or any(k < 1 or k > 10 for k in ks):
        raise SystemExit("--ks 는 1..10 (top-10 재사용)")
    return ks


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--answers", required=True, help="Self-RAG popqa_longtail_w_gs.jsonl")
    ap.add_argument("--repo", default=str(DEFAULT_REPO))
    ap.add_argument("--config", default=REFERENCE_CONFIG, help="기존 Vanilla RAG generator 설정")
    ap.add_argument("--overlay", action="append", default=[])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--prompt-version", default="v3_2024_10")
    ap.add_argument("--n", type=int, default=100, help="표본 질문 수")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ks", default="1,3,5,10")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--order", default="shuffled", choices=["shuffled", "shuffled_k", "sequential"])
    ap.add_argument("--warmup", type=int, default=3, help="warmup 요청 수 (표본 밖, 집계 제외)")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument(
        "--no-stream",
        action="store_true",
        help="기본은 stream (TTFT 측정). 끄면 ttft=null (기존 MODE A 와 같은 전송)",
    )
    ap.add_argument("--smoke", action="store_true", help="5문항, warmup 1")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--resume", default=None, help="이어서 실행할 run 폴더")
    ap.add_argument("--reference-preds", default=REFERENCE_RAG_PREDS)
    a = ap.parse_args(argv)
    from dotenv import load_dotenv

    load_dotenv()

    items = load_inputs(a.repo, a.answers)
    if a.resume:
        run_dir = Path(a.resume)
        plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        print(f"resume {run_dir}: 저장된 plan/config 사용 (CLI 의 실험 인자는 무시)")
    else:
        if a.smoke:
            a.n, a.warmup = 5, min(a.warmup, 1)
        cfg = load_layered_config(a.config, a.overlay, a.set)
        cfg["llm"]["stream"] = not a.no_stream
        ks = parse_ks(a.ks)
        idx = sample_indices(len(items), a.n, a.seed)
        plan = {
            "n_total": len(items),
            "n": len(idx),
            "seed": a.seed,
            "ks": ks,
            "order_mode": a.order,
            "concurrency": a.concurrency,
            "indices": idx,
            "order": build_order(idx, ks, a.order, a.seed),
            "warmup_indices": warmup_indices(len(items), idx, a.warmup, a.seed),
            "smoke": a.smoke,
        }
        cfg.update(
            experiment="prelim_fixed_k",
            prompt_version=a.prompt_version,
            seed=a.seed,
            fixed_k={k: v for k, v in plan.items() if k not in ("indices", "order")},
            retrieval={"mode": "replay_top10", "note": RETRIEVAL_NOTE},
            reference_preds=a.reference_preds,
            answers=a.answers,
            repo=a.repo,
        )
        rid = a.run_id or (("smoke_" if a.smoke else "") + time.strftime("%Y%m%d_%H%M%S"))
        run_dir = create_run_dir(RESULTS_SUB, "results", rid)  # 이미 있으면 실패 (덮어쓰지 않음)

    from rag.crag_official.completion_engine import build_generator_engine

    engine = build_generator_engine(cfg["llm"])
    desc = engine.describe()
    cfg["_server_max_model_len"] = _server_max_len(desc)
    try:
        served = desc["models"]["data"][0]["id"]
    except (KeyError, IndexError, TypeError):
        served = None
    if served is not None and served != cfg["llm"]["model"]:
        raise SystemExit(f"서버 모델 {served} != config llm.model {cfg['llm']['model']}")
    if not a.resume:
        write_new(run_dir / "plan.json", json.dumps(plan, indent=1))
        sel = [items[i] for i in plan["indices"]]
        n_ctx = sum(1 for x in sel if x["doc_ids"] is not None)
        write_run_files(
            run_dir,
            {k: v for k, v in cfg.items() if not k.startswith("_")},
            collect_run_metadata(
                cfg,
                {"generator": engine},
                {
                    "server_max_model_len": cfg["_server_max_model_len"],
                    "doc_id_score_available": f"{n_ctx}/{len(sel)}",
                    "retrieval_note": RETRIEVAL_NOTE,
                },
            ),
        )
        qw = JsonlWriter(run_dir / "questions.jsonl")
        for x in sel:
            qw.write(
                {
                    "question_index": x["index"],
                    "question_id": x["question_id"],
                    "question": x["question"],
                    "gold_answers": x["answers"],
                    "doc_ids": x["doc_ids"],
                    "retrieval_scores": x["retrieval_scores"],
                    "ctx_alignment": x["ctx_alignment"],
                    "doc_sha1": x["doc_sha1"],
                    "doc_words": [len(p.split()) for p in x["passages"]],
                    "doc_chars": [len(p) for p in x["passages"]],
                    "question_words": len(x["question"].split()),
                }
            )

    # warmup (집계 제외)
    ww = JsonlWriter(run_dir / "warmup.jsonl")
    for i in plan["warmup_indices"]:
        r = run_one(engine, items[i], max(plan["ks"]), cfg, a.retries)
        ww.write({**r, "warmup": True, "resumed": bool(a.resume)})
        print(f"warmup index {i}: {r.get('generation_latency')} err={r.get('error')}")

    done = done_keys(run_dir)
    todo = [tuple(p) for p in plan["order"] if tuple(p) not in done]
    total = len(plan["order"])
    print(f"{len(done)}/{total} 완료, 남은 {len(todo)} (concurrency {plan['concurrency']})")
    out = JsonlWriter(run_dir / "rows.jsonl")
    pos = {tuple(p): n for n, p in enumerate(plan["order"])}
    t_start = time.perf_counter()
    n_done = n_err = 0

    def task(pair):
        i, k = pair
        r = run_one(engine, items[i], k, cfg, a.retries)
        r["order_pos"] = pos[pair]
        r["concurrency"] = plan["concurrency"]
        r["run_id"] = run_dir.name
        r["prompt_version"] = cfg["prompt_version"]
        r["t_wall_end"] = time.time()
        return r

    with ThreadPoolExecutor(max_workers=plan["concurrency"]) as ex:
        futs = [ex.submit(task, p) for p in todo]
        for f in as_completed(futs):
            r = f.result()
            out.write(r)
            n_done += 1
            n_err += r["error"] is not None
            el = time.perf_counter() - t_start
            eta = el / n_done * (len(todo) - n_done)
            print(
                f"[{len(done) + n_done}/{total}] idx={r['question_index']} K={r['K']} "
                f"match={r['official_match']} gen={r.get('generation_latency') or 0:.2f}s "
                f"err={n_err} elapsed={el / 60:.1f}m eta={eta / 60:.1f}m",
                flush=True,
            )
    chk = k10_check(run_dir, cfg.get("reference_preds"), cfg)
    (run_dir / "k10_check.json").write_text(
        json.dumps(chk, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in chk.items() if k != "prediction_diffs"}, ensure_ascii=False))
    fin = final_rows(run_dir)
    n_fail = sum(1 for r in fin if r.get("error"))
    print(f"saved -> {run_dir}  (rows {len(fin)}/{total}, 실패 {n_fail}: --resume 으로 재시도)")
    return run_dir


if __name__ == "__main__":
    main()
