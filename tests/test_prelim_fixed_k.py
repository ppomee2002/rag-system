"""experiments/prelim/fixed_k.py (Fixed-K Vanilla RAG) mock 테스트. GPU / 서버 없음."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from rag.llm.engine import LLMResponse

PRELIM = Path(__file__).resolve().parents[1] / "experiments" / "prelim"


def _load(name):
    sys.path.insert(0, str(PRELIM))
    spec = importlib.util.spec_from_file_location(name, PRELIM / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_data(tmp: Path, n: int = 20, with_ctxs: bool = True):
    d = tmp / "repo" / "data" / "popqa"
    d.mkdir(parents=True)
    lines, srcs, ans = [], [], []
    for i in range(n):
        q = f"Who is person {i}?"
        docs = [f"doc {k} about {i} ANS{i}" if k == 2 else f"doc {k} about {i}" for k in range(10)]
        docs[8] = ""
        lines += [f"{q} [SEP] {p}" for p in docs]
        srcs.append(q)
        row = {"id": 1000 + i, "question": q, "answers": [f"ANS{i}"]}
        if with_ctxs:
            row["ctxs"] = [
                {"id": f"w{i}_{k}", "title": "t", "text": p, "score": str(2.0 - 0.1 * k)}
                for k, p in enumerate(docs)
            ]
        ans.append(row)
    (d / "test_popqa.txt").write_text("\n".join(lines), encoding="utf-8")
    (d / "sources").write_text("\n".join(srcs), encoding="utf-8")
    af = tmp / "answers.jsonl"
    af.write_text("\n".join(json.dumps(r) for r in ans), encoding="utf-8")
    return tmp / "repo", af


class FakeEngine:
    """prompt 에 정답 문자열이 있으면 그것을 답한다 (K>=3 이면 정답)."""

    name = "fake"
    model = "meta-llama/Llama-2-7b-hf"

    def __init__(self, fail_first: int = 0):
        self.calls = 0
        self.fail_first = fail_first

    def complete(self, req):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise RuntimeError("boom")
        import re

        m = re.search(r"ANS\d+", req.prompt.split("Instruction:")[0])
        text = f" {m.group(0)}\n" if m else " unknown\n"
        r = LLMResponse(text=text, engine="fake", model=self.model)
        r.prompt_tokens = len(req.prompt.split())
        r.completion_tokens = 2
        r.finish_reason = "stop"
        r.t_first_token = None
        return r

    def describe(self):
        return {"models": {"data": [{"id": self.model, "max_model_len": 4096}]}}


@pytest.fixture
def env(tmp_path, monkeypatch):
    repo, af = make_data(tmp_path)
    fk = _load("fixed_k")
    import rag.crag_official.completion_engine as ce

    eng = FakeEngine()
    monkeypatch.setattr(ce, "build_generator_engine", lambda cfg: eng)
    monkeypatch.setattr(fk, "create_run_dir", lambda sub, out, rid: _mk(tmp_path, sub, rid))
    return fk, repo, af, tmp_path, eng


def _mk(tmp, sub, rid):
    p = tmp / "results" / sub / rid
    p.mkdir(parents=True, exist_ok=False)
    return p


def _args(repo, af, *extra):
    return ["--answers", str(af), "--repo", str(repo), "--reference-preds", "", *extra]


def test_inputs_ctx_alignment(tmp_path):
    repo, af = make_data(tmp_path)
    c = _load("fk_common")
    items = c.load_inputs(repo, af)
    assert items[0]["doc_ids"][0] == "w0_0" and items[0]["retrieval_scores"][0] == 2.0
    assert items[0]["ctx_alignment"][8] == "empty_both"
    repo2, af2 = make_data(tmp_path / "b", with_ctxs=False)
    assert c.load_inputs(repo2, af2)[0]["doc_ids"] is None  # 없으면 null (만들지 않음)


def test_order_and_sample_deterministic():
    c = _load("fk_common")
    a = c.sample_indices(1399, 100, 42)
    assert a == c.sample_indices(1399, 100, 42) and len(set(a)) == 100
    o = c.build_order(a[:5], [1, 3, 5, 10], "shuffled", 42)
    assert sorted(o) == sorted((i, k) for i in a[:5] for k in [1, 3, 5, 10])
    assert o == c.build_order(a[:5], [1, 3, 5, 10], "shuffled", 42)
    w = c.warmup_indices(1399, a, 3, 42)
    assert not set(w) & set(a)


def test_run_smoke_rows_and_resume(env):
    fk, repo, af, tmp, eng = env
    d = fk.main(_args(repo, af, "--smoke", "--run-id", "s1"))
    rows = [json.loads(x) for x in (d / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5 * 4
    by = {(r["question_index"], r["K"]): r for r in rows}
    qids = {k: {i for (i, kk) in by if kk == k} for k in (1, 3, 5, 10)}
    assert qids[1] == qids[3] == qids[5] == qids[10]  # 조건별 같은 질문
    for (_, k), r in by.items():
        assert r["retrieval_latency"] is None and r["e2e_includes_retrieval"] is False
        assert r["official_match"] == (1 if k >= 3 else 0)
        assert len(r["doc_ids"]) == k and r["prompt_truncated_client"] is False
        assert r["ttft"] is None  # fake 엔진은 first token 시각이 없음 -> null
    r10 = next(r for r in rows if r["K"] == 10)
    assert r10["actual_input_doc_count"] == 9 and r10["empty_doc_count"] == 1
    assert len((d / "warmup.jsonl").read_text().splitlines()) == 1
    # resume: 남은 것이 없으면 새 요청 없음
    n = eng.calls
    fk.main(_args(repo, af, "--resume", str(d)))
    assert eng.calls - n == 1  # warmup 만
    # 덮어쓰기 방지
    with pytest.raises(FileExistsError):
        fk.main(_args(repo, af, "--smoke", "--run-id", "s1"))


def test_retry_and_failed_rows_resumed(env):
    fk, repo, af, tmp, eng = env
    eng.fail_first = 4  # warmup 1 시도 실패 + 재시도 ...
    fk.time.sleep = lambda s: None
    d = fk.main(_args(repo, af, "--smoke", "--warmup", "0", "--retries", "0", "--run-id", "r"))
    fin = fk.final_rows(d)
    assert sum(1 for r in fin if r["error"]) == 4
    fk.main(_args(repo, af, "--resume", str(d), "--retries", "0"))
    fin = fk.final_rows(d)
    assert len(fin) == 20 and all(r["error"] is None for r in fin)


def test_k10_check_identical(env):
    fk, repo, af, tmp, eng = env
    d = fk.main(_args(repo, af, "--smoke", "--run-id", "k"))
    ref = tmp / "ref"
    ref.mkdir()
    rows = [r for r in fk.final_rows(d) if r["K"] == 10]
    (ref / "preds.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "index": r["question_index"],
                    "prediction": r["prediction"],
                    "prompt_tokens": r["input_tokens"],
                }
            )
            for r in rows
        ),
        encoding="utf-8",
    )
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    rc = {"method": "rag", "llm": dict(cfg["llm"]), "prompt_version": "v3_2024_10"}
    (ref / "config.yaml").write_text(yaml.safe_dump(rc, allow_unicode=True), encoding="utf-8")
    chk = fk.k10_check(d, ref, cfg)
    assert chk["verdict"] == "comparable_identical" and chk["n_compared"] == 5


def make_fk_run(d: Path, n: int = 60, seed: int = 0) -> Path:
    """합성 fixed_k run 폴더 (분석 테스트용)."""
    import random

    rng = random.Random(seed)
    d.mkdir(parents=True)
    ks = [1, 3, 5, 10]
    (d / "plan.json").write_text(json.dumps({"indices": list(range(n)), "ks": ks}), "utf-8")
    rows, qs = [], []
    for i in range(n):
        s = sorted((rng.uniform(1, 2) for _ in range(10)), reverse=True)
        qs.append(
            {
                "question_index": i,
                "retrieval_scores": s,
                "doc_words": [100] * 10,
                "question_words": 6,
            }
        )
        c10 = rng.random() < 0.6
        for k in ks:
            ok = c10 if k == 10 else (c10 and (s[0] - s[1] > 0.1 or rng.random() < 0.5))
            rows.append(
                {
                    "question_index": i,
                    "question": f"q{i}",
                    "gold_answers": ["a"],
                    "K": k,
                    "prediction": "a" if ok else "b",
                    "official_match": int(ok),
                    "acc_normalized": int(ok),
                    "input_tokens": 50 + 100 * k,
                    "output_tokens": 5,
                    "actual_input_doc_count": k,
                    "e2e_latency": 0.5 + 0.1 * k,
                    "generation_latency": 0.5 + 0.1 * k,
                    "ttft": None,
                    "error": None,
                }
            )
    (d / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows), "utf-8")
    (d / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs), "utf-8")
    return d


def test_analyze_fixed_k(tmp_path):
    an = _load("analyze_fixed_k")
    run = make_fk_run(tmp_path / "run")
    out = an.main([str(run), "--name", "t", "--out-root", str(tmp_path / "out")])
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    pk = {r["K"]: r for r in s["per_k"]}
    assert pk[10]["lost_vs_ref"] == 0 and pk[1]["lost_vs_ref"] >= 1
    oa, ob = s["oracles"]
    assert oa["regression_count"] == 0 and ob["regression_count"] == 0
    assert ob["accuracy"] >= oa["accuracy"] - 1e-9 >= pk[10]["accuracy"] - 1e-9
    assert sum(oa["k_distribution"].values()) == 60
    pred = json.loads((out / "predict.json").read_text(encoding="utf-8"))
    assert "K1" in pred["tasks"]
    for name in ("fig1_k_accuracy_latency.png", "fig4_oracle_k_distribution.png"):
        assert (out / name).exists()
    with pytest.raises(FileExistsError):
        an.main([str(run), "--name", "t", "--out-root", str(tmp_path / "out")])


def test_adaptive_k_and_stats():
    m = _load("analyze_fk_detail")
    s = [10, 9.9, 9.8, 5, 4.9, 4.8, 4.7, 4.6, 4.5, 4.4]
    a = m.adaptive_k(s)
    assert a["gap_index"] == 2 and a["above_gap"] == 3 and a["count"] == 8 and a["tail_cut"] == 0
    assert m.adaptive_k(s, buffer=0)["count"] == 3
    assert m.adaptive_k(list(reversed(s)), buffer=0)["count"] == 3  # 정렬 후 계산
    assert abs(m.mcnemar_exact(0, 5) - 0.0625) < 1e-12 and m.mcnemar_exact(0, 0) == 1.0
    b = m.paired_bootstrap([0, 0, 1, 1], [1, 1, 1, 1], 2000, 0)
    assert b["diff"] == 0.5 and b["ci95"][0] <= 0.5 <= b["ci95"][1]


def test_analyze_fk_detail(tmp_path):
    m = _load("analyze_fk_detail")
    run = make_fk_run(tmp_path / "run")
    out = m.main([str(run), "--name", "d", "--n-boot", "500", "--out-root", str(tmp_path / "o")])
    R = json.loads((out / "detail.json").read_text(encoding="utf-8"))
    assert len(R["patterns"]) == 16 and sum(p["n"] for p in R["patterns"]) == 60
    assert [(t["from"], t["to"]) for t in R["transitions"]] == [
        (1, 3),
        (3, 5),
        (5, 10),
        (1, 10),
        (3, 10),
    ]
    assert sum(R["first_correct_k"].values()) == 60
    assert R["adaptive_k"]["validation"]["descending"] == 60
    assert R["adaptive_k"]["B5"]["is_paper_setting"] is True
    assert min(int(x) for x in R["adaptive_k"]["B5"]["chosen_count_distribution"]) >= 6
    assert "검색 시간 제외" in (out / "report.md").read_text(encoding="utf-8")
    assert (out / "fig_d9_oracle_vs_fixed.png").exists()
