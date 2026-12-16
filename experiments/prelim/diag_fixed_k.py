# ruff: noqa: E501
"""Fixed-K 검색 점수 / 문서 파싱 진단 (읽기 전용, GPU 없음). 결과 파일을 고치지 않는다.

    uv run python experiments/prelim/diag_fixed_k.py results/prelim/fixed_k/fk500 \
        --answers $ANSWERS [--repo third_party/CRAG] --name fk500_diag
-> results/prelim/analysis/<name>/{diag.md, diag.json, null_score_examples.jsonl}

S1 저장 경로 (코드 사실): fixed_k.py -> fk_common.load_inputs. ctxs 가 질문당 10개이고 모든 위치가
   test_popqa 문서와 정렬 (mismatch 없음) 이면 doc_ids / retrieval_scores 를 저장한다. 점수는
   float(ctx["score"]) 이고 실패 (키 없음, None, 숫자 아님) 하면 그 위치만 null. run_meta 의
   doc_id_score_available 은 doc_ids 존재만 센다 (점수 null 여부는 세지 않음).
S2 questions.jsonl: 위치별 점수 null 수 x 문서 빈 여부, 질문별 연속 유효 점수 길이, feature set
   (top1/3/5/10) 유효 수와 제외 사유, K=max 정답 질문 중 유효 수.
S3 rows.jsonl 구조: K 행의 retrieval_scores (길이 K) 가 questions.jsonl 앞 K 개와 같은지.
   분석 코드는 행이 아니라 questions.jsonl (질문당 10개) 을 쓴다.
S4 (--answers, --repo) 원본 대조:
   - test_popqa.txt 파싱: 줄 수, 질문당 10줄 묶음, 공식 data_preprocess 방식 (질문이 바뀔 때 새 묶음)
     과 위치 묶음 결과 비교, ' [SEP] ' 개수, 탭 포함 줄, 빈 문서 수
   - ctxs: 개수 분포, 위치별 정렬 범주 (exact / title_text / contains / mismatch / empty_both),
     위치별 score 형식 (float / 숫자 문자열 / 비숫자 문자열 / None / 키 없음), ctx 키 집합,
     점수 null & 본문 있음 예시, 다른 숫자 필드 유무 (복구 가능성: 숫자 점수 필드가 있을 때만 "가능")
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fk_common import ROOT, ctx_alignment, final_rows, read_jsonl  # noqa: E402
from fk_scores import FEATURE_SETS, availability, valid_prefix  # noqa: E402


def score_kind(c: dict) -> str:
    if "score" not in c:
        return "missing_key"
    v = c["score"]
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        try:
            float(v)
            return "numeric_string"
        except ValueError:
            return "non_numeric_string" if v.strip() else "empty_string"
    return type(v).__name__


def s2_questions(run: Path, rows_by: dict) -> dict:
    qs = {q["question_index"]: q for q in read_jsonl(run / "questions.jsonl")}
    ids = sorted(qs)
    pos = Counter()
    for q in qs.values():
        s = q.get("retrieval_scores")
        w = q.get("doc_words") or []
        if s is None:
            pos["question_no_scores"] += 1
            continue
        for j, x in enumerate(s):
            null = x is None
            empty = j < len(w) and w[j] == 0
            pos[f"rank{j + 1}:{'null' if null else 'ok'}:{'empty' if empty else 'text'}"] += 1
    prefix = Counter(valid_prefix(q.get("retrieval_scores")) for q in qs.values())
    kmax = max(k for _, k in rows_by) if rows_by else None
    corr = [i for i in ids if rows_by.get((i, kmax), {}).get("official_match")]
    return {
        "n_questions": len(ids),
        "position_null_x_empty": dict(sorted(pos.items())),
        "valid_prefix_length_dist": dict(sorted(prefix.items())),
        "feature_sets_all": availability(qs, ids),
        f"feature_sets_K{kmax}_correct": availability(qs, corr),
        f"n_K{kmax}_correct": len(corr),
        "feature_sets": list(FEATURE_SETS),
    }


def s3_rows(run: Path) -> dict:
    qs = {q["question_index"]: q for q in read_jsonl(run / "questions.jsonl")}
    bad, n = Counter(), Counter()
    for r in final_rows(run):
        if r.get("error"):
            continue
        k = r["K"]
        n[k] += 1
        full = qs.get(r["question_index"], {}).get("retrieval_scores")
        rs = r.get("retrieval_scores")
        if full is None and rs is None:
            continue
        if rs is None or full is None or list(rs) != list(full[:k]) or len(rs) != k:
            bad[k] += 1
    return {
        "rows_per_k": dict(sorted(n.items())),
        "rows_scores_not_equal_question_prefix": dict(sorted(bad.items())),
        "note": "분석 (analyze_*, policy_fk) 은 questions.jsonl 의 질문당 점수를 쓴다. K 행의 점수는 앞 K 개 복사본",
    }


def s4_source(repo: Path, answers: Path, sample: set[int]) -> tuple[dict, list[dict]]:
    from rag.crag_official import source
    from rag.crag_official.official_data import _read_lines, load_official_queries, parse_pair_line

    d = repo / "data" / "popqa"
    lines = _read_lines(d / "test_popqa.txt")
    out: dict = {"n_lines": len(lines), "lines_mod_10": len(lines) % 10}
    out["n_lines_with_tab"] = sum("\t" in x for x in lines)
    out["sep_count_dist"] = dict(
        Counter(x.count(" [SEP] ") + (1 if x.strip().endswith("[SEP]") else 0) for x in lines)
    )
    out["n_empty_passages"] = sum(1 for x in lines if x.strip().endswith("[SEP]"))
    # 공식 data_preprocess: 질문이 바뀔 때 새 묶음 (n_docs 까지)
    groups, prev = [], None
    for x in lines:
        q, p = parse_pair_line(x)
        if q != prev:
            groups.append([q, []])
            prev = q
        groups[-1][1].append(p)
    ours = load_official_queries(d / "test_popqa.txt", source.OFFICIAL_NDOCS, d / "sources")
    out["official_style_groups"] = len(groups)
    out["official_style_group_size_dist"] = dict(Counter(len(g[1]) for g in groups))
    out["positional_groups"] = len(ours)
    same = len(groups) == len(ours) and all(
        g[0] == q.question and g[1] == q.passages for g, q in zip(groups, ours, strict=False)
    )
    out["official_vs_positional_identical"] = same
    if not same:
        out["note_grouping"] = (
            "연속된 같은 질문이 있으면 공식 방식은 묶음을 합친다 (n_docs 까지만 사용). 차이 질문 확인 필요"
        )
    rows = read_jsonl(answers)
    out["answers_rows"] = len(rows)
    ctx_n = Counter(len(r.get("ctxs") or []) for r in rows)
    out["ctxs_count_dist"] = dict(sorted(ctx_n.items()))
    align, kinds, keys, kinds_text = Counter(), Counter(), Counter(), Counter()
    other_numeric = Counter()
    examples = []
    for q, r in zip(ours, rows, strict=False):
        ctxs = (r.get("ctxs") or [])[:10]
        for j, (p, c) in enumerate(zip(q.passages, ctxs, strict=False)):
            al = ctx_alignment(p, c)
            align[f"rank{j + 1}:{al}"] += 1
            sk = score_kind(c)
            kinds[f"rank{j + 1}:{sk}"] += 1
            kinds_text[f"{sk}:{'text' if p.strip() else 'empty'}"] += 1
            keys[",".join(sorted(c))] += 1
            if sk not in ("number", "numeric_string"):
                nums = sorted(
                    k
                    for k, v in c.items()
                    if k != "score" and isinstance(v, (int, float)) and not isinstance(v, bool)
                )
                other_numeric[",".join(nums) or "(none)"] += 1
                if p.strip() and len(examples) < 30:
                    examples.append(
                        {
                            "index": q.index,
                            "in_sample": q.index in sample,
                            "rank": j + 1,
                            "alignment": al,
                            "score_kind": sk,
                            "score_raw": c.get("score"),
                            "ctx_keys": sorted(c),
                            "ctx_id": c.get("id"),
                            "title": str(c.get("title"))[:80],
                            "ctx_text_head": str(c.get("text"))[:120],
                            "passage_head": p[:120],
                            "has_answer": c.get("hasanswer", c.get("has_answer")),
                        }
                    )
    out["alignment_by_rank"] = dict(sorted(align.items()))
    out["score_kind_by_rank"] = dict(sorted(kinds.items()))
    out["score_kind_x_passage"] = dict(sorted(kinds_text.items()))
    out["ctx_key_sets"] = dict(keys.most_common(10))
    out["other_numeric_fields_when_score_unusable"] = dict(other_numeric.most_common(10))
    usable_other = [k for k in other_numeric if k != "(none)"]
    out["recovery"] = (
        "가능성 있음: 점수 대신 쓸 숫자 필드 후보 "
        + str(usable_other)
        + " (의미 확인 전에는 연결하지 않음)"
        if usable_other
        else "불가: 점수가 없는 ctx 에 다른 숫자 점수 필드가 없다. 원 검색 (Contriever) 재실행 없이는 점수를 만들 수 없음"
    )
    return out, examples


def render(name, R) -> str:
    L = [
        f"# Fixed-K 검색 점수 / 파싱 진단 {name}",
        "",
        "## S1 저장 조건 (코드)",
        "",
        f"- {R['s1']}",
        "",
        "## S2 questions.jsonl",
        "",
    ]
    s2 = R["s2"]
    L.append(
        f"- 질문 {s2['n_questions']}, 연속 유효 점수 길이 분포 {s2['valid_prefix_length_dist']}"
    )
    for key in ("feature_sets_all", [k for k in s2 if k.startswith("feature_sets_K")][0]):
        L.append(f"- {key}:")
        for fs, v in s2[key].items():
            L.append(f"  - {fs}: 유효 {v['n_valid']}/{v['n_total']}, 제외 {v['excluded']}")
    L.append(f"- 위치별 점수 null x 문서: {s2['position_null_x_empty']}")
    L += ["", "## S3 rows 구조", "", f"- {R['s3']}", ""]
    if R.get("s4"):
        s4 = R["s4"]
        L += ["## S4 원본 대조", ""]
        for k in (
            "n_lines",
            "lines_mod_10",
            "n_lines_with_tab",
            "sep_count_dist",
            "n_empty_passages",
            "official_style_groups",
            "official_style_group_size_dist",
            "positional_groups",
            "official_vs_positional_identical",
            "answers_rows",
            "ctxs_count_dist",
            "score_kind_x_passage",
            "ctx_key_sets",
            "other_numeric_fields_when_score_unusable",
            "recovery",
        ):
            L.append(f"- {k}: {s4.get(k)}")
        L.append(f"- alignment_by_rank: {s4['alignment_by_rank']}")
        L.append(f"- score_kind_by_rank: {s4['score_kind_by_rank']}")
        L.append("- 점수 없음 & 본문 있음 예시: null_score_examples.jsonl")
    L.append("")
    return "\n".join(L)


S1 = (
    "fk_common.load_inputs: len(ctxs[:10]) == 10 이고 모든 위치 ctx_alignment != mismatch 일 때만 doc_ids/retrieval_scores "
    "저장, 점수 = float(ctx['score']) 실패 시 그 위치 null (fk_common._float). run_meta.doc_id_score_available 은 doc_ids 만 셈 "
    "-> 점수 일부 null 이어도 500/500 으로 표시됨. 기존 analyze_fixed_k.features 는 10개 점수 중 하나라도 null 이면 질문 제외 "
    "(n=2 의 원인), Adaptive-k 는 모든 질문에 특징이 있을 때만 계산 (표 누락의 원인). 수정: fk_scores.features_prefix (top-m 연속 유효)"
)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--answers", default=None)
    ap.add_argument("--repo", default=str(ROOT / "third_party" / "CRAG"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "prelim" / "analysis"))
    a = ap.parse_args(argv)
    run = Path(a.run)
    rows_by = {(r["question_index"], r["K"]): r for r in final_rows(run) if not r.get("error")}
    R = {"run": str(run), "s1": S1, "s2": s2_questions(run, rows_by), "s3": s3_rows(run)}
    ex = []
    if a.answers:
        sample = {q["question_index"] for q in read_jsonl(run / "questions.jsonl")}
        R["s4"], ex = s4_source(Path(a.repo), Path(a.answers), sample)
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    (d / "diag.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=str), "utf-8")
    (d / "null_score_examples.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False, default=str) for x in ex), "utf-8"
    )
    text = render(a.name, R)
    (d / "diag.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
