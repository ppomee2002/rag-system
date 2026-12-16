# ruff: noqa: E501
"""Fixed-K 상세 분석 (GPU / LLM 호출 없음, fixed_k run 결과만 사용).

    uv run python experiments/prelim/analyze_fk_detail.py results/prelim/fixed_k/fk500 --name fk500_detail
-> results/prelim/analysis/<name>/{report.md, detail.json, patterns.csv, transitions.csv, per_k_latency.csv,
   score_bins.csv, adaptive_k.csv, fig_d*.png}

모든 latency 는 **검색 시간 제외** (기존 Contriever top-10 재생, retrieval_latency=null) — 표·그래프에 표기.
정답 = official_match (기존 Vanilla RAG 평가와 같음).

 D1 K 정답 패턴 (K 오름차순 비트열, 예 K=1,3,5,10 이면 16가지 모두 표시)
 D2 K 전이: 1->3, 3->5, 5->10, 1->10, 3->10 (5->10 공통) — lost / gained / net, McNemar exact, paired bootstrap CI
 D3 최초 정답 K (가장 작은 정답 K), 모든 K 오답
 D4 모든 K 정답 / 모든 K 오답 / 특정 K 에서만 정답 / 비단조 (작은 K 정답, 큰 K 오답 이 하나라도 있음)
 D5 K 별 TTFT, generation, E2E (검색 제외), input/output token, truncation (client prompt 자름 여부,
    서버 context 초과, finish_reason=length 출력 잘림), 오류
 D6 검색 점수 vs 정답: K 별 top-1 점수 분위 구간 정확도, 정답/오답 평균 점수, 단일 특징 AUROC
 D7 Adaptive-k (Taguchi et al., EMNLP 2025, arXiv:2506.08479, 공식 코드 megagonlabs/adaptive-k-retrieval):
    점수 내림차순 정렬 -> 인접 차 g_i = s_i - s_{i+1} -> 최대 gap 위치 j (첫 번째) -> 문서 j+1 개 + buffer B.
    공식 코드: tail cut = int((N-1) * 0.1) 개 gap 제외 (논문 "top 90%"), B = 5 (retrieve_more).
    N=10 이면 tail cut = 0, 선택 수 = j+1+5 in [6, 10] (min(N, .)). 점수 형식 (숫자, 내림차순, 동점) 사전 검증.
    선택 K 가 실행한 K 에 없으면 정확 평가 불가 -> (a) 실행 K 와 일치하는 질문만 정확 평가, (b) 선택 K 이상인
    가장 작은 실행 K 로 올린 근사 (문서를 더 넣는 쪽) 를 따로 보고. B=0 은 논문 설정이 아닌 비교용 변형.
 D8 정확도 차이: paired bootstrap (질문 단위 재표본, 기본 10,000회) 95% CI + McNemar exact (양측)
 D9 Oracle A/B vs Fixed-K: 정확도·입력 토큰·latency (측정 재조합) 차이. Oracle 은 정답을 보고 고른 사후 기준.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from analyze_fixed_k import choose, load, mean, pct, policy_eval  # noqa: E402
from fk_common import ROOT  # noqa: E402
from fk_scores import (  # noqa: E402
    adaptive_k,
    aux_match,
    availability,
    features_prefix,
    first_answer,
    output_flags,
    valid_prefix,
)
from prelim_plot import SERIES, TEXT2, bar_labels, plt_mod, save  # noqa: E402

RET_NOTE = "retrieval time excluded (Contriever top-10 replayed)"
RET_NOTE_KO = "검색 시간 제외 (기존 Contriever top-10 재생)"
ADAPTIVE_B = 5
ADAPTIVE_TAIL = 0.1


# ---------------------------------------------------------------- stats
def mcnemar_exact(b: int, c: int) -> float:
    """b, c = 불일치 쌍 수. 양측 exact binomial (p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def paired_bootstrap(x: list[int], y: list[int], n_boot: int, seed: int) -> dict:
    """mean(y) - mean(x) 의 질문 단위 paired bootstrap percentile CI."""
    n = len(x)
    d = np.array(y, dtype=float) - np.array(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx].mean(axis=1)
    return {
        "diff": float(d.mean()),
        "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "n_boot": n_boot,
    }


def compare(rows, qs, ka, kb, n_boot, seed, ca=None, cb=None) -> dict:
    """ka -> kb. ca/cb 를 주면 K 대신 질문별 정답 dict 사용 (adaptive 등)."""
    xa = [rows[(i, ka)]["official_match"] if ca is None else ca[i] for i in qs]
    xb = [rows[(i, kb)]["official_match"] if cb is None else cb[i] for i in qs]
    lost = sum(1 for a, b in zip(xa, xb, strict=True) if a and not b)
    gained = sum(1 for a, b in zip(xa, xb, strict=True) if b and not a)
    return {
        "from": ka,
        "to": kb,
        "n": len(qs),
        "acc_from": mean(xa),
        "acc_to": mean(xb),
        "both_correct": sum(1 for a, b in zip(xa, xb, strict=True) if a and b),
        "both_wrong": sum(1 for a, b in zip(xa, xb, strict=True) if not a and not b),
        "lost": lost,
        "gained": gained,
        "net": gained - lost,
        "regression_rate_of_from_correct": lost / sum(xa) if sum(xa) else None,
        "mcnemar_exact_p": mcnemar_exact(lost, gained),
        "bootstrap": paired_bootstrap(xa, xb, n_boot, seed),
    }


# ---------------------------------------------------------------- D7 adaptive-k
def validate_scores(qinfo: dict, qs: list[int]) -> dict:
    n_q = len(qs)
    stats = Counter()
    lo, hi = math.inf, -math.inf
    for i in qs:
        s = qinfo.get(i, {}).get("retrieval_scores")
        if not s:
            stats["missing"] += 1
            continue
        stats[f"valid_prefix_{valid_prefix(s)}"] += 1
        if any(not isinstance(x, (int, float)) or x is None or math.isnan(x) for x in s):
            stats["has_null_or_non_numeric"] += 1
            s = s[: valid_prefix(s)]
            if len(s) < 2:
                continue
        stats["n_scores_" + str(len(s))] += 1
        diffs = [s[k] - s[k + 1] for k in range(len(s) - 1)]
        if all(d >= 0 for d in diffs):
            stats["descending"] += 1
        elif all(d <= 0 for d in diffs):
            stats["ascending"] += 1
        else:
            stats["unsorted"] += 1
        stats["has_ties"] += any(d == 0 for d in diffs)
        lo, hi = min(lo, min(s)), max(hi, max(s))
    return {
        "n_questions": n_q,
        **dict(stats),
        "score_min": lo if lo != math.inf else None,
        "score_max": hi if hi != -math.inf else None,
        "retrieval_order_equals_score_desc": stats.get("descending", 0) == n_q,
        "note": "Self-RAG ctxs 의 Contriever 점수는 내적 (dot product) 으로 알려져 있다 (원 논문은 cosine). "
        "범위가 [-1, 1] 밖이면 cosine 이 아니다. 정규화 임베딩이 없어 cosine 으로 바꿀 수 없음 -> 편차로 보고",
    }


def adaptive_eval(rows, qs, ks, qinfo, buffer: int, n_boot: int, seed: int, m: int = 10) -> dict:
    """점수 앞 m 개 (연속 유효) 로 원 규칙 적용. qs 는 그런 질문만 넘긴다."""
    ref = max(ks)
    pick, exact, up = {}, {}, {}
    for i in qs:
        a = adaptive_k([float(x) for x in qinfo[i]["retrieval_scores"][:m]], buffer)
        pick[i] = a["count"]
        up[i] = min((k for k in ks if k >= a["count"]), default=ref)
        exact[i] = a["count"] in ks
    ex = [i for i in qs if exact[i]]
    up_correct = {i: rows[(i, up[i])]["official_match"] for i in qs}
    res = {
        "score_range": f"top{m}",
        "n_questions": len(qs),
        "buffer": buffer,
        "is_paper_setting": buffer == ADAPTIVE_B,
        "chosen_count_distribution": dict(sorted(Counter(pick.values()).items())),
        "n_exactly_observed": len(ex),
        "exact_subset": None
        if not ex
        else {
            "n": len(ex),
            "accuracy": mean(rows[(i, pick[i])]["official_match"] for i in ex),
            "accuracy_ref_same_questions": mean(rows[(i, ref)]["official_match"] for i in ex),
            "avg_input_tokens": mean(rows[(i, pick[i])]["input_tokens"] for i in ex),
        },
        "round_up_approx": {
            **policy_eval(rows, qs, ks, up, f"Adaptive-k top{m} B={buffer} (round-up approx)"),
            "vs_ref": compare(rows, qs, ref, ref, n_boot, seed, cb=up_correct),
            "note": "실행하지 않은 K 는 그 이상인 가장 작은 실행 K 로 올림 (문서 더 많음). 정확한 값 아님",
        },
    }
    res["round_up_approx"]["vs_ref"]["from"] = f"K={ref}"
    res["round_up_approx"]["vs_ref"]["to"] = f"adaptive top{m} B={buffer} (approx)"
    return res, pick


# ---------------------------------------------------------------- main analysis
def analyze(rows, qs, ks, qinfo, n_boot, seed) -> dict:
    ref = max(ks)
    corr = {i: tuple(rows[(i, k)]["official_match"] for k in ks) for i in qs}
    n = len(qs)
    # D1
    pc = Counter("".join(map(str, c)) for c in corr.values())
    patterns = [
        {"pattern": "".join(p), "n": pc.get("".join(p), 0), "frac": pc.get("".join(p), 0) / n}
        for p in product("01", repeat=len(ks))
    ]
    patterns.sort(key=lambda r: (-r["n"], r["pattern"]))
    # D2 / D8
    pairs = list(zip(ks, ks[1:], strict=False)) + [
        (k, ref) for k in ks[:-1] if (k, ref) not in zip(ks, ks[1:], strict=False)
    ]
    trans = [compare(rows, qs, a, b, n_boot, seed) for a, b in pairs]
    # D3
    first = Counter()
    for c in corr.values():
        ok = [k for k, x in zip(ks, c, strict=True) if x]
        first[str(min(ok)) if ok else "never"] += 1
    first_correct = {str(k): first.get(str(k), 0) for k in ks} | {"never": first.get("never", 0)}
    # D4
    all_c = sum(1 for c in corr.values() if all(c))
    all_w = sum(1 for c in corr.values() if not any(c))
    only = {str(k): sum(1 for c in corr.values() if sum(c) == 1 and c[j]) for j, k in enumerate(ks)}
    nonmono = sum(
        1
        for c in corr.values()
        if any(c[a] and not c[b] for a in range(len(ks)) for b in range(a + 1, len(ks)))
    )
    groups = {
        "all_correct": {"n": all_c, "frac": all_c / n},
        "all_wrong": {"n": all_w, "frac": all_w / n},
        "only_one_k_correct": {k: {"n": v, "frac": v / n} for k, v in only.items()},
        "mixed": {"n": n - all_c - all_w, "frac": (n - all_c - all_w) / n},
        "non_monotone_any_smaller_k_correct_larger_k_wrong": {"n": nonmono, "frac": nonmono / n},
    }
    # D5
    per_k = []
    for k in ks:
        rs = [rows[(i, k)] for i in qs]

        def d(key, rs=rs):
            xs = [r.get(key) for r in rs]
            return {
                "mean": mean(xs),
                "p50": pct(xs, 50),
                "p95": pct(xs, 95),
                "n_measured": sum(x is not None for x in xs),
            }

        per_k.append(
            {
                "K": k,
                "n": len(rs),
                "accuracy": mean(r["official_match"] for r in rs),
                "ttft_s": d("ttft"),
                "generation_s": d("generation_latency"),
                "e2e_s_retrieval_excluded": d("e2e_latency"),
                "input_tokens": d("input_tokens"),
                "output_tokens": d("output_tokens"),
                "input_docs_nonempty": d("actual_input_doc_count"),
                "prompt_truncated_client": sum(bool(r.get("prompt_truncated_client")) for r in rs),
                "exceeds_context": sum(bool(r.get("exceeds_context")) for r in rs),
                "finish_length_output_truncated": sum(
                    r.get("finish_reason") == "length" for r in rs
                ),
                "finish_reasons": dict(Counter(str(r.get("finish_reason")) for r in rs)),
                "max_input_plus_max_tokens_vs_limit": max(
                    ((r.get("input_tokens") or 0) + 100 for r in rs), default=None
                ),
                "server_max_model_len": next(
                    (r.get("server_max_model_len") for r in rs if r.get("server_max_model_len")),
                    None,
                ),
            }
        )
    # D6
    avail = availability(qinfo, qs)
    feats = {i: f for i in qs if (f := features_prefix(qinfo.get(i, {}), 5)) is not None}
    score = None
    if feats:
        from sklearn.metrics import roc_auc_score

        top1 = np.array([feats[i]["top1"] for i in qs if i in feats])
        edges = np.quantile(top1, [0.2, 0.4, 0.6, 0.8])
        ids = [i for i in qs if i in feats]
        bins = {i: int(np.searchsorted(edges, feats[i]["top1"], side="right")) for i in ids}
        rows_bins = []
        for b in range(5):
            sub = [i for i in ids if bins[i] == b]
            rows_bins.append(
                {
                    "top1_bin": b + 1,
                    "n": len(sub),
                    "top1_min": min((feats[i]["top1"] for i in sub), default=None),
                    "top1_max": max((feats[i]["top1"] for i in sub), default=None),
                    **{f"acc_K{k}": mean(rows[(i, k)]["official_match"] for i in sub) for k in ks},
                }
            )
        auc = {}
        for k in ks:
            y = [rows[(i, k)]["official_match"] for i in ids]
            if 0 < sum(y) < len(y):
                auc[str(k)] = {
                    fn: float(roc_auc_score(y, [feats[i][fn] for i in ids]))
                    for fn in (
                        "top1",
                        "top1_top2",
                        "top1_top3",
                        "top1_top5",
                        "max_adj_gap",
                        "score_entropy",
                        "score_mean",
                    )
                }
        score = {
            "bins": rows_bins,
            "mean_top1_by_correct": {
                str(k): {
                    "correct": mean(
                        feats[i]["top1"] for i in ids if rows[(i, k)]["official_match"]
                    ),
                    "wrong": mean(
                        feats[i]["top1"] for i in ids if not rows[(i, k)]["official_match"]
                    ),
                }
                for k in ks
            },
            "auroc_feature_predicts_correct": auc,
            "feature_set": "top5 (연속 유효 점수 5개, null 대체 없음)",
            "n_used": len(ids),
            "availability": avail,
            "note": "AUROC 0.5 = 무관, >0.5 = 값이 클수록 정답. 사후 상관이며 인과 아님",
        }
    # D7
    adaptive = {"validation": validate_scores(qinfo, qs)}
    picks = {}
    for m_, b_ in ((10, ADAPTIVE_B), (10, 0), (5, ADAPTIVE_B), (5, 0)):
        sub = [i for i in qs if valid_prefix(qinfo.get(i, {}).get("retrieval_scores")) >= m_]
        key = f"top{m_}_B{b_}"
        if len(sub) < 2:
            adaptive[key] = {
                "status": f"불가: top{m_} 연속 점수 보유 {len(sub)}/{n}",
                "availability": avail[f"top{m_}"],
            }
            continue
        adaptive[key], picks[key] = adaptive_eval(rows, sub, ks, qinfo, b_, n_boot, seed, m_)
        adaptive[key]["availability"] = avail[f"top{m_}"]
        if len(sub) < n:
            adaptive[key]["note_subset"] = (
                f"점수 완전 질문 {len(sub)}/{n} 만: 다른 정책과 질문 집합이 다름"
            )
    # D10 실제 입력 문서 수 / 빈 문서, K=10 에서 문서 10개가 모두 있는 subset
    docs = {}
    for k in ks:
        cnt = Counter(rows[(i, k)].get("actual_input_doc_count") for i in qs)
        docs[str(k)] = {
            "nonempty_doc_count_dist": {
                str(x): v for x, v in sorted(cnt.items(), key=lambda t: (t[0] is None, t[0]))
            },
            "n_with_empty": sum(1 for i in qs if (rows[(i, k)].get("empty_doc_count") or 0) > 0),
        }
    full = [i for i in qs if rows[(i, ref)].get("actual_input_doc_count") == ref]
    part = [i for i in qs if i not in set(full)]

    def acc_sub(sub):
        return (
            {str(k): mean(rows[(i, k)]["official_match"] for i in sub) for k in ks} if sub else None
        )

    subset = {
        "definition": f"K={ref} 입력에 비어 있지 않은 문서가 {ref} 개인 질문",
        "n_full": len(full),
        "n_with_empty": len(part),
        "acc_all": acc_sub(qs),
        "acc_full_docs": acc_sub(full),
        "acc_with_empty_docs": acc_sub(part),
        "transitions_full_docs": [
            compare(rows, full, x, y, n_boot, seed) for x, y in zip(ks, ks[1:], strict=False)
        ]
        if len(full) > 1
        else None,
        "oracleB_full_docs": policy_eval(
            rows, full, ks, choose(rows, full, ks, "B"), "Oracle B (full-doc subset)"
        )
        if full
        else None,
    }
    # D11 출력 품질 / D12 첫 답변 보조 평가 (공식 official_match 는 그대로 주 지표)
    outq, auxe = [], []
    for k in ks:
        rs = [rows[(i, k)] for i in qs]
        fl = [output_flags(r.get("raw_output")) for r in rs]
        mx = 100
        outq.append(
            {
                "K": k,
                "n": len(rs),
                "finish_length_rate": mean(int(r.get("finish_reason") == "length") for r in rs),
                "output_tokens_ge_max_rate": mean(
                    int((r.get("output_tokens") or 0) >= mx) for r in rs
                ),
                "output_tokens_mean": mean(r.get("output_tokens") for r in rs),
                **{f"rate_{key}": mean(int(x[key]) for x in fl) for key in fl[0]},
                "raw_output_missing": sum(1 for r in rs if r.get("raw_output") is None),
            }
        )
        om = [r["official_match"] for r in rs]
        am = [aux_match(r.get("raw_output"), r["gold_answers"]) for r in rs]
        only_off = [i for i, x, y in zip(qs, om, am, strict=True) if x and not y]
        only_aux = [i for i, x, y in zip(qs, om, am, strict=True) if y and not x]
        auxe.append(
            {
                "K": k,
                "acc_official": mean(om),
                "acc_first_answer": mean(am),
                "official_only": len(only_off),
                "first_answer_only": len(only_aux),
                "mcnemar_exact_p": mcnemar_exact(len(only_off), len(only_aux)),
                "examples_official_only": [
                    {
                        "index": i,
                        "gold": rows[(i, k)]["gold_answers"][:3],
                        "first": first_answer(rows[(i, k)].get("raw_output"))[:120],
                        "raw": (rows[(i, k)].get("raw_output") or "")[:300],
                    }
                    for i in only_off[:5]
                ],
            }
        )
    aux_corr = {
        (i, k): aux_match(rows[(i, k)].get("raw_output"), rows[(i, k)]["gold_answers"])
        for i in qs
        for k in ks
    }
    aux_pc = Counter("".join(str(aux_corr[(i, k)]) for k in ks) for i in qs)
    aux_trans = []
    for x, y in list(zip(ks, ks[1:], strict=False)) + [(k, ref) for k in ks[:-2]]:
        aux_trans.append(
            compare(
                rows,
                qs,
                x,
                y,
                n_boot,
                seed,
                ca={i: aux_corr[(i, x)] for i in qs},
                cb={i: aux_corr[(i, y)] for i in qs},
            )
        )
    # D9
    oracles = []
    for rule in ("A", "B"):
        pick = choose(rows, qs, ks, rule)
        o = policy_eval(rows, qs, ks, pick, f"Oracle {rule}")
        oc = {i: rows[(i, pick[i])]["official_match"] for i in qs}
        o["vs_fixed"] = {}
        for k in ks:
            fk = policy_eval(rows, qs, ks, dict.fromkeys(qs, k), f"K={k}")
            o["vs_fixed"][str(k)] = {
                "acc_gap": o["accuracy"] - fk["accuracy"],
                "input_token_gap": o["avg_input_tokens"] - fk["avg_input_tokens"],
                "latency_gap_mean": o["latency_estimate_mean"] - fk["latency_estimate_mean"],
                "compare": compare(rows, qs, k, k, n_boot, seed, cb=oc) | {"to": f"Oracle {rule}"},
            }
        oracles.append(o)
    best_fixed = max(ks, key=lambda k: (mean(rows[(i, k)]["official_match"] for i in qs), -k))
    return {
        "n_questions": n,
        "ks": ks,
        "patterns": patterns,
        "transitions": trans,
        "first_correct_k": first_correct,
        "groups": groups,
        "per_k": per_k,
        "score_vs_correct": score,
        "adaptive_k": adaptive,
        "_adaptive_picks": picks,
        "oracles": oracles,
        "best_fixed_k": best_fixed,
        "doc_counts": docs,
        "full_doc_subset": subset,
        "output_quality": outq,
        "first_answer_eval": {
            "per_k": auxe,
            "patterns": dict(aux_pc.most_common()),
            "transitions": aux_trans,
            "definition": "원 출력에서 제어 토큰 제거 후 첫 비어 있지 않은 줄에 공식 match 적용 (보조 지표; 공식 결과는 그대로)",
        },
        "headroom_oracleB_minus_best_fixed": oracles[1]["accuracy"]
        - mean(rows[(i, best_fixed)]["official_match"] for i in qs),
    }


# ---------------------------------------------------------------- figures
def figures(d: Path, R: dict) -> list[str]:
    plt = plt_mod()
    ks = R["ks"]
    figs = []
    # d1 patterns
    pats = [p for p in R["patterns"]]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    b = ax.bar([p["pattern"] for p in pats], [p["n"] for p in pats], color=SERIES[0], width=0.6)
    bar_labels(ax, b, "{:.0f}")
    ax.set_title(f"Correctness pattern over K={','.join(map(str, ks))} (1 = correct)")
    ax.set_ylabel("questions")
    ax.tick_params(axis="x", rotation=60)
    figs.append(
        save(fig, d / "fig_d1_patterns.png", f"n={R['n_questions']}; bit order = K ascending")
    )
    # d2 transitions
    tr = R["transitions"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(tr))
    w = 0.38
    b1 = ax.bar(
        x - w / 2, [t["lost"] for t in tr], w, color=SERIES[1], label="lost (correct -> wrong)"
    )
    b2 = ax.bar(
        x + w / 2, [t["gained"] for t in tr], w, color=SERIES[0], label="gained (wrong -> correct)"
    )
    bar_labels(ax, b1, "{:.0f}")
    bar_labels(ax, b2, "{:.0f}")
    ax.set_xticks(x, [f"{t['from']}→{t['to']}\np={t['mcnemar_exact_p']:.3f}" for t in tr])
    ax.set_title("Flips when increasing K (McNemar exact p)")
    ax.set_ylabel("questions")
    ax.legend()
    figs.append(save(fig, d / "fig_d2_transitions.png"))
    # d3 first-correct
    fc = R["first_correct_k"]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    b = ax.bar(list(fc), list(fc.values()), color=SERIES[0], width=0.55)
    bar_labels(ax, b, "{:.0f}")
    ax.set_title("Smallest K giving a correct answer")
    ax.set_xlabel("K (never = wrong at all K)")
    ax.set_ylabel("questions")
    figs.append(save(fig, d / "fig_d3_first_correct_k.png"))
    # d5 latency (TTFT / generation) and tokens: separate panels, single axis each
    pk = R["per_k"]
    xs = [str(r["K"]) for r in pk]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, key, title in (
        (axs[0], "ttft_s", "TTFT (s)"),
        (axs[1], "generation_s", "Generation latency (s)"),
    ):
        for n_, (q, lab) in enumerate((("mean", "mean"), ("p50", "median"), ("p95", "P95"))):
            ax.plot(
                xs,
                [r[key][q] if r[key][q] is not None else np.nan for r in pk],
                marker="o",
                lw=2,
                color=SERIES[n_],
                label=lab,
            )
        ax.set_title(title)
        ax.set_xlabel("K")
        ax.set_ylim(bottom=0)
        ax.legend()
    b = axs[2].bar(xs, [r["input_tokens"]["mean"] or 0 for r in pk], color=SERIES[0], width=0.55)
    bar_labels(axs[2], b, "{:.0f}")
    axs[2].set_title("Mean input tokens")
    axs[2].set_xlabel("K")
    figs.append(save(fig, d / "fig_d5_latency_tokens.png", RET_NOTE + "; concurrency as run"))
    # d6 score bins
    sc = R.get("score_vs_correct")
    if sc:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        bx = [str(r["top1_bin"]) for r in sc["bins"]]
        for n_, k in enumerate(ks):
            ax.plot(
                bx,
                [100 * (r[f"acc_K{k}"] or 0) for r in sc["bins"]],
                marker="o",
                lw=2,
                color=SERIES[n_],
                label=f"K={k}",
            )
        ax.set_xlabel("top-1 retrieval score quintile (1 = lowest)")
        ax.set_ylabel("accuracy (%)")
        ax.set_ylim(0, 100)
        ax.set_title("Accuracy by top-1 retrieval score")
        ax.legend()
        figs.append(save(fig, d / "fig_d6_score_vs_accuracy.png"))
    # d9 oracle vs fixed: tokens vs accuracy
    fig, ax = plt.subplots(figsize=(6, 4))
    o0 = R["oracles"][0]
    fixed = [(k, o0["vs_fixed"][str(k)]) for k in ks]
    for k, v in fixed:
        c = v["compare"]
        tok = o0["avg_input_tokens"] - v["input_token_gap"]
        ax.scatter([tok], [100 * c["acc_from"]], s=60, color=SERIES[0], zorder=3)
        ax.annotate(
            f"K={k}",
            (tok, 100 * c["acc_from"]),
            xytext=(5, -10),
            textcoords="offset points",
            fontsize=8,
            color=TEXT2,
        )
    for n_, o in enumerate(R["oracles"]):
        ax.scatter(
            [o["avg_input_tokens"]],
            [100 * o["accuracy"]],
            s=70,
            marker="D",
            color=SERIES[1 + n_],
            label=o["policy"],
            zorder=3,
        )
    for key, mk in (("top5_B0", "^"), ("top10_B5", "s")):
        a = (R["adaptive_k"].get(key) or {}).get("round_up_approx")
        if a:
            ax.scatter(
                [a["avg_input_tokens"]],
                [100 * a["accuracy"]],
                s=60,
                marker=mk,
                color=SERIES[3 + (key == "B0")],
                label=a["policy"],
                zorder=3,
            )
    ax.set_xlabel("mean input tokens")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Fixed-K vs Oracle vs Adaptive-k")
    ax.legend(fontsize=7)
    figs.append(
        save(
            fig,
            d / "fig_d9_oracle_vs_fixed.png",
            "Oracle = post-hoc (uses gold), not deployable; " + RET_NOTE,
        )
    )
    return figs


# ---------------------------------------------------------------- report
def f(x, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def ci(b):
    return f"{b['diff']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"


def render(name, R, check, k10) -> str:
    ks = R["ks"]
    n = R["n_questions"]
    L = [
        f"# Fixed-K 상세 분석 {name}",
        "",
        f"> **{RET_NOTE_KO}.** 모든 latency 는 prompt 구성 + generation 요청 시간이다. 정답 = official_match. n = {n} (모든 K 성공 질문).",
        "",
        f"- 데이터: {check}",
    ]
    for rd, c in k10.items():
        L.append(
            f"- K=10 vs 기존 Vanilla RAG ({rd}): **{c.get('verdict')}**, prediction 동일 {c.get('prediction_identical')}/{c.get('n_compared')}"
        )
    L += [
        "",
        "## D1 정답 패턴 (비트 = " + ", ".join(f"K{k}" for k in ks) + ")",
        "",
        "| 패턴 | n | 비율 |",
        "|---|---|---|",
    ]
    L += [f"| {p['pattern']} | {p['n']} | {f(p['frac'])} |" for p in R["patterns"]]
    g = R["groups"]
    L += [
        "",
        "## D3/D4 최초 정답 K · 집단",
        "",
        f"- 최초 정답 K: {R['first_correct_k']}",
        f"- 모든 K 정답 {g['all_correct']['n']} ({f(g['all_correct']['frac'])}), 모든 K 오답 {g['all_wrong']['n']} ({f(g['all_wrong']['frac'])}), 혼합 {g['mixed']['n']} ({f(g['mixed']['frac'])})",
        "- 특정 K 에서만 정답: "
        + ", ".join(f"K{k}: {v['n']} ({f(v['frac'])})" for k, v in g["only_one_k_correct"].items()),
        f"- 비단조 (작은 K 정답 & 큰 K 오답 쌍 존재): {g['non_monotone_any_smaller_k_correct_larger_k_wrong']['n']} ({f(g['non_monotone_any_smaller_k_correct_larger_k_wrong']['frac'])})",
        "",
        "## D2/D8 K 전이 (paired)",
        "",
        "| 전이 | acc from -> to | lost | gained | net | from 정답 중 회귀율 | 차이 [95% bootstrap CI] | McNemar exact p |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for t in R["transitions"]:
        L.append(
            f"| {t['from']}→{t['to']} | {f(t['acc_from'])} → {f(t['acc_to'])} | {t['lost']} | {t['gained']} | {t['net']:+d} | "
            f"{f(t['regression_rate_of_from_correct'])} | {ci(t['bootstrap'])} | {f(t['mcnemar_exact_p'], 4)} |"
        )
    L += [
        "",
        f"## D5 K 별 latency · token · truncation ({RET_NOTE_KO})",
        "",
        "| K | Acc | TTFT mean/p50/p95 | Gen mean/p50/p95 | E2E mean/p95 | in tok mean/p95 | out tok mean/p95 | client 자름 | context 초과 | 출력 길이 잘림 (length) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in R["per_k"]:
        t, gg, e, it, ot = (
            r["ttft_s"],
            r["generation_s"],
            r["e2e_s_retrieval_excluded"],
            r["input_tokens"],
            r["output_tokens"],
        )
        L.append(
            f"| {r['K']} | {f(r['accuracy'])} | {f(t['mean'])}/{f(t['p50'])}/{f(t['p95'])} | {f(gg['mean'])}/{f(gg['p50'])}/{f(gg['p95'])} | "
            f"{f(e['mean'])}/{f(e['p95'])} | {f(it['mean'], 0)}/{f(it['p95'], 0)} | {f(ot['mean'], 1)}/{f(ot['p95'], 0)} | "
            f"{r['prompt_truncated_client']} | {r['exceeds_context']} | {r['finish_length_output_truncated']} |"
        )
    L.append(
        f"- 서버 max_model_len: {R['per_k'][-1]['server_max_model_len']}, 최대 (입력 + max_tokens 100): {R['per_k'][-1]['max_input_plus_max_tokens_vs_limit']}"
    )
    sc = R.get("score_vs_correct")
    L += ["", "## D6 검색 점수 vs 정답", ""]
    if sc:
        L += [
            "| top-1 분위 | n | top-1 범위 | " + " | ".join(f"Acc K{k}" for k in ks) + " |",
            "|---" * (3 + len(ks)) + "|",
        ]
        for b in sc["bins"]:
            L.append(
                f"| {b['top1_bin']} | {b['n']} | {f(b['top1_min'], 2)}~{f(b['top1_max'], 2)} | "
                + " | ".join(f(b[f"acc_K{k}"]) for k in ks)
                + " |"
            )
        L.append(
            f"- 정답 여부 단일 특징 AUROC: {json.dumps(sc['auroc_feature_predicts_correct'], ensure_ascii=False)}"
        )
        L.append(f"- {sc['note']}")
    else:
        L.append("- 검색 점수 없음 -> 미수행")
    ad = R["adaptive_k"]
    L += [
        "",
        "## D7 Adaptive-k (EMNLP 2025)",
        "",
        f"- 점수 사전 검증: {json.dumps(ad['validation'], ensure_ascii=False)}",
    ]
    for key in ("top10_B5", "top10_B0", "top5_B5", "top5_B0"):
        v = ad.get(key)
        if not v:
            continue
        if "round_up_approx" not in v:
            L.append(
                f"- **{key}**: {v.get('status')} (제외 사유 {(v.get('availability') or {}).get('excluded')})"
            )
            continue
        ra = v["round_up_approx"]
        es = v["exact_subset"] or {}
        L.append(
            f"- **{key}** ({'논문 설정' if v['is_paper_setting'] else '비교용 변형, 논문 설정 아님'}, 질문 {v['n_questions']}/{n}): 선택 문서 수 분포 {v['chosen_count_distribution']}, "
            f"실행 K 와 일치 {v['n_exactly_observed']}/{v['n_questions']}"
            + (
                f" (그 부분집합 정확도 {f(es.get('accuracy'))} vs 같은 질문 K={ks[-1]} {f(es.get('accuracy_ref_same_questions'))})"
                if es
                else ""
            )
            + f"; 올림 근사: Acc {f(ra['accuracy'])}, avg in tok {f(ra['avg_input_tokens'], 0)}, vs K={ks[-1]} {ci(ra['vs_ref']['bootstrap'])}, McNemar p {f(ra['vs_ref']['mcnemar_exact_p'], 4)}"
            + (f" — {v['note_subset']}" if v.get("note_subset") else "")
        )
    if ad.get("status"):
        L.append(f"- {ad['status']}")
    L += [
        "- 점수 null 문서는 순위를 매길 수 없어 원 규칙 적용 불가: top10 은 10개 점수가 모두 있는 질문만, top5 는 앞 5개 점수 (null 대체 없음).",
        "- top10 B=5: 선택 수 6~10 -> 관측 K 중 K=10 과만 일치. top5 B=5: 항상 5 (= Fixed K=5). B=0 은 비교용. 2, 4 등은 올림 근사.",
        "",
        "## D9 Oracle vs Fixed-K (Oracle = 정답을 보고 고른 사후 기준, 배포 불가)",
        "",
        f"- 최고 Fixed-K = K={R['best_fixed_k']}, Oracle B - 최고 Fixed-K 정확도 = {f(R['headroom_oracleB_minus_best_fixed'])}",
        "",
        "| Oracle | Acc | avg K | avg in tok | "
        + " | ".join(f"vs K={k}: Acc 차 [CI] / tok 차" for k in ks)
        + " |",
        "|---" * (4 + len(ks)) + "|",
    ]
    for o in R["oracles"]:
        L.append(
            f"| {o['policy']} | {f(o['accuracy'])} | {f(o['avg_k'], 2)} | {f(o['avg_input_tokens'], 0)} | "
            + " | ".join(
                f"{ci(o['vs_fixed'][str(k)]['compare']['bootstrap'])} / {o['vs_fixed'][str(k)]['input_token_gap']:+.0f}"
                for k in ks
            )
            + " |"
        )
    L += [
        "",
        f"- Oracle latency 는 고른 K 의 측정값 재조합 ({RET_NOTE_KO}, 실행 시 동시성 그대로). 동시 요청 환경 성능이 아니다.",
        "",
    ]
    sb = R["full_doc_subset"]
    L += [
        "",
        f"## D10 실제 입력 문서 수 · 빈 문서 ({sb['definition']})",
        "",
        "| K | 비어 있지 않은 문서 수 분포 | 빈 문서 포함 질문 |",
        "|---|---|---|",
    ]
    for k, v in R["doc_counts"].items():
        L.append(f"| {k} | {v['nonempty_doc_count_dist']} | {v['n_with_empty']} |")
    L += [
        "",
        f"- 문서 {ks[-1]}개 완전 subset n={sb['n_full']}, 빈 문서 포함 n={sb['n_with_empty']}",
        "",
        "| 집합 | " + " | ".join(f"Acc K{k}" for k in ks) + " |",
        "|---" * (1 + len(ks)) + "|",
    ]
    for nm, key in (
        ("전체", "acc_all"),
        ("문서 완전", "acc_full_docs"),
        ("빈 문서 포함", "acc_with_empty_docs"),
    ):
        accs = sb.get(key) or {}
        L.append(f"| {nm} | " + " | ".join(f(accs.get(str(k))) for k in ks) + " |")
    for t in sb.get("transitions_full_docs") or []:
        L.append(
            f"- 문서 완전 subset {t['from']}→{t['to']}: gain {t['gained']} / loss {t['lost']}, {ci(t['bootstrap'])}, McNemar p {f(t['mcnemar_exact_p'], 4)}"
        )
    if sb.get("oracleB_full_docs"):
        L.append(f"- 문서 완전 subset Oracle B: {f(sb['oracleB_full_docs']['accuracy'])}")
    L += [
        "",
        "## D11 출력 품질 (max_tokens=100)",
        "",
        "| K | finish=length | 출력 토큰 >= 100 | 평균 출력 토큰 | 여러 줄 | Comment | Question: | Instruction: | Answer: | Note: | 빈 출력 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for q in R["output_quality"]:
        L.append(
            f"| {q['K']} | {f(q['finish_length_rate'])} | {f(q['output_tokens_ge_max_rate'])} | {f(q['output_tokens_mean'], 1)} | {f(q['rate_multi_line'])} | "
            f"{f(q['rate_comment'])} | {f(q['rate_question_marker'])} | {f(q['rate_instruction_marker'])} | {f(q['rate_answer_marker'])} | {f(q['rate_note_marker'])} | {f(q['rate_empty'])} |"
        )
    fa = R["first_answer_eval"]
    L += [
        "",
        "## D12 첫 답변 보조 평가 (공식 official_match 결과는 그대로 주 지표)",
        "",
        f"- 정의: {fa['definition']}. 공식 postprocess 는 줄바꿈을 지우고 출력 전체를 이어 붙여 substring 판정 -> 뒤 군더더기에서 정답 문자열이 맞아도 공식은 정답",
        "",
        "| K | 공식 Acc | 첫 답변 Acc | 공식만 정답 | 첫 답변만 정답 | McNemar p |",
        "|---|---|---|---|---|---|",
    ]
    for x in fa["per_k"]:
        L.append(
            f"| {x['K']} | {f(x['acc_official'])} | {f(x['acc_first_answer'])} | {x['official_only']} | {x['first_answer_only']} | {f(x['mcnemar_exact_p'], 4)} |"
        )
    L.append(f"- 첫 답변 기준 패턴: {fa['patterns']}")
    for t in fa["transitions"]:
        L.append(
            f"- 첫 답변 기준 {t['from']}→{t['to']}: gain {t['gained']} / loss {t['lost']}, {ci(t['bootstrap'])}"
        )
    L.append("- 공식만 정답 예시: detail.json `first_answer_eval.per_k[*].examples_official_only`")

    return "\n".join(L)


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(
            {
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                for k, v in r.items()
            }
            for r in rows
        )


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "prelim" / "analysis"))
    a = ap.parse_args(argv)
    rows, qs, ks, qinfo, check = load(a.runs)
    if len(qs) < 2 or len(ks) < 2:
        raise SystemExit(f"분석할 행 부족: 질문 {len(qs)}, K {ks}")
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    random.seed(a.seed)
    R = analyze(rows, qs, ks, qinfo, a.n_boot, a.seed)
    picks = R.pop("_adaptive_picks")
    k10 = {}
    for rd in a.runs:
        p = Path(rd) / "k10_check.json"
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))
            k10[Path(rd).name] = {k: v for k, v in c.items() if k != "prediction_diffs"}
    R["figures"] = figures(d, R)
    R["k10_check"] = k10
    R["check"] = check
    R["retrieval_note"] = RET_NOTE_KO
    (d / "detail.json").write_text(
        json.dumps(R, indent=2, ensure_ascii=False, default=str), "utf-8"
    )
    write_csv(d / "patterns.csv", R["patterns"])
    write_csv(
        d / "transitions.csv",
        [
            {**t, "ci95_low": t["bootstrap"]["ci95"][0], "ci95_high": t["bootstrap"]["ci95"][1]}
            for t in R["transitions"]
        ],
    )
    write_csv(d / "per_k_latency.csv", [{"retrieval_excluded": True, **r} for r in R["per_k"]])
    if R.get("score_vs_correct"):
        write_csv(d / "score_bins.csv", R["score_vs_correct"]["bins"])
    if picks:
        write_csv(
            d / "adaptive_k.csv",
            [{"question_index": i, **{f"count_B{b}": picks[b][i] for b in picks}} for i in qs],
        )
    text = render(a.name, R, check, k10)
    (d / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
