# ruff: noqa: E501
"""Fixed-K 결과 분석 (GPU / LLM 호출 없음): K별 집계, K=ref 대비 회귀·개선, Oracle A/B, 검색 특징 기반
회귀 예측 가능성 (LR / RF, stratified CV), Adaptive-k (최대 인접 점수 차) baseline.

    uv run python experiments/prelim/analyze_fixed_k.py results/prelim/fixed_k/fk100 --name fk100
-> results/prelim/analysis/<name>/
   report.md, summary.json, per_k.csv, flips.csv, oracle.csv, patterns.csv,
   predict.json, predict_oof.csv, features.csv, fig_*.png

정의
  correct      = official_match (공식 eval.py match, 대소문자 구분 substring). acc_normalized 도 병기
  ref K        = 실행한 K 중 최대 (기본 10 = 기존 Vanilla RAG 와 같은 입력)
  회귀 (lost)  = ref K 정답 & K 오답 / 개선 (gained) = ref K 오답 & K 정답
  Oracle A     = ref K 정답이면 정답을 유지하는 가장 작은 K, 아니면 최소 K
  Oracle B     = 어느 K 에서든 정답이면 정답인 가장 작은 K, 아니면 최소 K
  Oracle 은 배포 가능한 기법이 아니다: 관측된 K 후보 안에서 정답을 보고 고른 사후 기준이다.
  Oracle latency 는 고른 K 의 측정값을 재조합한 추정이며 (동시 1 순차 실행), 동시 요청 성능이 아니다.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from fk_common import ROOT, final_rows, read_jsonl  # noqa: E402
from fk_scores import adaptive_k, availability, features_prefix  # noqa: E402
from prelim_plot import SERIES, bar_labels, plt_mod, save  # noqa: E402

MIN_CLASS = 8  # 클래스당 최소 표본 (이보다 적으면 모델을 학습하지 않고 보고만)


# ---------------------------------------------------------------- helpers
def pct(xs, q):
    xs = [x for x in xs if x is not None]
    return float(np.percentile(xs, q)) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(sum(xs) / len(xs)) if xs else None


def rel_red(x, base):
    return None if x is None or not base else 1 - x / base


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load(run_dirs: list[str]) -> tuple[dict, list[int], list[int], dict, dict]:
    """(qi, K) -> row (성공만), 공통 질문, K 목록, 질문 정보, 데이터 점검."""
    rows, qinfo, plans = {}, {}, []
    for rd in run_dirs:
        d = Path(rd)
        plans.append(json.loads((d / "plan.json").read_text(encoding="utf-8")))
        for r in final_rows(d):
            if r.get("error") is None:
                rows[(r["question_index"], r["K"])] = r
        for q in read_jsonl(d / "questions.jsonl"):
            qinfo[q["question_index"]] = q
    ks = sorted({k for _, k in rows})
    qs = sorted({i for i, _ in rows})
    common = [i for i in qs if all((i, k) in rows for k in ks)]
    planned = sorted({i for p in plans for i in p["indices"]})
    check = {
        "planned_questions": len(planned),
        "questions_with_any_row": len(qs),
        "questions_all_k": len(common),
        "dropped_incomplete": sorted(set(qs) - set(common))[:50],
        "missing_planned": len(set(planned) - set(qs)),
        "ks": ks,
        "same_question_ids_across_k": True,  # common 으로 강제 (조건별 같은 질문)
    }
    return rows, common, ks, qinfo, check


# ---------------------------------------------------------------- section 2
def per_k(rows, qs, ks) -> tuple[list[dict], list[dict]]:
    ref = max(ks)
    c_ref = {i: rows[(i, ref)]["official_match"] for i in qs}
    n_ref_correct = sum(c_ref.values())
    base = {
        "e2e": mean(rows[(i, ref)]["e2e_latency"] for i in qs),
        "gen": mean(rows[(i, ref)]["generation_latency"] for i in qs),
        "tok": mean(rows[(i, ref)]["input_tokens"] for i in qs),
    }
    out, flips = [], []
    for k in ks:
        rs = [rows[(i, k)] for i in qs]
        e2e = [r["e2e_latency"] for r in rs]
        gen = [r["generation_latency"] for r in rs]
        ttft = [r.get("ttft") for r in rs]
        lost = [i for i in qs if c_ref[i] and not rows[(i, k)]["official_match"]]
        gained = [i for i in qs if not c_ref[i] and rows[(i, k)]["official_match"]]
        m_e2e, m_tok = mean(e2e), mean(r["input_tokens"] for r in rs)
        out.append(
            {
                "K": k,
                "n": len(rs),
                "accuracy": mean(r["official_match"] for r in rs),
                "accuracy_normalized": mean(r["acc_normalized"] for r in rs),
                "e2e_mean": m_e2e,
                "e2e_median": pct(e2e, 50),
                "e2e_p95": pct(e2e, 95),
                "gen_mean": mean(gen),
                "gen_median": pct(gen, 50),
                "gen_p95": pct(gen, 95),
                "ttft_mean": mean(ttft),
                "ttft_median": pct(ttft, 50),
                "ttft_p95": pct(ttft, 95),
                "ttft_measured": sum(x is not None for x in ttft),
                "input_tokens_mean": m_tok,
                "output_tokens_mean": mean(r["output_tokens"] for r in rs),
                "input_docs_mean": mean(r["actual_input_doc_count"] for r in rs),
                "latency_reduction_vs_ref": rel_red(m_e2e, base["e2e"]),
                "input_token_reduction_vs_ref": rel_red(m_tok, base["tok"]),
                "lost_vs_ref": len(lost),
                "gained_vs_ref": len(gained),
                "ref_correct": n_ref_correct,
                "regression_rate_of_ref_correct": len(lost) / n_ref_correct
                if n_ref_correct
                else None,
                "exceeds_context": sum(bool(r.get("exceeds_context")) for r in rs),
                "finish_length": sum(r.get("finish_reason") == "length" for r in rs),
            }
        )
        for i in lost + gained:
            flips.append(
                {
                    "K": k,
                    "question_index": i,
                    "type": "lost" if i in lost else "gained",
                    "question": rows[(i, k)]["question"],
                    "gold": "|".join(rows[(i, k)]["gold_answers"]),
                    "pred_ref": rows[(i, ref)]["prediction"],
                    "pred_k": rows[(i, k)]["prediction"],
                }
            )
    return out, flips


def patterns(rows, qs, ks) -> list[dict]:
    c = Counter("".join(str(rows[(i, k)]["official_match"]) for k in ks) for i in qs)
    return [
        {"pattern_" + "_".join(f"K{k}" for k in ks): p, "n": n, "frac": n / len(qs)}
        for p, n in c.most_common()
    ]


def choose(rows, qs, ks, rule: str) -> dict[int, int]:
    ref, kmin = max(ks), min(ks)
    out = {}
    for i in qs:
        ok = [k for k in ks if rows[(i, k)]["official_match"]]
        if rule == "A":
            out[i] = min(ok) if rows[(i, ref)]["official_match"] else kmin
        elif rule == "B":
            out[i] = min(ok) if ok else kmin
        else:
            raise ValueError(rule)
    return out


def policy_eval(rows, qs, ks, pick: dict[int, int], name: str) -> dict:
    ref = max(ks)
    ch = [rows[(i, pick[i])] for i in qs]
    tok_ref = mean(rows[(i, ref)]["input_tokens"] for i in qs)
    e2e_ref = mean(rows[(i, ref)]["e2e_latency"] for i in qs)
    tok = mean(r["input_tokens"] for r in ch)
    e2e = [r["e2e_latency"] for r in ch]
    c_ref = {i: rows[(i, ref)]["official_match"] for i in qs}
    return {
        "policy": name,
        "n": len(qs),
        "k_distribution": {str(k): sum(pick[i] == k for i in qs) for k in ks},
        "accuracy": mean(r["official_match"] for r in ch),
        "accuracy_ref": mean(c_ref.values()),
        "avg_k": mean(pick[i] for i in qs),
        "avg_input_tokens": tok,
        "input_token_reduction_vs_ref": rel_red(tok, tok_ref),
        "latency_estimate_mean": mean(e2e),
        "latency_estimate_median": pct(e2e, 50),
        "latency_estimate_p95": pct(e2e, 95),
        "latency_reduction_vs_ref": rel_red(mean(e2e), e2e_ref),
        "regression_count": sum(
            1 for i in qs if c_ref[i] and not rows[(i, pick[i])]["official_match"]
        ),
        "improvement_count": sum(
            1 for i in qs if not c_ref[i] and rows[(i, pick[i])]["official_match"]
        ),
    }


# ---------------------------------------------------------------- section 3
FEATURE_NOTE = (
    "entropy = softmax(점수, 온도 1) 의 Shannon entropy (자연로그, 앞 10문서). 문서 간 유사도는 "
    "저장된 문서 임베딩이 없어 계산하지 않음. 정답·생성 결과·실행시간은 특징에 쓰지 않음"
)


def features(q: dict) -> dict | None:
    s = q.get("retrieval_scores")
    if not s or any(x is None for x in s):
        return None
    s = [float(x) for x in s]
    a = np.array(s)
    gaps = [s[i] - s[i + 1] for i in range(len(s) - 1)]
    g = int(np.argmax(gaps))
    z = a - a.max()
    p = np.exp(z) / np.exp(z).sum()
    dw = np.array(q.get("doc_words") or [0] * len(s), dtype=float)
    f = {
        "top1": s[0],
        "top1_top2": s[0] - s[1],
        "top1_top3": s[0] - s[2],
        "top1_top5": s[0] - s[4],
        "top1_top10": s[0] - s[min(9, len(s) - 1)],
        "score_mean": float(a.mean()),
        "score_std": float(a.std()),
        "score_min": float(a.min()),
        "score_max": float(a.max()),
        "max_adj_gap": gaps[g],
        "max_adj_gap_pos": g + 1,  # gap 앞쪽 문서 수 (= adaptive-k 의 k)
        "score_entropy": float(-(p * np.log(p + 1e-300)).sum()),
        "question_words": q.get("question_words"),
        "doc_words_mean": float(dw.mean()),
        "doc_words_std": float(dw.std()),
        "doc_words_min": float(dw.min()),
        "doc_words_max": float(dw.max()),
        "top1_doc_words": float(dw[0]),
        "n_empty_docs": int((dw == 0).sum()),
    }
    return f


def adaptive_k_pick(feat: dict, ks: list[int]) -> int:
    """최대 인접 점수 차 위치 k* 를 덮는 가장 작은 후보 K (없으면 최대 K)."""
    k_star = feat["max_adj_gap_pos"]
    return min((k for k in ks if k >= k_star), default=max(ks))


def predict(rows, qs, ks, feats: dict[int, dict], seed: int) -> dict:
    ref = max(ks)
    out: dict = {"feature_note": FEATURE_NOTE, "tasks": {}, "oof": []}
    if not feats:
        out["status"] = "no_features (이 feature set 의 연속 유효 점수를 가진 질문 없음)"
        return out
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    names = list(next(iter(feats.values())).keys())
    for k in [k for k in (1, 3, 5) if k in ks and k < ref]:
        pool = [i for i in qs if rows[(i, ref)]["official_match"] and i in feats]
        y = np.array([int(not rows[(i, k)]["official_match"]) for i in pool])
        X = np.array([[feats[i][n] for n in names] for i in pool], dtype=float)
        n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
        t = {
            "task": f"K=ref({ref}) 정답 질문에서 K={k} 사용 시 회귀",
            "n": len(y),
            "n_positive_regress": n_pos,
            "n_negative": n_neg,
            "prevalence": n_pos / len(y) if len(y) else None,
        }
        # 단일 특징 AUROC (방향: 높을수록 회귀 위험이 크도록 부호 선택 없이 그대로 + 반대 중 큰 값 아님)
        if n_pos and n_neg:
            t["univariate_auroc"] = {
                n: float(roc_auc_score(y, X[:, j])) for j, n in enumerate(names) if np.std(X[:, j])
            }
            ak = np.array([adaptive_k_pick(feats[i], ks) for i in pool])
            # adaptive-k: 고른 K 가 이 K 이하이면 "회귀 없음" 으로 보는 규칙 -> 점수 = -(k*)
            t["adaptive_k_baseline"] = {
                "score": "max_adj_gap_pos (클수록 작은 K 에서 회귀 위험이 크다고 봄)",
                "auroc": float(roc_auc_score(y, X[:, names.index("max_adj_gap_pos")])),
                "auprc": float(average_precision_score(y, X[:, names.index("max_adj_gap_pos")])),
                "rule_predict_regress_if_chosen_k_gt": k,
                "rule_precision": float(precision_score(y, (ak > k).astype(int), zero_division=0)),
                "rule_recall": float(recall_score(y, (ak > k).astype(int), zero_division=0)),
            }
        if min(n_pos, n_neg) < MIN_CLASS:
            t["status"] = (
                f"skipped: 소수 클래스 {min(n_pos, n_neg)} < {MIN_CLASS} (모델 학습 안 함)"
            )
            out["tasks"][f"K{k}"] = t
            continue
        n_splits = min(5, n_pos, n_neg)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        models = {
            "logreg": lambda: make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0),
            ),
            "random_forest": lambda: RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=seed,
            ),
        }
        t["cv"] = (
            f"StratifiedKFold(n_splits={n_splits}, shuffle, seed={seed}); 질문당 1행 (누수 없음)"
        )
        t["models"] = {}
        for mn, mk in models.items():
            oof = np.zeros(len(y))
            for tr, te in skf.split(X, y):
                m = mk()
                m.fit(X[tr], y[tr])
                oof[te] = m.predict_proba(X[te])[:, 1]
            pred = (oof >= 0.5).astype(int)
            t["models"][mn] = {
                "auroc": float(roc_auc_score(y, oof)),
                "auprc": float(average_precision_score(y, oof)),
                "precision@0.5": float(precision_score(y, pred, zero_division=0)),
                "recall@0.5": float(recall_score(y, pred, zero_division=0)),
            }
            for i, p_, yy in zip(pool, oof, y, strict=True):
                out["oof"].append(
                    {"task_K": k, "model": mn, "question_index": i, "y_regress": int(yy), "p": p_}
                )
            if mn == "random_forest":
                m = mk().fit(X, y)
                imp = sorted(zip(names, m.feature_importances_, strict=True), key=lambda x: -x[1])
                t["rf_importance_full_fit"] = {n: float(v) for n, v in imp[:10]}
        t["status"] = "ok"
        out["tasks"][f"K{k}"] = t
    return out


# ---------------------------------------------------------------- figures
def figures(d: Path, pk: list[dict], oracles: list[dict], ks: list[int]) -> list[str]:
    plt = plt_mod()
    figs = []
    xs = [str(r["K"]) for r in pk]
    # 1 accuracy / latency (두 패널, 단일 y축씩)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.6))
    b = a1.bar(xs, [100 * r["accuracy"] for r in pk], color=SERIES[0], width=0.55)
    bar_labels(a1, b)
    a1.set_title("Accuracy (official match, %)")
    a1.set_xlabel("K (top-K documents)")
    a1.set_ylim(0, 100)
    a2.plot(xs, [r["e2e_mean"] for r in pk], marker="o", lw=2, color=SERIES[0], label="mean")
    a2.plot(xs, [r["e2e_median"] for r in pk], marker="o", lw=2, color=SERIES[1], label="median")
    a2.plot(xs, [r["e2e_p95"] for r in pk], marker="o", lw=2, color=SERIES[2], label="P95")
    a2.set_title("Latency per request (s, retrieval excluded)")
    a2.set_xlabel("K")
    a2.set_ylim(bottom=0)
    a2.legend()
    figs.append(save(fig, d / "fig1_k_accuracy_latency.png", "concurrency 1, top-10 replay"))
    # 2 input tokens
    fig, ax = plt.subplots(figsize=(5, 3.6))
    b = ax.bar(xs, [r["input_tokens_mean"] for r in pk], color=SERIES[0], width=0.55)
    bar_labels(ax, b, "{:.0f}")
    ax.set_title("Mean input tokens")
    ax.set_xlabel("K")
    figs.append(save(fig, d / "fig2_k_input_tokens.png"))
    # 3 regression / improvement vs ref
    ref = max(ks)
    sub = [r for r in pk if r["K"] != ref]
    if sub:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        x = np.arange(len(sub))
        w = 0.36
        b1 = ax.bar(x - w / 2, [r["lost_vs_ref"] for r in sub], w, color=SERIES[1], label="lost")
        b2 = ax.bar(
            x + w / 2, [r["gained_vs_ref"] for r in sub], w, color=SERIES[0], label="gained"
        )
        bar_labels(ax, b1, "{:.0f}")
        bar_labels(ax, b2, "{:.0f}")
        ax.set_xticks(x, [str(r["K"]) for r in sub])
        ax.set_xlabel("K")
        ax.set_title(f"Flips vs K={ref} (questions)")
        ax.legend()
        figs.append(save(fig, d / "fig3_k_regression_improvement.png"))
    # 4 oracle K distribution
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(ks))
    w = 0.8 / max(1, len(oracles))
    for n, o in enumerate(oracles):
        vals = [o["k_distribution"][str(k)] for k in ks]
        bb = ax.bar(
            x + (n - (len(oracles) - 1) / 2) * w, vals, w, color=SERIES[n], label=o["policy"]
        )
        bar_labels(ax, bb, "{:.0f}")
    ax.set_xticks(x, [str(k) for k in ks])
    ax.set_xlabel("chosen K")
    ax.set_title("Oracle K distribution (questions)")
    ax.legend()
    figs.append(
        save(
            fig,
            d / "fig4_oracle_k_distribution.png",
            "Oracle = post-hoc, uses gold answers; not deployable",
        )
    )
    return figs


# ---------------------------------------------------------------- report
def f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def render(name, check, pk, oracles, adaptive, pred, k10_checks) -> str:
    ref = check["ks"][-1]
    L = [
        f"# Fixed-K 분석 {name}",
        "",
        "> 실제 측정 (동시 1, 검색 재생: retrieval latency 미포함). Oracle 은 정답을 보고 고른 사후 기준.",
        "",
        "## 데이터 점검",
        "",
        f"- 계획 질문 {check['planned_questions']}, 행이 있는 질문 {check['questions_with_any_row']} 중 모든 K 완료 "
        f"{check['questions_all_k']} (집계는 모든 K 에서 성공한 같은 질문만)",
        f"- K: {check['ks']}",
    ]
    for rd, c in k10_checks.items():
        L.append(
            f"- K=10 vs 기존 Vanilla RAG ({rd}): verdict **{c.get('verdict')}**, "
            f"prediction 동일 {c.get('prediction_identical')}/{c.get('n_compared')}, "
            f"prompt tokens 동일 {c.get('prompt_tokens_identical')}, llm_diff {c.get('llm_diff')}"
        )
    L += [
        "",
        "## K 별",
        "",
        "| K | n | Acc | Acc(norm) | E2E mean | median | P95 | TTFT med | in tok | out tok | "
        f"latency 감소 vs K={ref} | token 감소 | lost | gained | 회귀율 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in pk:
        L.append(
            f"| {r['K']} | {r['n']} | {f(r['accuracy'])} | {f(r['accuracy_normalized'])} | "
            f"{f(r['e2e_mean'])} | {f(r['e2e_median'])} | {f(r['e2e_p95'])} | {f(r['ttft_median'])} | "
            f"{f(r['input_tokens_mean'], 0)} | {f(r['output_tokens_mean'], 1)} | "
            f"{f(r['latency_reduction_vs_ref'])} | {f(r['input_token_reduction_vs_ref'])} | "
            f"{r['lost_vs_ref']} | {r['gained_vs_ref']} | {f(r['regression_rate_of_ref_correct'])} |"
        )
    L += [
        "",
        "## Oracle / Adaptive-k (관측 K 후보 안에서 재조합)",
        "",
        "| 정책 | Acc | avg K | avg in tok | token 감소 | latency 추정 mean | P95 | 회귀 | 개선 | K 분포 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for o in [*oracles, *[x for x in adaptive if "k_distribution" in x]]:
        L.append(
            f"| {o['policy']} | {f(o['accuracy'])} | {f(o['avg_k'], 2)} | "
            f"{f(o['avg_input_tokens'], 0)} | {f(o['input_token_reduction_vs_ref'])} | "
            f"{f(o['latency_estimate_mean'])} | {f(o['latency_estimate_p95'])} | "
            f"{o['regression_count']} | {o['improvement_count']} | {o['k_distribution']} |"
        )
    L += [
        "",
        "- Oracle A: 기존 정답 보존을 위한 입력 비용 하한. Oracle B: 관측 K 후보 안 정확도 상한.",
        "- latency 추정 = 고른 K 의 측정값 재조합 (순차, 동시 1). 동시 요청 환경 성능 아님.",
        "- Adaptive-k (EMNLP 2025 규칙): 정렬 점수 최대 인접 차 앞 문서 수 + buffer B, 관측 K 로 올림 근사. "
        "top10 은 10개 점수가 모두 있는 질문만 (질문 집합이 다름).",
        *[
            f"- {x['policy']}: {x.get('status')} {x.get('chosen_count_distribution', '')}"
            for x in adaptive
        ],
        "",
        "## 검색 특징 기반 회귀 예측",
        "",
        f"- {pred.get('feature_note')}",
    ]
    for fs, pr in pred.items():
        av = pr.get("availability") or {}
        L.append(
            f"### feature set {fs}: 유효 {av.get('n_valid')}/{av.get('n_total')}, 제외 사유 {av.get('excluded')}"
        )
        if pr.get("status"):
            L.append(f"- **{pr['status']}**")
        for key, t in pr.get("tasks", {}).items():
            L.append(
                f"- **{key}** {t['task']}: n={t['n']}, 회귀 {t['n_positive_regress']} "
                f"(prevalence {f(t['prevalence'])}), status: {t['status']}"
            )
            for mn, m in (t.get("models") or {}).items():
                L.append(
                    f"  - {mn}: AUROC {f(m['auroc'])}, AUPRC {f(m['auprc'])} "
                    f"(prevalence {f(t['prevalence'])}), P/R@0.5 {f(m['precision@0.5'])}/"
                    f"{f(m['recall@0.5'])}"
                )
            if t.get("adaptive_k_baseline"):
                bb = t["adaptive_k_baseline"]
                L.append(
                    f"  - max-gap 위치 단일 점수: AUROC {f(bb['auroc'])}, AUPRC {f(bb['auprc'])}"
                )
    L.append("")
    return "\n".join(L)


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "runs", nargs="+", help="fixed_k run 폴더 (여러 개면 합침: 같은 질문·K 중복 금지)"
    )
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "prelim" / "analysis"))
    a = ap.parse_args(argv)
    rows, qs, ks, qinfo, check = load(a.runs)
    if not qs or len(ks) < 2:
        raise SystemExit(f"분석할 행 부족: 질문 {len(qs)}, K {ks}")
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    pk, flips = per_k(rows, qs, ks)
    pats = patterns(rows, qs, ks)
    oracles = [
        policy_eval(rows, qs, ks, choose(rows, qs, ks, "A"), "Oracle A"),
        policy_eval(rows, qs, ks, choose(rows, qs, ks, "B"), "Oracle B"),
    ]
    # 점수 null 은 대체하지 않는다: feature set 별로 연속 유효 점수가 있는 질문만 (fk_scores)
    avail = availability(qinfo, qs)
    fsets = {
        m: {i: ft for i in qs if (ft := features_prefix(qinfo.get(i, {}), m)) is not None}
        for m in (5, 10)
    }
    feats = fsets[5]
    pred = {
        f"top{m}": predict(rows, qs, ks, fs, a.seed) | {"availability": avail[f"top{m}"]}
        for m, fs in fsets.items()
    }
    adaptive = []
    for m, b in ((10, 5), (5, 5), (5, 0)):
        fs = fsets[m]
        sub = [i for i in qs if i in fs]
        name = f"Adaptive-k top{m} B={b}"
        if not sub:
            adaptive.append(
                {
                    "policy": name,
                    "status": f"불가: top{m} 연속 점수 보유 질문 0 ({avail[f'top{m}']['excluded']})",
                }
            )
            continue
        cnt = {
            i: adaptive_k([float(x) for x in qinfo[i]["retrieval_scores"][:m]], b)["count"]
            for i in sub
        }
        pick = {i: min((k for k in ks if k >= cnt[i]), default=max(ks)) for i in sub}
        pe = policy_eval(rows, sub, ks, pick, name)
        pe["status"] = f"ok (n={len(sub)}/{len(qs)}" + (
            ", 다른 정책과 질문 집합이 다름)" if len(sub) < len(qs) else ")"
        )
        pe["chosen_count_distribution"] = dict(sorted(Counter(cnt.values()).items()))
        pe["n_exact_observed"] = sum(1 for i in sub if cnt[i] in ks)
        pe["note"] = (
            "원 논문 B=5" if b == 5 else "B=0 비교용 변형"
        ) + "; 관측 K 에 없는 선택 수는 올림 근사"
        adaptive.append(pe)
    k10 = {}
    for rd in a.runs:
        p = Path(rd) / "k10_check.json"
        if p.exists():
            k10[Path(rd).name] = json.loads(p.read_text(encoding="utf-8"))
    figs = figures(d, pk, oracles, ks)
    summary = {
        "runs": a.runs,
        "check": check,
        "per_k": pk,
        "oracles": oracles,
        "adaptive_k": adaptive,
        "k10_check": {
            k: {kk: vv for kk, vv in v.items() if kk != "prediction_diffs"} for k, v in k10.items()
        },
        "n_with_features": {f"top{m}": len(fs) for m, fs in fsets.items()},
        "feature_availability": avail,
        "figures": figs,
        "notes": [
            "Oracle 은 배포 불가 사후 기준 (정답 사용). latency 는 측정값 재조합 추정 (동시 1).",
            "retrieval latency 미포함 (top-10 재생).",
        ],
    }
    (d / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    pred_oof = [{"feature_set": fs, **r} for fs, pr in pred.items() for r in pr.pop("oof", [])]
    (d / "predict.json").write_text(json.dumps(pred, indent=2, ensure_ascii=False), "utf-8")
    write_csv(d / "per_k.csv", pk)
    write_csv(d / "flips.csv", flips)
    write_csv(d / "patterns.csv", pats)
    write_csv(
        d / "oracle.csv",
        [
            {**o, "k_distribution": json.dumps(o["k_distribution"])}
            for o in oracles + [x for x in adaptive if "k_distribution" in x]
        ],
    )
    write_csv(d / "predict_oof.csv", pred_oof)
    write_csv(d / "features.csv", [{"question_index": i, **v} for i, v in feats.items()])
    text = render(a.name, check, pk, oracles, adaptive, pred, k10)
    (d / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
