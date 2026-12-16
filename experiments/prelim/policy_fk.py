# ruff: noqa: E501
"""K 선택 정책 예비 평가 (Fixed-K 결과 재조합, GPU / LLM 호출 없음).

    uv run python experiments/prelim/policy_fk.py results/prelim/fixed_k/fk500 --name fk500_policy
-> results/prelim/analysis/<name>/{report.md, policy.json, policies.csv, transitions_pred.csv, oof.csv, fig_p*.png}

입력 특징: Top-5 검색 점수 feature set (fk_scores.features_prefix(q, 5)) + 문서·질문 길이. 생성 결과·정답·
실행시간은 특징에 쓰지 않는다. 점수 null 을 0 으로 대체하지 않는다 (Top-5 연속 점수가 없는 질문은 제외하고 수를 보고).

예측 (3-class, 전체 질문): 전이 a->b 마다 gain (오답->정답) / loss (정답->오답) / unchanged.
  5-fold StratifiedKFold (모든 과제가 같은 fold 배정 사용: 질문이 학습과 평가에 섞이지 않음), OOF 확률.
  모델: 다항 Logistic Regression (표준화), Random Forest. 기준선: 학습 fold 의 클래스 비율 (prior).

정책 (후보 집합 S = {1,3,5} 와 {1,3,5,10} 따로):
  Proposed      U(1)=0, U(K)=P_gain(1->K) - P_loss(1->K) (OOF), argmax (동점이면 작은 K)
  Proposed-cost U(K) - lam * (tok(K) - tok(1)) / 1000. tok 는 그 질문의 prompt 토큰 수 (생성 전에 계산 가능).
                lam 은 사전 고정 grid (평가 데이터로 고르지 않음, 모두 보고).
  Fixed K, Oracle A/B (S 안, 정답 사용 사후 기준), Random K (Proposed 와 같은 평균 입력 토큰, 기대값 + 표본),
  Adaptive-k (Top-5 점수에 원 논문 규칙: largest gap, tail cut int((N-1)*0.1), buffer B. N=5, B=5 면 항상 5개
  -> K=5 와 같음. B=0 변형은 비교용. 선택 수 2, 4 는 그 이상인 가장 작은 관측 K 로 올림 = 근사).
보고: Accuracy (official_match), normalized accuracy, gained / lost (vs K=1, vs 최고 Fixed), 평균 K, 평균 입력 토큰,
  TTFT·latency 재조합 추정 (**검색 시간 제외**, 실행 때의 동시성 그대로), paired bootstrap CI, McNemar exact.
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

from analyze_fixed_k import load, mean, pct  # noqa: E402
from analyze_fk_detail import (  # noqa: E402
    RET_NOTE,
    RET_NOTE_KO,
    adaptive_k,
    mcnemar_exact,
    paired_bootstrap,
)
from fk_common import ROOT  # noqa: E402
from fk_scores import availability, features_prefix  # noqa: E402
from prelim_plot import SERIES, TEXT2, bar_labels, plt_mod, save  # noqa: E402

CLASSES = ("unchanged", "gain", "loss")
LAMBDAS = (0.0, 0.02, 0.05, 0.1, 0.2)  # 1k 입력 토큰당 효용 감점 (사전 고정)
FEATURE_M = 5


def label(c_from: int, c_to: int) -> int:
    if not c_from and c_to:
        return 1
    if c_from and not c_to:
        return 2
    return 0


# ---------------------------------------------------------------- prediction
def oof_predict(X, y, folds, model_name: str, seed: int) -> np.ndarray:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    P = np.zeros((len(y), 3))
    for tr, te in folds:
        ytr = y[tr]
        present = sorted(set(ytr.tolist()))
        if model_name == "prior" or len(present) < 2:
            cnt = np.bincount(ytr, minlength=3).astype(float)
            P[te] = cnt / cnt.sum()
            continue
        if model_name == "logreg":
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
        else:
            m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=seed)
        m.fit(X[tr], ytr)
        pr = m.predict_proba(X[te])
        for j, c in enumerate(m.classes_):
            P[te, c] = pr[:, j]
    return P


def pred_metrics(y, P) -> dict:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    out = {"n": len(y), "class_counts": {CLASSES[c]: int((y == c).sum()) for c in range(3)}}
    out["log_loss"] = float(log_loss(y, np.clip(P, 1e-9, 1), labels=[0, 1, 2]))
    for c in (1, 2):
        yc = (y == c).astype(int)
        if 0 < yc.sum() < len(yc):
            out[f"auroc_{CLASSES[c]}"] = float(roc_auc_score(yc, P[:, c]))
            out[f"auprc_{CLASSES[c]}"] = float(average_precision_score(yc, P[:, c]))
            out[f"prevalence_{CLASSES[c]}"] = float(yc.mean())
        else:
            out[f"auroc_{CLASSES[c]}"] = None
    present = [c for c in range(3) if (y == c).any()]
    if len(present) == 3:
        out["macro_auroc_ovr"] = float(
            roc_auc_score(y, P, multi_class="ovr", average="macro", labels=[0, 1, 2])
        )
    out["accuracy_argmax"] = float((P.argmax(1) == y).mean())
    return out


# ---------------------------------------------------------------- policies
def eval_policy(name, pick: dict, rows, qs, refs: dict, n_boot, seed, note="") -> dict:
    ch = [rows[(i, pick[i])] for i in qs]
    corr = {i: rows[(i, pick[i])]["official_match"] for i in qs}
    out = {
        "policy": name,
        "note": note,
        "n": len(qs),
        "k_distribution": dict(sorted(Counter(pick.values()).items())),
        "accuracy": mean(r["official_match"] for r in ch),
        "accuracy_normalized": mean(r["acc_normalized"] for r in ch),
        "avg_k": mean(pick.values()),
        "avg_input_tokens": mean(r["input_tokens"] for r in ch),
        "ttft_mean_recombined": mean(r.get("ttft") for r in ch),
        "latency_mean_recombined": mean(r["e2e_latency"] for r in ch),
        "latency_p95_recombined": pct([r["e2e_latency"] for r in ch], 95),
    }
    for rn, rk in refs.items():
        base = [rows[(i, rk)]["official_match"] for i in qs]
        mine = [corr[i] for i in qs]
        g = sum(1 for a, b in zip(base, mine, strict=True) if not a and b)
        lo = sum(1 for a, b in zip(base, mine, strict=True) if a and not b)
        out[f"vs_{rn}"] = {
            "ref_k": rk,
            "gained": g,
            "lost": lo,
            "bootstrap": paired_bootstrap(base, mine, n_boot, seed),
            "mcnemar_exact_p": mcnemar_exact(g, lo),
        }
    return out


def random_matched(rows, qs, S, target_tok, n_draw, seed) -> dict:
    """평균 입력 토큰이 target 과 같도록 두 인접 K (토큰 순) 를 섞는 무작위 정책.

    기대 정확도는 해석적으로 (질문별 혼합), 표본 정확도는 n_draw 번 무작위 배정."""
    tok = {k: mean(rows[(i, k)]["input_tokens"] for i in qs) for k in S}
    ks = sorted(S, key=lambda k: tok[k])
    if target_tok <= tok[ks[0]]:
        mix = {ks[0]: 1.0}
    elif target_tok >= tok[ks[-1]]:
        mix = {ks[-1]: 1.0}
    else:
        for a, b in zip(ks, ks[1:], strict=False):
            if tok[a] <= target_tok <= tok[b]:
                w = (target_tok - tok[a]) / (tok[b] - tok[a]) if tok[b] > tok[a] else 0.0
                mix = {a: 1 - w, b: w}
                break
    exp_acc = sum(p * mean(rows[(i, k)]["official_match"] for i in qs) for k, p in mix.items())
    rng = np.random.default_rng(seed)
    kk, pp = list(mix), np.array(list(mix.values()))
    draws = []
    for _ in range(n_draw):
        pick = rng.choice(kk, size=len(qs), p=pp)
        draws.append(
            mean(rows[(i, int(k))]["official_match"] for i, k in zip(qs, pick, strict=True))
        )
    return {
        "mix": {str(k): round(float(v), 3) for k, v in mix.items()},
        "expected_accuracy": exp_acc,
        "expected_input_tokens": sum(p * tok[k] for k, p in mix.items()),
        "sampled_accuracy_mean": float(np.mean(draws)),
        "sampled_accuracy_95": [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ],
        "n_draw": n_draw,
    }


def oracle(rows, qs, S, rule) -> dict[int, int]:
    kmin, kmax = min(S), max(S)
    out = {}
    for i in qs:
        ok = [k for k in S if rows[(i, k)]["official_match"]]
        if rule == "A":
            out[i] = min(ok) if rows[(i, kmax)]["official_match"] else kmin
        else:
            out[i] = min(ok) if ok else kmin
    return out


def adaptive_pick(q, S, buffer) -> tuple[int, int]:
    """Top-5 점수에 원 규칙 적용 -> (선택 수, 관측 K 로 올린 값)."""
    a = adaptive_k([float(x) for x in q["retrieval_scores"][:FEATURE_M]], buffer)
    c = a["count"]
    return c, min((k for k in sorted(S) if k >= c), default=max(S))


# ---------------------------------------------------------------- main
def run(
    rows, qs_all, ks, qinfo, n_boot, seed, n_draw, model_names=("logreg", "random_forest")
) -> dict:
    from sklearn.model_selection import StratifiedKFold

    avail = availability(qinfo, qs_all)
    feats = {
        i: f for i in qs_all if (f := features_prefix(qinfo.get(i, {}), FEATURE_M)) is not None
    }
    qs = [i for i in qs_all if i in feats]
    names = sorted(next(iter(feats.values())).keys()) if feats else []
    X = np.array([[feats[i][n] for n in names] for i in qs], dtype=float)
    c = {(i, k): rows[(i, k)]["official_match"] for i in qs for k in ks}
    # 공통 fold: K=1 / 최대 K 정답 여부 (4 집단) 로 층화
    strat = np.array([c[(i, 1)] * 2 + c[(i, max(ks))] for i in qs])
    n_splits = max(2, min(5, int(min(Counter(strat.tolist()).values()))))
    folds = list(
        StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, strat)
    )
    trans = [(1, 3), (3, 5), (1, 5)] + [(a, 10) for a in (1, 3, 5) if 10 in ks]
    pred, P_by = {}, {}
    for a, b in trans:
        if a not in ks or b not in ks:
            continue
        y = np.array([label(c[(i, a)], c[(i, b)]) for i in qs])
        pred[f"{a}->{b}"] = {}
        for mn in ("prior", *model_names):
            P = oof_predict(X, y, folds, mn, seed)
            P_by[(a, b, mn)] = P
            pred[f"{a}->{b}"][mn] = pred_metrics(y, P)
    tok = {(i, k): rows[(i, k)]["input_tokens"] for i in qs for k in ks}
    sets = {"S135": [k for k in (1, 3, 5) if k in ks]}
    if 10 in ks:
        sets["S13510"] = [k for k in (1, 3, 5, 10) if k in ks]
    policies, oof_rows = {}, []
    for sname, S in sets.items():
        fixed_acc = {k: mean(c[(i, k)] for i in qs) for k in S}
        best = max(S, key=lambda k: (fixed_acc[k], -k))
        refs = {"K1": 1, f"best_fixed_K{best}": best}
        P = []
        for k in S:
            P.append(
                eval_policy(f"Fixed K={k}", dict.fromkeys(qs, k), rows, qs, refs, n_boot, seed)
            )
        for rule in ("A", "B"):
            P.append(
                eval_policy(
                    f"Oracle {rule}",
                    oracle(rows, qs, S, rule),
                    rows,
                    qs,
                    refs,
                    n_boot,
                    seed,
                    "사후 기준 (정답 사용), 배포 불가",
                )
            )
        for b in (5, 0):
            raw = {i: adaptive_pick(qinfo[i], S, b) for i in qs}
            n_exact = sum(1 for i in qs if raw[i][0] in S)
            P.append(
                eval_policy(
                    f"Adaptive-k top5 B={b}",
                    {i: raw[i][1] for i in qs},
                    rows,
                    qs,
                    refs,
                    n_boot,
                    seed,
                    ("원 논문 B=5" if b == 5 else "B=0 비교용 변형")
                    + f"; Top-5 점수만 사용; 선택 수 {dict(sorted(Counter(r[0] for r in raw.values()).items()))}, "
                    f"관측 K 와 일치 {n_exact}/{len(qs)} (나머지는 올림 근사)",
                )
            )
        for mn in model_names:
            U = {}
            for i_pos, i in enumerate(qs):
                u = {1: 0.0}
                for k in S:
                    if k == 1:
                        continue
                    Pk = P_by[(1, k, mn)][i_pos]
                    u[k] = float(Pk[1] - Pk[2])
                U[i] = u
                for k in S:
                    oof_rows.append(
                        {
                            "set": sname,
                            "model": mn,
                            "question_index": i,
                            "K": k,
                            "U": u.get(k, 0.0),
                            "tokens": tok[(i, k)],
                        }
                    )
            for lam in LAMBDAS:
                pick = {}
                for i in qs:
                    sc = {k: U[i].get(k, 0.0) - lam * (tok[(i, k)] - tok[(i, 1)]) / 1000 for k in S}
                    pick[i] = max(sorted(S), key=lambda k, sc=sc: (sc[k], -k))
                nm = f"Proposed[{mn}]" + ("" if lam == 0 else f" cost lam={lam}")
                pol = eval_policy(
                    nm, pick, rows, qs, refs, n_boot, seed, "OOF 확률 (5-fold), lam 사전 고정"
                )
                pol["random_matched"] = random_matched(
                    rows, qs, S, pol["avg_input_tokens"], n_draw, seed
                )
                P.append(pol)
        policies[sname] = {
            "candidates": S,
            "best_fixed": best,
            "fixed_acc": fixed_acc,
            "policies": P,
        }
    return {
        "n_total": len(qs_all),
        "n_used": len(qs),
        "feature_set": f"top{FEATURE_M}",
        "feature_names": names,
        "availability": avail,
        "folds": n_splits,
        "prediction": pred,
        "policy_sets": policies,
        "_oof": oof_rows,
    }


def f(x, nd=3):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def ci(b):
    return f"{b['diff']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"


def render(name, R) -> str:
    L = [
        f"# K 선택 정책 예비 평가 {name}",
        "",
        f"> **{RET_NOTE_KO}.** 모든 latency/TTFT 는 측정값 재조합 추정. 정답 = official_match. 생성 결과·정답은 특징에 쓰지 않음.",
        "",
        f"- 질문 {R['n_total']} 중 Top-{FEATURE_M} 연속 점수 보유 {R['n_used']} 사용 (null 대체 없음). 유효성: {json.dumps(R['availability'], ensure_ascii=False)}",
        f"- 특징 ({len(R['feature_names'])}): {', '.join(R['feature_names'])}",
        f"- CV: {R['folds']}-fold StratifiedKFold, 모든 과제 공통 fold, OOF 확률",
        "",
        "## 전이 3-class 예측 (OOF)",
        "",
        "| 전이 | 모델 | n | unchanged/gain/loss | log loss | AUROC gain | AUPRC gain (prev) | AUROC loss | AUPRC loss (prev) | macro AUROC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t, ms in R["prediction"].items():
        for mn, m in ms.items():
            cc = m["class_counts"]
            L.append(
                f"| {t} | {mn} | {m['n']} | {cc['unchanged']}/{cc['gain']}/{cc['loss']} | {f(m['log_loss'])} | {f(m.get('auroc_gain'))} | "
                f"{f(m.get('auprc_gain'))} ({f(m.get('prevalence_gain'))}) | {f(m.get('auroc_loss'))} | {f(m.get('auprc_loss'))} ({f(m.get('prevalence_loss'))}) | {f(m.get('macro_auroc_ovr'))} |"
            )
    L += [
        "",
        "- prior = 학습 fold 클래스 비율 (정보 없음 기준선). 모델 log loss 가 prior 보다 낮아야 예측력이 있다.",
        "",
    ]
    for s in R["policy_sets"].values():
        bf = s["best_fixed"]
        L += [
            f"## 정책 비교: 후보 K = {s['candidates']} (최고 Fixed = K={bf})",
            "",
            f"| 정책 | Acc | Acc(norm) | vs K=1 gain/loss | vs K=1 차 [CI] | vs K={bf} gain/loss | vs K={bf} 차 [CI] (McNemar p) | 평균 K | 평균 입력 tok | TTFT 평균* | latency 평균/P95* | 같은 비용 Random K (기대 Acc) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for p in s["policies"]:
            v1, vb = p["vs_K1"], p[f"vs_best_fixed_K{bf}"]
            rm = p.get("random_matched")
            L.append(
                f"| {p['policy']} | {f(p['accuracy'])} | {f(p['accuracy_normalized'])} | {v1['gained']}/{v1['lost']} | {ci(v1['bootstrap'])} | "
                f"{vb['gained']}/{vb['lost']} | {ci(vb['bootstrap'])} ({f(vb['mcnemar_exact_p'], 4)}) | {f(p['avg_k'], 2)} | {f(p['avg_input_tokens'], 0)} | "
                f"{f(p['ttft_mean_recombined'])} | {f(p['latency_mean_recombined'])}/{f(p['latency_p95_recombined'])} | "
                f"{f(rm['expected_accuracy']) + ' ' + str(rm['mix']) if rm else '-'} |"
            )
        L.append("")
        for p in s["policies"]:
            if p["note"]:
                L.append(f"- {p['policy']}: {p['note']}")
        L.append("")
    L += [
        f"\\* {RET_NOTE_KO}. 고른 K 의 측정값 재조합 추정 (실행 때의 동시성). 동시 요청 환경 성능 아님.",
        "- Oracle 은 정답을 본 사후 상한. Proposed 와 Random K 의 차이가 '예측이 주는 효과', Proposed 와 Oracle 의 차이가 남은 여지.",
        "- lam 은 평가 데이터로 고르지 않은 사전 고정 grid. 여러 lam 결과를 모두 표시한다 (최고값 선택 금지).",
        "",
    ]
    return "\n".join(L)


def figures(d: Path, R: dict) -> list[str]:
    plt = plt_mod()
    figs = []
    for sname, s in R["policy_sets"].items():
        fig, ax = plt.subplots(figsize=(7, 4.4))
        groups = [
            ("Fixed", lambda p: p["policy"].startswith("Fixed"), "o", SERIES[0]),
            ("Oracle (post-hoc)", lambda p: p["policy"].startswith("Oracle"), "D", SERIES[1]),
            ("Adaptive-k top5", lambda p: p["policy"].startswith("Adaptive"), "s", SERIES[3]),
            (
                "Proposed (logreg)",
                lambda p: p["policy"].startswith("Proposed[logreg]"),
                "^",
                SERIES[2],
            ),
            (
                "Proposed (RF)",
                lambda p: p["policy"].startswith("Proposed[random_forest]"),
                "v",
                SERIES[6],
            ),
        ]
        for lab, fn, mk, col in groups:
            ps = [p for p in s["policies"] if fn(p)]
            if ps:
                ax.scatter(
                    [p["avg_input_tokens"] for p in ps],
                    [100 * p["accuracy"] for p in ps],
                    marker=mk,
                    s=55,
                    color=col,
                    label=lab,
                    zorder=3,
                )
        for p in s["policies"]:
            if p["policy"].startswith("Fixed"):
                ax.annotate(
                    p["policy"].replace("Fixed ", ""),
                    (p["avg_input_tokens"], 100 * p["accuracy"]),
                    xytext=(5, -10),
                    textcoords="offset points",
                    fontsize=8,
                    color=TEXT2,
                )
        ax.set_xlabel("mean input tokens")
        ax.set_ylabel("accuracy (%)")
        ax.set_title(f"K selection policies, candidates {s['candidates']}")
        ax.legend(fontsize=7)
        figs.append(
            save(fig, d / f"fig_p1_policy_{sname}.png", "Oracle uses gold answers; " + RET_NOTE)
        )
    # prediction AUROC
    if R["prediction"]:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ts = list(R["prediction"])
        x = np.arange(len(ts))
        w = 0.2
        series = [(mn, cls) for mn in ("logreg", "random_forest") for cls in ("gain", "loss")]
        for n_, (mn, cls) in enumerate(series):
            vals = [R["prediction"][t].get(mn, {}).get(f"auroc_{cls}") or 0 for t in ts]
            b = ax.bar(x + (n_ - 1.5) * w, vals, w, color=SERIES[n_], label=f"{mn} {cls}")
            bar_labels(ax, b, "{:.2f}")
        ax.axhline(0.5, color=TEXT2, lw=1, ls="--")
        ax.set_xticks(x, ts)
        ax.set_ylim(0, 1)
        ax.set_ylabel("OOF AUROC")
        ax.set_title("Predictability of gain / loss when increasing K")
        ax.legend(fontsize=7, ncol=2)
        figs.append(
            save(
                fig,
                d / "fig_p2_transition_auroc.png",
                "0.5 = no signal; features = top-5 retrieval scores + lengths",
            )
        )
    return figs


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-draw", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "prelim" / "analysis"))
    a = ap.parse_args(argv)
    rows, qs, ks, qinfo, check = load(a.runs)
    if 1 not in ks:
        raise SystemExit("K=1 결과가 필요 (U(1)=0 기준)")
    d = Path(a.out_root) / a.name
    d.mkdir(parents=True, exist_ok=False)
    R = run(rows, qs, ks, qinfo, a.n_boot, a.seed, a.n_draw)
    oof = R.pop("_oof")
    R["check"] = check
    R["retrieval_note"] = RET_NOTE_KO
    R["figures"] = figures(d, R)
    (d / "policy.json").write_text(
        json.dumps(R, indent=2, ensure_ascii=False, default=str), "utf-8"
    )
    flat = []
    for sname, s in R["policy_sets"].items():
        for p in s["policies"]:
            flat.append(
                {
                    "set": sname,
                    **{
                        k: (json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v)
                        for k, v in p.items()
                    },
                }
            )
    for path, data in ((d / "policies.csv", flat), (d / "oof.csv", oof)):
        if data:
            keys = list(dict.fromkeys(k for r in data for k in r))
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=keys)
                w.writeheader()
                w.writerows(data)
    tp = [
        {
            "transition": t,
            "model": mn,
            **{k: v for k, v in m.items() if k != "class_counts"},
            **m["class_counts"],
        }
        for t, ms in R["prediction"].items()
        for mn, m in ms.items()
    ]
    if tp:
        keys = list(dict.fromkeys(k for r in tp for k in r))
        with open(d / "transitions_pred.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(tp)
    text = render(a.name, R)
    (d / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {d}")
    return d


if __name__ == "__main__":
    main()
