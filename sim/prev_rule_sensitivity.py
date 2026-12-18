"""原稿 5.5 節（結果 4，表 4）: 規則 P と，規則 L・F の第1希望配属率を比べる。

前年度の研究室の人気を ρ p_j + sqrt(1 - ρ²) ξ_j（ξ_j は標準正規分布）として前年度の学生の申告を生成し，
規則 P の定員と，今年度の申告による規則 L・F の定員で，正直な申告の DA の結果を比べる。
偽りの申告は調べないので，DA は 1 市場あたり数回しか呼ばない。
出力: results/prev_rule_sensitivity.csv（市場ごと）と _summary.csv（条件ごと）
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import da as da_impl
from capacity_manipulation import caps_from_counts, position_counts

ALPHAS = tuple(round(0.05 * k, 2) for k in range(11))  # 0, 0.05, ..., 0.5
GAMMAS = (0.0, 0.5, 1.0)
RHOS = (1.0, 0.9, 0.7, 0.5, 0.0)


def run_one(task):
    n, m, alpha, gamma, mk, seed = task
    rng = np.random.default_rng([seed, int(round(alpha * 100)), int(round(gamma * 10)), mk])
    base, r = divmod(n, m)
    p = rng.standard_normal(m)
    u = math.sqrt(alpha) * p + math.sqrt(1 - alpha) * rng.standard_normal((n, m))
    g = rng.standard_normal(n)
    score = math.sqrt(gamma) * g + math.sqrt(1 - gamma) * rng.standard_normal((m, n))
    prefs = np.argsort(-u, axis=1)
    tiebreak = rng.permutation(m)
    xi = rng.standard_normal(m)
    eps_prev = rng.standard_normal((n, m))  # 前年度の学生の個人差（ρ によらず共通）
    true_rank = np.argsort(prefs, axis=1)
    counts = position_counts(prefs, m)

    def outcome(caps):
        a = da_impl.da_numba(*da_impl.as_inputs(prefs, score, caps))
        rank = true_rank[np.arange(n), a] + 1
        return 100 * (rank == 1).mean(), rank.mean()

    first_counts = np.sort(counts[:, 0])[::-1]
    row = {"alpha": alpha, "gamma": gamma, "market": mk, "g": first_counts[r - 1] - first_counts[r]}
    for rule in ("F", "L"):
        row[f"first_{rule}"], row[f"rank_{rule}"] = outcome(caps_from_counts(counts, base, r, tiebreak, rule))
    for rho in RHOS:
        p_prev = rho * p + math.sqrt(1 - rho**2) * xi
        u_prev = math.sqrt(alpha) * p_prev + math.sqrt(1 - alpha) * eps_prev
        prev_counts = position_counts(np.argsort(-u_prev, axis=1), m)
        row[f"first_P{rho}"], row[f"rank_P{rho}"] = outcome(caps_from_counts(prev_counts, base, r, tiebreak, "L"))
    return row


def summarize(d):
    rows = []
    for (alpha, gamma), x in d.groupby(["alpha", "gamma"]):
        row = {"alpha": alpha, "gamma": gamma, "市場数": len(x), "g1以下の市場(%)": 100 * (x.g <= 1).mean()}
        for name in ("L", "F"):
            for rho in RHOS:
                diff = x[f"first_{name}"] - x[f"first_P{rho}"]
                half = 1.96 * diff.std(ddof=1) / math.sqrt(len(diff))
                row[f"第1希望_{name}-P(ρ={rho})"] = diff.mean()
                row[f"第1希望_{name}-P(ρ={rho})_95%幅"] = half
                row[f"平均順位_P(ρ={rho})-{name}"] = (x[f"rank_P{rho}"] - x[f"rank_{name}"]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--markets", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261021)
    ap.add_argument("--out", default="results/prev_rule_sensitivity.csv")
    args = ap.parse_args()
    tasks = [(args.n, args.m, a, gm, mk, args.seed) for a in ALPHAS for gm in GAMMAS for mk in range(args.markets)]
    with ProcessPoolExecutor() as ex:
        d = pd.DataFrame(ex.map(run_one, tasks, chunksize=64))
    d.to_csv(args.out, index=False)
    s = summarize(d)
    s.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    cols = ["alpha", "gamma", "g1以下の市場(%)"] + [f"第1希望_L-P(ρ={rho})" for rho in RHOS] + ["第1希望_L-P(ρ=1.0)_95%幅"]
    with pd.option_context("display.width", 250, "display.max_rows", None):
        print(s[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
