"""原稿 5.3 節（結果 2，表 3）: 第1希望を偽ったときに，本人と他の学生がどうなるかを調べる。

capacity_manipulation.py と同じ市場（同じ乱数の種）のうち γ = 0.5 の市場で，
各学生 i と，本当の第1希望以外の各研究室 f について，
「f を第1希望にし，残りは本当の順」という申告に変えたときの
- 本人の本当の順位の変化（正なら改善）
- 定員が変わったかどうか
- 他の学生のうち，損をした人数と得をした人数
を記録する。集計は summarize_deviation.py。
出力: results/deviation_outcomes_{F,L}.csv
"""

import argparse
import itertools

import numpy as np
import pandas as pd

import da as da_impl
from capacity_manipulation import ALPHAS, GAMMAS, RULES, caps_from_counts, da_options, generate_market, position_counts, run_all


def analyze_market(rng, n, m, alpha, gamma, da, rule="F"):
    base, r = divmod(n, m)
    prefs, score, g, _, tiebreak = generate_market(rng, n, m, alpha, gamma)
    true_rank = np.argsort(prefs, axis=1)
    first = prefs[:, 0]
    counts = position_counts(prefs, m)
    caps = caps_from_counts(counts, base, r, tiebreak, rule)
    work, score, _ = da_impl.as_inputs(prefs, score, caps)  # work は偽申告を書き込む作業用のコピー
    work = work.copy()
    assign = da(work, score, caps.astype(np.int64))
    rank0 = true_rank[np.arange(n), assign]
    quintile = pd.qcut(g, 5, labels=False)

    rows = []
    for i in range(n):
        t = first[i]
        for f in range(m):
            if f == t:
                continue
            work[i, 0] = f
            work[i, 1:] = prefs[i][prefs[i] != f]
            caps_dev = caps_from_counts(position_counts(work, m), base, r, tiebreak, rule)
            a = da(work, score, caps_dev.astype(np.int64))
            work[i] = prefs[i]
            rank1 = true_rank[np.arange(n), a]
            others = np.arange(n) != i
            rows.append(
                (
                    i,
                    quintile[i],
                    rank0[i] + 1,
                    true_rank[i, f] + 1,
                    not np.array_equal(caps_dev, caps),
                    rank0[i] - rank1[i],
                    int(np.sum((rank1 > rank0) & others)),
                    int(np.sum((rank1 < rank0) & others)),
                )
            )
    return pd.DataFrame(
        rows,
        columns=["student", "gpa_quintile", "rank_truth", "f_true_rank", "caps_changed",
                 "own_gain", "others_worse", "others_better"],
    )


def run_one(task):
    n, m, seed, k, alpha, gamma, mk, da_opts, rule = task
    rng = np.random.default_rng([seed, k, mk])  # capacity_manipulation.py と同じ市場
    da = da_impl.CheckedDA(*da_opts, seed=[seed, k, mk, 1])
    df = analyze_market(rng, n, m, alpha, gamma, da, rule)
    df["rule"], df["alpha"], df["gamma"], df["market"] = rule, alpha, gamma, mk
    return df, da.n_calls, da.n_checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--markets", type=int, default=30)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--rule", choices=RULES, default="L", help="定員規則（既定: L）")
    ap.add_argument("--out", default=None, help="既定: results/deviation_outcomes_{rule}.csv")
    da_impl.add_arguments(ap)
    args = ap.parse_args()
    if args.out is None:
        args.out = f"results/deviation_outcomes_{args.rule}.csv"

    conds = list(itertools.product(args.alphas, GAMMAS))
    tasks = [
        (args.n, args.m, args.seed, k, alpha, gamma, mk, da_options(args), args.rule)
        for k, (alpha, gamma) in enumerate(conds)
        if gamma == 0.5
        for mk in range(args.markets)
    ]
    out = run_all(run_one, tasks)
    out.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
