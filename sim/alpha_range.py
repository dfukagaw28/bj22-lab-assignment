"""原稿 5.1 節（表 1）: 人気の偏り α と第1希望の集まり方を調べる（DA は使わない）。

- 最も人気のある研究室の第1希望数
- 第1希望数が基本定員を超える研究室の数
- 第1希望者が 0 人の研究室の数
- 第1希望数の上位 3 研究室に集まる割合
- 第1希望の配属率の上限: sum_j min(F_j, c_j) / n（c_j は規則 L で決めた定員）。
  研究室の評価（γ）によらず，どの配属でもこれを超えられない。
出力: results/alpha_range.csv（市場ごと）と alpha_range_summary.csv
"""

import argparse
import math

import numpy as np
import pandas as pd

from capacity_manipulation import caps_from_counts, position_counts

METRICS = ["最大の第1希望数", "定員超えの研究室数", "0人の研究室数", "上位3室の割合", "第1希望配属率の上限"]


def market_stats(rng, n, m, alpha):
    base, r = divmod(n, m)
    p = rng.standard_normal(m)
    u = math.sqrt(alpha) * p + math.sqrt(1 - alpha) * rng.standard_normal((n, m))
    counts = position_counts(np.argsort(-u, axis=1), m)
    f = counts[:, 0]
    caps = caps_from_counts(counts, base, r, rng.permutation(m), "L")
    top3 = np.sort(f)[::-1][:3].sum()
    return {
        "最大の第1希望数": f.max(),
        "定員超えの研究室数": int((f > base).sum()),
        "0人の研究室数": int((f == 0).sum()),
        "上位3室の割合": 100 * top3 / n,
        "第1希望配属率の上限": 100 * np.minimum(f, caps).sum() / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", type=float, nargs="+", default=[round(0.05 * k, 2) for k in range(19)])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--markets", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261015)
    ap.add_argument("--out", default="results/alpha_range")
    args = ap.parse_args()

    rows = []
    for alpha in args.alphas:
        rng = np.random.default_rng([args.seed, int(round(alpha * 1000))])
        for t in range(args.markets):
            rows.append({"alpha": alpha, "market": t, **market_stats(rng, args.n, args.m, alpha)})
    df = pd.DataFrame(rows)
    df.to_csv(args.out + ".csv", index=False)

    summary = df.groupby("alpha")[METRICS].agg(
        [("平均", "mean"), ("10%点", lambda s: s.quantile(0.1)), ("中央値", "median"), ("90%点", lambda s: s.quantile(0.9))])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.round(2).to_csv(args.out + "_summary.csv")

    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
