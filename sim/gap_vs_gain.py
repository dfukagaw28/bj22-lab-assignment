"""原稿 5.4 節（結果 3）: +1 の境界での第1希望数の差 g と，得をできる学生の関係を調べる。

student_count.py と同じ乱数で市場を作り直し，学生数ごとに g（4.4 節）を求めて，
student_count_{F,L}.csv の得をできる学生と突き合わせる。
作り直した市場が元と同じであることは，先頭のいくつかの市場で正直な申告の配属を比べて確かめる。
出力:
  results/gap_vs_gain_by_gap_summary.csv   g ごとの，得をできる学生の割合（規則・α ごと）
  results/gap_vs_gain_by_seats_summary.csv +1 の席数ごとの，g ≤ 1 の市場の割合と得をできる学生の割合
"""

import argparse

import numpy as np
import pandas as pd

import da as da_impl
from capacity_manipulation import ALPHAS, caps_from_counts, position_counts
from student_count import generate_nested_market


def boundary_gaps(prefs, ns, m):
    """学生数 n ごとの g（+1 を得る最後の研究室と得ない最初の研究室の第1希望数の差）。r = 0 なら NaN。"""
    onehot = np.zeros((len(prefs), m), dtype=np.int64)
    onehot[np.arange(len(prefs)), prefs[:, 0]] = 1
    cum = onehot.cumsum(axis=0)
    out = {}
    for n in ns:
        r = n % m
        cnt = np.sort(cum[n - 1])[::-1]
        out[n] = cnt[r - 1] - cnt[r] if r > 0 else np.nan
    return out


def check_market(prefs, score, tiebreak, ns, m, rule, d):
    """作り直した市場の正直な申告の結果が、保存した結果と一致するか確かめる。"""
    for n in ns:
        base, r = divmod(n, m)
        p, s = prefs[:n], score[:, :n]
        caps = caps_from_counts(position_counts(p, m), base, r, tiebreak, rule)
        assign = da_impl.da_python(*da_impl.as_inputs(p, s, caps))
        rank = np.argsort(p, axis=1)[np.arange(n), assign] + 1
        assert (rank == d[d.n == n].rank_truth.values).all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-min", type=int, default=288)
    ap.add_argument("--n-max", type=int, default=311)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--markets", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--check-markets", type=int, default=3, help="検算する市場の数（α・規則ごと）")
    args = ap.parse_args()
    ns = list(range(args.n_min, args.n_max + 1))

    gains = []
    for rule in ("F", "L"):
        d = pd.read_csv(f"results/student_count_{rule}.csv")
        d["gain"] = d.rank_truth > d.rank_best_dev
        gains.append((rule, d))

    rows = []
    for k, alpha in enumerate(ALPHAS):
        for mk in range(args.markets):
            rng = np.random.default_rng([args.seed, k, mk])
            prefs, score, _, _, tiebreak = generate_nested_market(rng, max(ns), args.m, alpha, args.gamma)
            if mk < args.check_markets:
                for rule, d in gains:
                    check_market(prefs, score, tiebreak, ns, args.m, rule,
                                 d[(d.alpha == alpha) & (d.market == mk)])
            for n, g in boundary_gaps(prefs, ns, args.m).items():
                rows.append({"alpha": alpha, "market": mk, "n": n, "g": g})
    gaps = pd.DataFrame(rows)

    per_market = pd.concat(
        [d.groupby(["alpha", "market", "n"]).gain.agg(["sum", "size"]).reset_index().assign(rule=rule)
         for rule, d in gains]
    ).merge(gaps, on=["alpha", "market", "n"])
    per_market = per_market[per_market.n % args.m > 0]

    by_gap = per_market.assign(g=per_market.g.clip(upper=3)).groupby(["rule", "alpha", "g"]).agg(
        市場数=("sum", "size"), 得をする学生=("sum", "sum"), 学生=("size", "sum"),
        得をする学生がいる市場=("sum", lambda v: (v > 0).sum()))
    by_gap["得をする学生(%)"] = 100 * by_gap.得をする学生 / by_gap.学生
    by_gap["1人以上いる市場(%)"] = 100 * by_gap.得をする学生がいる市場 / by_gap.市場数
    by_gap = by_gap.reset_index().rename(columns={"g": "g（3 は 3 以上）"})

    by_seats = per_market.assign(seats=per_market.n % args.m, g01=per_market.g <= 1).groupby(
        ["rule", "alpha", "seats"]).agg(g1以下の市場=("g01", "mean"), 得をする学生=("sum", "sum"), 学生=("size", "sum"))
    by_seats["g1以下の市場(%)"] = 100 * by_seats.pop("g1以下の市場")
    by_seats["得をする学生(%)"] = 100 * by_seats.得をする学生 / by_seats.学生
    by_seats = by_seats.reset_index()
    corr = by_seats.groupby(["rule", "alpha"])[["g1以下の市場(%)", "得をする学生(%)"]].corr().iloc[0::2, 1]

    by_gap.to_csv("results/gap_vs_gain_by_gap_summary.csv", index=False)
    by_seats.to_csv("results/gap_vs_gain_by_seats_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", None):
        print(by_gap.round(2).to_string(index=False))
        print("\n+1 の席数をまたいだ、g ≤ 1 の市場の割合と得をする学生の割合の相関")
        print(corr.round(2).to_string())


if __name__ == "__main__":
    main()
