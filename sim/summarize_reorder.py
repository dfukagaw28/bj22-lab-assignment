"""原稿 5.2 節（結果 1）: 規則 L で得をできる学生のうち，2 番目以降の並べ替えが必要な学生を数える。

capacity_manipulation.py（1 つの研究室を動かす申告の最良）と，
deviation_outcomes.py（第1希望だけを変え，残りは本当の順）の結果を，同じ市場・同じ学生で突き合わせる。
deviation_outcomes.py は γ = 0.5，各 α 30 市場なので，その市場だけを比べる。
出力: results/reorder_summary.csv（α ごとの 1 市場あたりの平均人数と，全体の行）
"""

import argparse

import pandas as pd


def summarize(c, d):
    markets = d[["alpha", "gamma", "market"]].drop_duplicates()
    c = c.merge(markets, on=["alpha", "gamma", "market"])
    c = c.assign(student=c.groupby(["alpha", "gamma", "market"]).cumcount())
    first = d.groupby(["alpha", "gamma", "market", "student"]).agg(
        rank_truth_dev=("rank_truth", "first"), first_gain=("own_gain", "max")
    )
    m = c.join(first, on=["alpha", "gamma", "market", "student"])
    assert (m.rank_truth == m.rank_truth_dev).all()
    gain = m.rank_truth > m.rank_best_dev
    m = m.assign(gain=gain, reorder=gain & (m.first_gain <= 0))
    assert not (~gain & (m.first_gain > 0)).any()  # 第1希望の変更は探索に含まれる
    per_market = m.groupby(["alpha", "market"])[["gain", "reorder"]].sum()
    s = per_market.groupby("alpha").agg(
        市場数=("gain", "size"), 得をできる学生=("gain", "sum"), 並べ替えが必要=("reorder", "sum")
    )
    s.loc["全体"] = s.sum()
    s["得をできる学生(人/市場)"] = s.得をできる学生 / s.市場数
    s["並べ替えが必要(人/市場)"] = s.並べ替えが必要 / s.市場数
    s["並べ替えが必要の割合(%)"] = 100 * s.並べ替えが必要 / s.得をできる学生
    return s.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", default="results/capacity_manipulation_L.csv")
    ap.add_argument("--first-only", default="results/deviation_outcomes_L.csv")
    ap.add_argument("--out", default="results/reorder_summary.csv")
    args = ap.parse_args()
    s = summarize(pd.read_csv(args.best), pd.read_csv(args.first_only))
    s.to_csv(args.out, index=False)
    print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
