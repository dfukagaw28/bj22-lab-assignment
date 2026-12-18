"""原稿 5.2 節（結果 1）: 規則 F と規則 L で得をできる学生の重なりを数える。

2 つの規則の結果は，同じ市場・同じ学生を同じ順に並べたもの。
出力: results/overlap_summary.csv（条件ごとの 1 市場あたりの平均人数と，全体の行）
"""

import argparse

import pandas as pd

KEYS = ["alpha", "gamma", "market"]


def summarize(f, l):
    assert (f[KEYS + ["gpa_quintile"]].values == l[KEYS + ["gpa_quintile"]].values).all()
    gf, gl = f.rank_truth > f.rank_best_dev, l.rank_truth > l.rank_best_dev
    d = f[KEYS].assign(both=gf & gl, only_F=gf & ~gl, only_L=~gf & gl)
    per_market = d.groupby(KEYS)[["both", "only_F", "only_L"]].sum()
    s = per_market.groupby(["alpha", "gamma"]).mean()
    s.loc[("全体", ""), :] = per_market.mean()
    s["両方の割合(%)"] = 100 * s.both / s[["both", "only_F", "only_L"]].sum(axis=1)
    return s.rename(
        columns={"both": "両方(人/市場)", "only_F": "Fだけ(人/市場)", "only_L": "Lだけ(人/市場)"}
    ).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule-f", default="results/capacity_manipulation_F.csv")
    ap.add_argument("--rule-l", default="results/capacity_manipulation_L.csv")
    ap.add_argument("--out", default="results/overlap_summary.csv")
    args = ap.parse_args()
    s = summarize(pd.read_csv(args.rule_f), pd.read_csv(args.rule_l))
    s.to_csv(args.out, index=False)
    print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
