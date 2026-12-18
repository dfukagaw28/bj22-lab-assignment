"""原稿 5.2 節（表 2）と 5.5 節（結果 4）: 市場を単位とした 95% 信頼区間を求める。

同じ市場の学生は互いに独立ではないので，市場ごとの値の平均と，その 95% 信頼区間の半幅（1.96 × 標準誤差）を使う。
規則 F と規則 L，規則 L・F と規則 P は同じ市場で比べるので，市場ごとの差の平均と半幅を求める。
出力: results/uncertainty_summary.csv（条件ごとに 1 行）
"""

import argparse
import math

import pandas as pd

KEYS = ["alpha", "gamma", "market"]


def mean_half(v):
    return v.mean(), 1.96 * v.std(ddof=1) / math.sqrt(len(v))


def per_market(d):
    gain = d.rank_truth > d.rank_best_dev
    return d.assign(gain=gain, first_now=d.rank_truth == 1, first_prev=d.rank_prev_rule == 1).groupby(KEYS).agg(
        gain=("gain", "mean"), any_gain=("gain", "any"), first_now=("first_now", "mean"), first_prev=("first_prev", "mean"),
        rank_now=("rank_truth", "mean"), rank_prev=("rank_prev_rule", "mean"))


def summarize(f, l):
    pf, pl = per_market(f), per_market(l)
    rows = []
    for (alpha, gamma), xl in pl.groupby(["alpha", "gamma"]):
        xf = pf.loc[xl.index]
        row = {"alpha": alpha, "gamma": gamma, "市場数": len(xl)}
        for name, x in (("L", xl), ("F", xf)):
            row[f"学生_{name}(%)"], row[f"学生_{name}_95%幅"] = mean_half(100 * x.gain)
            p = x.any_gain.mean()
            row[f"市場_{name}(%)"], row[f"市場_{name}_95%幅"] = 100 * p, 100 * 1.96 * math.sqrt(p * (1 - p) / len(x))
            row[f"第1希望_{name}-P(pt)"], row[f"第1希望_{name}-P_95%幅"] = mean_half(100 * (x.first_now - x.first_prev))
            row[f"平均順位_P-{name}(位)"], row[f"平均順位_P-{name}_95%幅"] = mean_half(x.rank_prev - x.rank_now)
        row["学生_F-L(%)"], row["学生_F-L_95%幅"] = mean_half(100 * (xf.gain - xl.gain))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule-f", default="results/capacity_manipulation_F.csv")
    ap.add_argument("--rule-l", default="results/capacity_manipulation_L.csv")
    ap.add_argument("--out", default="results/uncertainty_summary.csv")
    args = ap.parse_args()
    s = summarize(pd.read_csv(args.rule_f), pd.read_csv(args.rule_l))
    s.to_csv(args.out, index=False)
    with pd.option_context("display.width", 300, "display.max_columns", None):
        print(s.round(2).T.to_string())


if __name__ == "__main__":
    main()
