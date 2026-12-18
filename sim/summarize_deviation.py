"""原稿 5.3 節（表 3）: deviation_outcomes.py の結果を集計する。

出力: results/deviation_outcomes_{F,L}_summary.csv（α ごとに 1 行）
"""

import argparse

import pandas as pd


def summarize(d):
    rows = []
    for alpha, x in d.groupby("alpha"):
        gain, loss = x.own_gain > 0, x.own_gain < 0
        cc = x[x.caps_changed]
        promote = x[(x.f_true_rank == 2) & (x.rank_truth > 1)]  # 第1希望に入れない学生が第2希望を繰り上げる
        per_student = x.groupby(["market", "student"]).own_gain.agg(
            n_gain=lambda v: (v > 0).sum(), n_loss=lambda v: (v < 0).sum()
        )
        can_gain = per_student[per_student.n_gain > 0]
        ok = x[gain]
        rows.append(
            {
                "alpha": alpha,
                "gamma": x.gamma.iloc[0],
                "市場数": x.market.nunique(),
                "偽申告_得(%)": 100 * gain.mean(),
                "偽申告_損(%)": 100 * loss.mean(),
                "偽申告_変化なし(%)": 100 * (x.own_gain == 0).mean(),
                "定員が変わる偽申告(%)": 100 * x.caps_changed.mean(),
                "定員が変わる偽申告_得(%)": 100 * (cc.own_gain > 0).mean(),
                "定員が変わる偽申告_損(%)": 100 * (cc.own_gain < 0).mean(),
                "第2希望の繰り上げ_変化なし(%)": 100 * (promote.own_gain == 0).mean(),
                "得をできる学生_得になる選択肢(個)": can_gain.n_gain.mean(),
                "得をできる学生_損になる選択肢(個)": can_gain.n_loss.mean(),
                "操作成功時_損をする他の学生(人)": ok.others_worse.mean(),
                "操作成功時_得をする他の学生(人)": ok.others_better.mean(),
                "操作成功時_損をする学生がいる割合(%)": 100 * (ok.others_worse > 0).mean(),
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/deviation_outcomes_L.csv")
    args = ap.parse_args()
    s = summarize(pd.read_csv(args.csv))
    out = args.csv.replace(".csv", "_summary.csv")
    s.to_csv(out, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(s.round(2).T.to_string())


if __name__ == "__main__":
    main()
