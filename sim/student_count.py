"""原稿 5.4 節（結果 3，図 3）: 学生数を 288〜311 名（研究室 24 室，+1 の席が 0〜23 席）と変える。

学生数の違いだけを比べるため，市場ごとに 311 名分の学生を生成し，その先頭 n 名を使う
（研究室の人気，各学生の選好と成績，研究室の評価，前年度の学生，研究室の順は学生数によらず共通）。
分析の中身は capacity_manipulation.py と同じ。図は plot_student_count.py。
出力: results/student_count_{F,L}.csv と _summary.csv
"""

import argparse
import math

import numpy as np
import pandas as pd

import da as da_impl
from capacity_manipulation import ALPHAS, RULES, analyze_instance, da_options, position_counts, run_all, summarize


def generate_nested_market(rng, n_max, m, alpha, gamma):
    """capacity_manipulation.generate_market と同じモデルで n_max 名分を生成する。"""
    p = rng.standard_normal(m)
    u = math.sqrt(alpha) * p + math.sqrt(1 - alpha) * rng.standard_normal((n_max, m))
    g = rng.standard_normal(n_max)
    score = math.sqrt(gamma) * g + math.sqrt(1 - gamma) * rng.standard_normal((m, n_max))
    prefs = np.argsort(-u, axis=1)
    u_prev = math.sqrt(alpha) * p + math.sqrt(1 - alpha) * rng.standard_normal((n_max, m))
    prev_prefs = np.argsort(-u_prev, axis=1)
    tiebreak = rng.permutation(m)
    return prefs, score, g, prev_prefs, tiebreak


def run_one(task):
    ns, m, seed, k, alpha, gamma, mk, da_opts, rule = task
    rng = np.random.default_rng([seed, k, mk])
    da = da_impl.CheckedDA(*da_opts, seed=[seed, k, mk, 1])
    prefs, score, g, prev_prefs, tiebreak = generate_nested_market(rng, max(ns), m, alpha, gamma)
    dfs = []
    for n in ns:
        prev_counts = position_counts(prev_prefs[:n], m)
        df = analyze_instance(prefs[:n], score[:, :n], g[:n], prev_counts, tiebreak, da, rule)
        df["rule"], df["n"], df["alpha"], df["gamma"], df["market"] = rule, n, alpha, gamma, mk
        dfs.append(df)
    return pd.concat(dfs), da.n_calls, da.n_checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-min", type=int, default=288)
    ap.add_argument("--n-max", type=int, default=311)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--markets", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261001)
    ap.add_argument("--rule", choices=RULES, default="L", help="定員規則（既定: L）")
    ap.add_argument("--out", default=None, help="既定: results/student_count_{rule}.csv")
    da_impl.add_arguments(ap)
    args = ap.parse_args()
    if args.out is None:
        args.out = f"results/student_count_{args.rule}.csv"

    ns = list(range(args.n_min, args.n_max + 1))
    tasks = [
        (ns, args.m, args.seed, k, alpha, args.gamma, mk, da_options(args), args.rule)
        for k, alpha in enumerate(args.alphas)
        for mk in range(args.markets)
    ]
    out = run_all(run_one, tasks)
    out.to_csv(args.out, index=False)

    rows = []
    for n, d in out.groupby("n"):
        s = summarize(d)
        s.insert(0, "n", n)
        s.insert(1, "+1の席数", n % args.m)
        rows.append(s)
    summary = pd.concat(rows)
    summary.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
