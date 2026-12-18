"""原稿 5.2 節（結果 1）: 定員を左右できる学生を数え，得をできる学生と突き合わせる（命題 5 の確認）。

「定員を左右できる」: 申告を何らかの形で変えれば，+1 を得る研究室の組が変わること。
DA は使わず，各順位の希望者数だけで厳密に判定する。

- 規則 F: 第1希望を変える申告だけが定員に効くので，m - 1 通りを調べれば厳密。
- 規則 L: 学生 i の申告を除いた各順位の希望者数を b とする。+1 を得ている研究室 x と得ていない研究室 y の組について，
  「y を第1希望，x を最下位」とする申告が，y を x より上にするのに最も有利である。
  この申告で y が x を上回る組が 1 つでもあれば組は変わり，1 つもなければどの申告でも変わらない。

capacity_manipulation.py と同じ市場（同じ乱数の種）で調べ，その結果と突き合わせる。
先に capacity_manipulation.py を両方の規則で実行しておくこと。
出力: results/pivotal.csv（学生ごと）と pivotal_summary.csv
"""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from capacity_manipulation import (ALPHAS, GAMMAS, caps_from_counts, cap_changing_deviations, generate_market,
                                   position_counts)


def first_diff_sign(a, b):
    """a と b（最後の軸がベクトル）を辞書式に比べ、a > b なら 1、a < b なら -1、等しければ 0。"""
    d = a - b
    nz = d != 0
    idx = np.argmax(nz, axis=-1)
    first = np.take_along_axis(d, idx[..., None], axis=-1)[..., 0]
    return np.where(nz.any(axis=-1), np.sign(first), 0)


def pivotal_students(prefs, counts, caps, tiebreak, rule):
    """定員を左右する立場にある学生のブール配列。"""
    n, m = prefs.shape
    base_cap = caps.min()
    top = np.flatnonzero(caps > base_cap)
    rest = np.flatnonzero(caps == base_cap)
    out = np.zeros(n, dtype=bool)
    if len(top) == 0:
        return out
    depth = 1 if rule == "F" else m
    for i in range(n):
        b = counts[:, :depth].copy()
        b[prefs[i, :depth], np.arange(depth)] -= 1  # 学生 i の申告を除く
        ky = b[rest].copy()
        ky[:, 0] += 1  # y を第1希望にする
        kx = b[top].copy()
        if rule != "F":
            kx[:, depth - 1] += 1  # x を最下位にする
        sign = first_diff_sign(ky[:, None, :], kx[None, :, :])  # y が x より多ければ 1
        tie = sign == 0
        y_wins = (sign > 0) | (tie & (tiebreak[rest][:, None] < tiebreak[top][None, :]))
        out[i] = y_wins.any()
    return out


def run_one(task):
    n, m, seed, k, alpha, gamma, mk = task
    rng = np.random.default_rng([seed, k, mk])  # capacity_manipulation.py と同じ市場
    prefs, score, g, prev, tb = generate_market(rng, n, m, alpha, gamma)
    base, r = divmod(n, m)
    counts = position_counts(prefs, m).astype(np.int64)
    rows = {}
    for rule in ("F", "L"):
        caps = caps_from_counts(counts, base, r, tb, rule)
        rows[f"pivotal_{rule}"] = pivotal_students(prefs, counts, caps, tb, rule)
        if rule == "L":
            # 1 つの研究室を動かす申告だけで定員を動かせるか（これまでの探索の範囲）
            rows["pivotal_L_move"] = np.array(
                [len(cap_changing_deviations(prefs[i], counts, caps, tb, rule)) > 0 for i in range(n)])
    df = pd.DataFrame(rows)
    df["student"] = np.arange(n)
    df["alpha"], df["gamma"], df["market"] = alpha, gamma, mk
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--markets", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--out", default="results/pivotal.csv")
    args = ap.parse_args()

    conds = list(itertools.product(args.alphas, GAMMAS))
    tasks = [(args.n, args.m, args.seed, k, alpha, gamma, mk)
             for k, (alpha, gamma) in enumerate(conds) for mk in range(args.markets)]
    with ProcessPoolExecutor() as ex:
        out = pd.concat(ex.map(run_one, tasks, chunksize=4))
    out.to_csv(args.out, index=False)
    summary = summarize(out, args.n)
    summary.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.round(2).to_string(index=False))


def summarize(out, n):
    """capacity_manipulation_{rule}.csv（同じ市場）と突き合わせて、条件ごとに集計する。"""
    rows = []
    for rule in ("F", "L"):
        cm = pd.read_csv(f"results/capacity_manipulation_{rule}.csv")
        cm["student"] = cm.groupby(["alpha", "gamma", "market"]).cumcount()
        d = out.merge(cm, on=["alpha", "gamma", "market", "student"], validate="one_to_one")
        if len(d) != len(out):
            raise ValueError(f"capacity_manipulation_{rule}.csv と市場が一致しない")
        piv = d[f"pivotal_{rule}"]
        gain = d.rank_best_dev < d.rank_truth
        d = d.assign(piv=piv, gain=gain, piv_not_first=piv & (d.rank_truth > 1), gain_not_piv=gain & ~piv)
        for (alpha, gamma), x in d.groupby(["alpha", "gamma"]):
            k = x.market.nunique()
            rows.append({
                "alpha": alpha, "gamma": gamma, "rule": rule,
                f"左右できる学生(人/{n})": x.piv.sum() / k,
                "左右できる学生(%)": 100 * x.piv.mean(),
                "左右でき、第1希望に入れない(人)": x.piv_not_first.sum() / k,
                "得をできる(人)": x.gain.sum() / k,
                "左右できる学生のうち得をできる(%)": 100 * x.gain.sum() / max(x.piv.sum(), 1),
                "得をできるが左右できない(人)": int(x.gain_not_piv.sum()),
                "1研究室を動かす申告で左右できる(%)": 100 * x.pivotal_L_move.mean() if rule == "L" else None,
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
