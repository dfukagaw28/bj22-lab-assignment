"""原稿 5.1 節: 小さな市場で，偽りの申告の探索を全順列の総当たりと比べる。

- 規則 F: 第1希望だけを変える探索（命題 3）が総当たりと一致することを確かめる。
- 規則 L: 1 つの研究室を別の順位に動かす探索が，総当たりで得をできる学生をどれだけ見つけるか，
  最良の結果がどれだけ一致するかを調べる。
探索には capacity_manipulation.analyze_instance をそのまま使う。

原稿の数字は次の 2 回の実行による。
- 学生 6〜9 名・研究室 4〜5 室の 1,500 市場（α は 0.2, 0.5, 0.8 から市場ごとに選ぶ）:
    python sim/check_small.py
- 学生 12〜14 名・研究室 5〜6 室の 1,000 市場:
    python sim/check_small.py --sizes 12x5,14x6 --trials 1000 --alphas 0 0.1 0.2 0.5 --rules L
"""

import argparse
import itertools

import numpy as np

import da as da_impl
from capacity_manipulation import analyze_instance, caps_from_counts, generate_market, position_counts


def brute_best(prefs, score, tb, rule, da):
    """各学生について、全順列を試したときの最良の本当の順位（0 が最良）。"""
    n, m = prefs.shape
    base, r = divmod(n, m)
    tr = np.argsort(prefs, axis=1)
    best = np.empty(n, dtype=int)
    for i in range(n):
        P = prefs.copy()
        b = m
        for rep in itertools.permutations(range(m)):
            P[i] = rep
            caps = caps_from_counts(position_counts(P, m), base, r, tb, rule)
            b = min(b, tr[i, da(P, score, caps.astype(np.int64))[i]])
        best[i] = b
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sizes", default="6x4,7x4,9x4,7x5", help="学生数x研究室数 をコンマで区切る（既定は原稿の小さな市場）")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.2, 0.5, 0.8])
    ap.add_argument("--rules", nargs="+", choices=["F", "L"], default=["F", "L"])
    da_impl.add_arguments(ap)
    args = ap.parse_args()
    sizes = [tuple(int(v) for v in s.split("x")) for s in args.sizes.split(",")]

    da = da_impl.CheckedDA(args.backend, None if args.check == "none" else args.check, args.check_rate)
    for rule in args.rules:
        stats = dict(students=0, gain_brute=0, gain_found=0, same_best=0)
        for k, (n, m) in enumerate(sizes):
            for t in range(args.trials // len(sizes)):
                rng = np.random.default_rng([args.seed, k, t])
                alpha = float(rng.choice(args.alphas))
                prefs, score, g, prev, tb = generate_market(rng, n, m, alpha, 0.5)
                df = analyze_instance(prefs, score, g, prev, tb, da, rule)
                found = df.rank_best_dev.to_numpy() - 1
                truth = df.rank_truth.to_numpy() - 1
                best = brute_best(prefs, score, tb, rule, da)
                assert (found >= best).all()  # 探索で見つかる改善は総当たりの最良を超えない
                stats["students"] += n
                stats["gain_brute"] += int((best < truth).sum())
                stats["gain_found"] += int((found < truth).sum())
                stats["same_best"] += int((found == best).sum())
        s = stats
        print(f"規則 {rule}: 学生 {s['students']} 人、総当たりで得をできる学生 {s['gain_brute']} 人、"
              f"探索で見つかった学生 {s['gain_found']} 人、最良の結果が一致 {s['same_best']} 人"
              f"（DA {da.n_calls} 回，うち検算 {da.n_checked} 回，すべて一致）")


if __name__ == "__main__":
    main()
