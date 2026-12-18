"""原稿 5.2 節（結果 1，表 2）と 5.5 節（結果 4 の ρ = 1）: 偽りの申告で得をできる学生を数える。

設定（原稿 5.1 節）
- 学生 n 名，研究室 m 室。基本定員は floor(n/m)。余り r 席を，人気度の高い r 研究室に 1 席ずつ加える。
  人気度の比べ方（--rule）:
    F: 第1希望数だけで比べる（同数なら，市場ごとに無作為に決めた研究室の順）
    L: 第1希望数で比べ，同数なら第2希望数，第3希望数，…で比べる（最後まで同数なら研究室の順）
- 学生は全研究室を順位付けて申告する。
- 選好と評価:  u_ij = sqrt(α) p_j + sqrt(1-α) ε_ij,   s_ij = sqrt(γ) g_i + sqrt(1-γ) η_ij

調べること
- 全員が正直に申告している状態から 1 人だけが申告を変えたとき，得をできる学生の割合と改善幅（結果 1）。
- 規則 P（前年度の学生の申告に，規則 L と同じ比べ方を当てはめる）での第1希望配属率（結果 4）。

最良の偽りの申告の探索
- 定員が変わらなければ DA は耐戦略的なので，得をするには定員を変える必要がある。
  そこで，定員が変わる申告についてだけ DA を実行する。
- 規則 F: 第1希望だけを変え，残りは本当の順に並べる（命題 3）。m - 1 通りで厳密。
- 規則 L: 1 つの研究室を別の順位に動かす申告（m(m-1) 通り）。見つかる改善は下限になる。

出力: results/capacity_manipulation_{F,L}.csv（学生ごと）と _summary.csv（条件ごと）
"""

import argparse
import itertools
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import da as da_impl


RULES = ("F", "L")
# シミュレーションの条件。α は第1希望の集まり方から現実的と判断した 0〜0.2 と、偏りが強い場合の参考の 0.5
# （alpha_range.py）。γ は研究室間で学生の評価がどれだけ似ているか
ALPHAS = (0.0, 0.1, 0.2, 0.5)
GAMMAS = (0.0, 0.5, 1.0)


def position_counts(prefs, m):
    """counts[j, k] = 研究室 j を第 k+1 希望に書いた学生の数。"""
    counts = np.zeros((m, m), dtype=np.int64)
    np.add.at(counts, (prefs, np.arange(prefs.shape[1])[None, :]), 1)
    return counts


def caps_from_counts(counts, base, r, tiebreak, rule="F"):
    """希望者の多い上位 r 研究室に +1 した定員を返す。

    counts は第1希望数のベクトル、または position_counts の行列（rule="L" では行列が必要）。
    tiebreak は最後まで同数のときの優先順（小さいほど優先）。
    """
    counts = np.asarray(counts)
    if counts.ndim == 2:
        keys = counts[:, :1] if rule == "F" else counts
    else:
        if rule != "F":
            raise ValueError("rule='L' には各順位の数の行列が必要")
        keys = counts[:, None]
    # np.lexsort は最後の行を第1の基準にする
    order = np.lexsort(np.vstack((tiebreak[None, :], -keys.T[::-1])))
    caps = np.full(len(counts), base)
    caps[order[:r]] += 1
    return caps


def deviation_list(true_list, a, b):
    """研究室を位置 a から位置 b に動かした申告。"""
    return np.insert(np.delete(true_list, a), b, true_list[a])


_changed_impl = None


def _compile_changed():
    from numba import njit

    @njit(cache=True)
    def better(cnt, j, k, depth, tiebreak):
        """研究室 j が k より希望者が多い（+1 の優先順位が上）か。"""
        for p in range(depth):
            if cnt[j, p] != cnt[k, p]:
                return cnt[j, p] > cnt[k, p]
        return tiebreak[j] < tiebreak[k]

    @njit(cache=True)
    def changed(old, cnt, top_asc, rest_desc, tiebreak, depth, only_to_front):
        """研究室を位置 a から b に動かす申告のうち、+1 の研究室の集合が変わるものの (a, b) を返す。

        top_asc は正直な申告で +1 を得る研究室（弱い順）、rest_desc は得ない研究室（強い順）。
        申告で数が変わるのは位置 lo..hi の研究室だけなので、それらと、数の変わらない研究室のうち
        境界に最も近いものとを比べれば判定できる。
        """
        m = old.shape[0]
        in_top = np.zeros(m, dtype=np.bool_)
        for x in top_asc:
            in_top[x] = True
        affected = np.zeros(m, dtype=np.bool_)
        new = np.empty(m, dtype=old.dtype)
        out = []
        for a in range(m):
            for b in range(m):
                if a == b or (only_to_front and b != 0):
                    continue
                lo, hi = min(a, b), max(a, b)
                # 新しい申告
                k = 0
                for p in range(m):
                    if p == a:
                        continue
                    if k == b:
                        new[k] = old[a]
                        k += 1
                    new[k] = old[p]
                    k += 1
                if k == b:
                    new[k] = old[a]
                for p in range(lo, hi + 1):
                    cnt[old[p], p] -= 1
                    cnt[new[p], p] += 1
                    affected[old[p]] = True
                # 数の変わらない研究室のうち境界に最も近いもの
                w = -1
                for x in top_asc:
                    if not affected[x]:
                        w = x
                        break
                s = -1
                for y in rest_desc:
                    if not affected[y]:
                        s = y
                        break
                ok = True
                for p in range(lo, hi + 1):
                    x = old[p]
                    if in_top[x]:
                        if s >= 0 and not better(cnt, x, s, depth, tiebreak):
                            ok = False
                        for q in range(lo, hi + 1):
                            y = old[q]
                            if not in_top[y] and not better(cnt, x, y, depth, tiebreak):
                                ok = False
                    else:
                        if w >= 0 and not better(cnt, w, x, depth, tiebreak):
                            ok = False
                    if not ok:
                        break
                if not ok:
                    out.append((a, b))
                for p in range(lo, hi + 1):
                    cnt[old[p], p] += 1
                    cnt[new[p], p] -= 1
                    affected[old[p]] = False
        return out

    return changed


def cap_changing_deviations(old, counts, caps, tiebreak, rule):
    """定員を変える偽りの申告の (a, b)（研究室を位置 a から b に動かす）の一覧。

    規則 F: 第1希望の変更（b = 0）だけを調べる。規則 L: すべての (a, b) を調べる。
    """
    global _changed_impl
    if _changed_impl is None:
        _changed_impl = _compile_changed()
    base = caps.min()
    if caps.max() == base:
        return []  # +1 の席がない
    depth = 1 if rule == "F" else counts.shape[1]
    top = np.flatnonzero(caps > base)
    rest = np.flatnonzero(caps == base)
    key = lambda j: tuple(-counts[j, :depth]) + (tiebreak[j],)
    top_asc = np.array(sorted(top, key=key, reverse=True), dtype=np.int64)
    rest_desc = np.array(sorted(rest, key=key), dtype=np.int64)
    return _changed_impl(old.astype(np.int64), counts, top_asc, rest_desc,
                         tiebreak.astype(np.int64), depth, rule == "F")


def generate_market(rng, n, m, alpha, gamma):
    """市場を 1 つ生成する。p は研究室の人気，g は学生の成績，tiebreak は同数のときの研究室の順（小さいほど優先）。"""
    p = rng.standard_normal(m)
    u = math.sqrt(alpha) * p + math.sqrt(1 - alpha) * rng.standard_normal((n, m))
    g = rng.standard_normal(n)
    score = math.sqrt(gamma) * g + math.sqrt(1 - gamma) * rng.standard_normal((m, n))
    prefs = np.argsort(-u, axis=1)
    # 前年度の学生（同じ研究室の人気，別の個人差）の各順位の希望者数（規則 P に使う）
    u_prev = math.sqrt(alpha) * p + math.sqrt(1 - alpha) * rng.standard_normal((n, m))
    prev_counts = position_counts(np.argsort(-u_prev, axis=1), m)
    tiebreak = rng.permutation(m)
    return prefs, score, g, prev_counts, tiebreak


def analyze_market(rng, n, m, alpha, gamma, da, rule="F"):
    return analyze_instance(*generate_market(rng, n, m, alpha, gamma), da, rule)


def analyze_instance(prefs, score, g, prev_counts, tiebreak, da, rule="F"):
    """生成済みの市場について、正直な申告の結果と、1人だけ申告を偽ったときの最良の結果を求める。

    prev_counts は前年度の各順位の希望者数（position_counts の行列）。
    da は DA を計算する関数（da.CheckedDA など）。rule は定員規則（"F" または "L"）。
    """
    n, m = prefs.shape
    base, r = divmod(n, m)
    true_rank = np.argsort(prefs, axis=1)  # true_rank[i, j] = 学生 i にとっての j の順位（0 が最良）
    counts = position_counts(prefs, m).astype(np.int64)
    caps = caps_from_counts(counts, base, r, tiebreak, rule)
    work, score, _ = da_impl.as_inputs(prefs, score, caps)  # work は偽申告を書き込む作業用のコピー
    work = work.copy()
    assign = da(work, score, caps.astype(np.int64))
    rank_truth = true_rank[np.arange(n), assign]

    # 申告に依存しない規則 P との比較。人気度 P は人気度 L と同じ比べ方なので，rule によらず "L" で決める
    caps_prev = caps_from_counts(prev_counts, base, r, tiebreak, "L")
    assign_prev = da(work, score, caps_prev.astype(np.int64))
    rank_prev = true_rank[np.arange(n), assign_prev]

    best_rank = rank_truth.copy()
    for i in range(n):
        if rank_truth[i] == 0:  # すでに第1希望なら改善の余地はない
            continue
        old = prefs[i]
        # 定員が同じなら DA の耐戦略性により得をしないので、定員を変える申告だけを調べる
        for a_pos, b_pos in cap_changing_deviations(old, counts, caps, tiebreak, rule):
            new = deviation_list(old, a_pos, b_pos)
            caps_dev = caps_from_counts(position_counts(np.vstack([np.delete(prefs, i, axis=0), new]), m),
                                        base, r, tiebreak, rule)
            work[i] = new
            a = da(work, score, caps_dev.astype(np.int64))
            work[i] = old
            best_rank[i] = min(best_rank[i], true_rank[i, a[i]])
            if best_rank[i] == 0:
                break

    gpa_quintile = pd.qcut(g, 5, labels=False)
    return pd.DataFrame(
        {
            "rank_truth": rank_truth + 1,
            "rank_best_dev": best_rank + 1,
            "rank_prev_rule": rank_prev + 1,
            "gpa_quintile": gpa_quintile,
        }
    )


def run_one(task):
    n, m, seed, k, alpha, gamma, mk, da_opts, rule = task
    rng = np.random.default_rng([seed, k, mk])
    da = da_impl.CheckedDA(*da_opts, seed=[seed, k, mk, 1])
    df = analyze_market(rng, n, m, alpha, gamma, da, rule)
    df["rule"], df["alpha"], df["gamma"], df["market"] = rule, alpha, gamma, mk
    return df, da.n_calls, da.n_checked


def run_all(run_one, tasks, workers=None):
    """tasks を並列に実行し、結果の DataFrame を連結する。DA の呼び出し回数と検算した回数を表示する。"""
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(run_one, tasks, chunksize=4))
    n_calls = sum(r[1] for r in results)
    n_checked = sum(r[2] for r in results)
    print(f"DA の呼び出し {n_calls} 回、うち検算 {n_checked} 回（すべて一致）", flush=True)
    return pd.concat([r[0] for r in results])


def da_options(args):
    return (args.backend, None if args.check == "none" else args.check, args.check_rate)


def summarize(out):
    rows = []
    for (alpha, gamma), d in out.groupby(["alpha", "gamma"]):
        gain = d.rank_truth - d.rank_best_dev
        rows.append(
            {
                "alpha": alpha,
                "gamma": gamma,
                "得をする学生(%)": 100 * (gain > 0).mean(),
                "1人以上いる市場(%)": 100 * d.assign(g=gain > 0).groupby("market").g.any().mean(),
                "改善幅の平均(位)": gain[gain > 0].mean(),
                "改善幅の最大(位)": gain.max(),
                "第1希望配属率_今年(%)": 100 * (d.rank_truth == 1).mean(),
                "第1希望配属率_前年度(%)": 100 * (d.rank_prev_rule == 1).mean(),
                "平均順位_今年": d.rank_truth.mean(),
                "平均順位_前年度": d.rank_prev_rule.mean(),
            }
        )
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--m", type=int, default=24)
    ap.add_argument("--markets", type=int, default=100)
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHAS))
    ap.add_argument("--seed", type=int, default=20260930)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--rule", choices=RULES, default="L", help="定員規則（既定: L）")
    ap.add_argument("--out", default=None, help="既定: results/capacity_manipulation_{rule}.csv")
    da_impl.add_arguments(ap)
    args = ap.parse_args()
    if args.out is None:
        args.out = f"results/capacity_manipulation_{args.rule}.csv"

    conds = list(itertools.product(args.alphas, GAMMAS))
    tasks = [
        (args.n, args.m, args.seed, k, alpha, gamma, mk, da_options(args), args.rule)
        for k, (alpha, gamma) in enumerate(conds)
        for mk in range(args.markets)
    ]
    out = run_all(run_one, tasks, args.workers)
    out.to_csv(args.out, index=False)
    summary = summarize(out)
    summary.to_csv(args.out.replace(".csv", "_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
