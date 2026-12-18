"""DA の 3 つの実装（Python・numba・Rust）が同じ結果を返し，その結果が安定であることを確かめる。

- 小〜中規模の無作為な例: 定員（0 を含む）や希望リストの長さ（未配属が出る場合を含む）をばらばらにする
- シミュレーションと同じ規模の市場: 300 名・24 研究室
安定性は DA によらない方法で調べる（正当な不満も，空席への不満もないこと）。
Rust 版を含むので，実行には Rust が必要。
"""

import argparse

import numpy as np

import da
from capacity_manipulation import caps_from_counts, generate_market


def is_stable(prefs, score, caps, assign):
    m = len(caps)
    load = np.bincount(assign[assign >= 0], minlength=m)
    worst = [min((score[j, i] for i in np.flatnonzero(assign == j)), default=np.inf) for j in range(m)]
    for i, p in enumerate(prefs):
        for j in p:
            if j < 0 or j == assign[i]:
                break
            if load[j] < caps[j] or score[j, i] > worst[j]:
                return False
    return True


def check(prefs, score, caps, stats):
    prefs, score, caps = da.as_inputs(prefs, score, caps)
    results = {name: fn(prefs, score, caps) for name, fn in da.IMPLS.items()}
    ref = results["python"]
    stats["instances"] += 1
    for name, a in results.items():
        if not np.array_equal(a, ref):
            stats[f"mismatch_{name}"] += 1
    if not is_stable(prefs, score, caps, ref):
        stats["unstable"] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", type=int, default=5000)
    ap.add_argument("--large", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    stats = {"instances": 0, "unstable": 0, **{f"mismatch_{k}": 0 for k in da.IMPLS}}
    rng = np.random.default_rng(args.seed)
    for _ in range(args.small):
        n, m = int(rng.integers(1, 40)), int(rng.integers(1, 8))
        caps = rng.integers(0, 6, m)
        score = rng.standard_normal((m, n))
        prefs = np.full((n, m), -1)
        for i in range(n):
            p = rng.permutation(m)[: int(rng.integers(0, m + 1))]
            prefs[i, : len(p)] = p
        check(prefs, score, caps, stats)
    for k in range(args.large):
        r = np.random.default_rng([args.seed, k])
        prefs, score, _, _, tb = generate_market(r, 300, 24, [0.2, 0.5, 0.8][k % 3], [0.0, 0.5, 1.0][(k // 3) % 3])
        caps = caps_from_counts(np.bincount(prefs[:, 0], minlength=24), 12, 12, tb)
        check(prefs, score, caps, stats)
    print(stats)
    bad = stats["unstable"] + sum(v for k, v in stats.items() if k.startswith("mismatch_"))
    print("OK: 3つの実装はすべて一致し、結果はすべて安定" if bad == 0 else "NG")
    raise SystemExit(bad != 0)


if __name__ == "__main__":
    main()
