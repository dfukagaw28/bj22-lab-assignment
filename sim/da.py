"""学生提案型 DA（受入保留）アルゴリズム。

同じ計算を 3 通りに実装している。引数と戻り値はどれも同じ:
    prefs: (n, L) の int64 配列。学生 i の希望リスト（研究室番号）。リストが L より短ければ残りを -1 で埋める
    score: (m, n) の float64 配列。score[j, i] は研究室 j による学生 i の評価（大きいほど上位）
    caps:  (m,) の int64 配列。各研究室の定員
    戻り値: (n,) の int64 配列。各学生の配属先（未配属は -1）

- python: 標準ライブラリだけの実装（遅い）
- numba:  numba でコンパイルする実装（既定）
- rust:   da_rs/ の Rust 実装（`uv run --with ./da_rs` でビルドされる。Rust が必要）

CheckedDA は 1 つの実装で計算し，その一部を別の実装でも計算して結果の一致を確かめる（検算）。
原稿の計算は --backend rust --check numba（呼び出しの 1% を検算）で行った。
"""

import heapq

import numpy as np

BACKENDS = ("numba", "rust", "python")


def da_python(prefs, score, caps):
    # numpy 配列の要素を1つずつ読むと遅いので、Python のリストに直してから計算する
    prefs, score, caps = prefs.tolist(), score.tolist(), caps.tolist()
    n = len(prefs)
    nxt = [0] * n
    held = [[] for _ in caps]  # (score, i) の最小ヒープ。先頭が最下位
    free = list(range(n))
    assign = [-1] * n
    while free:
        i = free.pop()
        p = prefs[i]
        if nxt[i] >= len(p) or p[nxt[i]] < 0:
            continue
        j = p[nxt[i]]
        nxt[i] += 1
        h = held[j]
        heapq.heappush(h, (score[j][i], i))
        assign[i] = j
        if len(h) > caps[j]:
            _, k = heapq.heappop(h)
            assign[k] = -1
            free.append(k)
    return np.array(assign, dtype=np.int64)


_numba_impl = None


def _compile_numba():
    from numba import njit

    @njit(cache=True)
    def da(prefs, score, caps):
        n, length = prefs.shape
        m = caps.shape[0]
        maxcap = max(caps.max(), 0) + 1 if m > 0 else 1
        # 研究室ごとの仮受入の学生と、その評価値（定員が小さいので最下位は線形探索で探す）
        held = np.empty((m, maxcap), dtype=np.int64)
        held_score = np.empty((m, maxcap), dtype=np.float64)
        cnt = np.zeros(m, dtype=np.int64)
        nxt = np.zeros(n, dtype=np.int64)
        assign = np.full(n, -1, dtype=np.int64)
        # Python 版と同じく、学生 n-1 から順に処理し、断られた学生を次に処理する
        stack = np.arange(n, dtype=np.int64)
        top = n
        while top > 0:
            top -= 1
            i = stack[top]
            if nxt[i] >= length or prefs[i, nxt[i]] < 0:
                continue
            j = prefs[i, nxt[i]]
            nxt[i] += 1
            c = cnt[j]
            held[j, c] = i
            held_score[j, c] = score[j, i]
            cnt[j] = c + 1
            assign[i] = j
            if c + 1 > caps[j]:
                w = 0
                for q in range(1, c + 1):
                    if held_score[j, q] < held_score[j, w]:
                        w = q
                k = held[j, w]
                held[j, w] = held[j, c]
                held_score[j, w] = held_score[j, c]
                cnt[j] = c
                assign[k] = -1
                stack[top] = k
                top += 1
        return assign

    return da


def da_numba(prefs, score, caps):
    global _numba_impl
    if _numba_impl is None:
        _numba_impl = _compile_numba()
    return _numba_impl(prefs, score, caps)


def da_rust(prefs, score, caps):
    import da_rs

    return da_rs.deferred_acceptance(prefs, score, caps)


IMPLS = {"python": da_python, "numba": da_numba, "rust": da_rust}


def as_inputs(prefs, score, caps):
    """引数を各実装が受け付ける型（C 連続の int64 / float64 配列）にそろえる。"""
    return (
        np.ascontiguousarray(prefs, dtype=np.int64),
        np.ascontiguousarray(score, dtype=np.float64),
        np.ascontiguousarray(caps, dtype=np.int64),
    )


class DAMismatch(AssertionError):
    pass


class CheckedDA:
    """本番の実装（backend）で DA を計算し、割合 check_rate で別の実装（check）でも計算して一致を確かめる。

    検算する呼び出しは seed から決まる乱数で選ぶので、同じ seed なら同じ呼び出しが検算される。
    食い違ったら DAMismatch を送出する（入力を保存しておけば再現できる）。
    """

    def __init__(self, backend="numba", check="python", check_rate=0.01, seed=0):
        if backend not in IMPLS or (check is not None and check not in IMPLS):
            raise ValueError(f"backend と check は {BACKENDS} のいずれか")
        self.backend, self.check, self.check_rate = backend, check, check_rate
        self.main_fn = IMPLS[backend]
        self.check_fn = IMPLS[check] if check else None
        self.rng = np.random.default_rng(seed)
        self.n_calls = 0
        self.n_checked = 0

    def __call__(self, prefs, score, caps):
        a = self.main_fn(prefs, score, caps)
        self.n_calls += 1
        if self.check_fn is not None and self.check_rate > 0 and self.rng.random() < self.check_rate:
            b = self.check_fn(prefs, score, caps)
            self.n_checked += 1
            if not np.array_equal(a, b):
                raise DAMismatch(
                    f"{self.backend} と {self.check} の結果が異なる"
                    f"（{self.n_calls} 回目の呼び出し、n={prefs.shape[0]}, m={caps.shape[0]}）"
                )
        return a


def add_arguments(ap):
    """各シミュレーションのスクリプトに共通のコマンドライン引数。"""
    ap.add_argument("--backend", choices=BACKENDS, default="numba", help="DA の実装（既定: numba）")
    ap.add_argument("--check", choices=BACKENDS + ("none",), default="python",
                    help="検算に使う実装（既定: python，none で検算しない）")
    ap.add_argument("--check-rate", type=float, default=0.01, help="検算する呼び出しの割合（既定: 0.01）")

