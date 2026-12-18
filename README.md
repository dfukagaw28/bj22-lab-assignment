# 研究室配属の +1 の席の規則と DA の耐戦略性：シミュレーションのコード

次の論文のシミュレーション（第 5 節）を再現するコードです。

> 深川 大路「研究室配属における定員の決め方と耐戦略性：第1希望数に応じて定員を増やす規則は何をもたらすか」
> 『文化情報学』22 巻 1 号（掲載予定）

原稿の表・図・本文の数字は，すべてここにあるスクリプトで計算しました。

## 何を調べるか

学生 n 名を研究室 m 室に，学生提案型の受入保留（DA）アルゴリズムで配属します。
基本定員は ⌊n/m⌋ で，余りの r = n − m⌊n/m⌋ 席を「人気度」の高い r 研究室に 1 席ずつ加えます。

| 規則 | 人気度の比べ方 | 申告への依存 |
|---|---|---|
| F | 今年度の第1希望数（同数なら，あらかじめ決めた研究室の順） | する |
| L | 今年度の第1希望数，同数なら第2希望数，第3希望数，…（最後まで同数なら研究室の順） | する |
| P | 前年度の学生の申告に，規則 L と同じ比べ方を当てはめる | しない |

規則 F・L では，1 人の学生が申告を変えると +1 の席の行き先が変わりうるので，DA の耐戦略性が崩れます。
シミュレーションでは，全員が正直に申告している状態から 1 人だけが申告を変えたときに得をできる学生を数えます。

選好と評価は次のモデルで生成します（p_j，ε_ij，g_i，η_ij は標準正規分布）。

    u_ij = √α p_j + √(1−α) ε_ij      学生 i の研究室 j に対する効用（α：人気の偏り）
    s_ij = √γ g_i + √(1−γ) η_ij      研究室 j による学生 i の評価（γ：評価の共通性）

## 実行のしかた

[uv](https://docs.astral.sh/uv/) を使います。依存関係（numpy，pandas，numba，matplotlib）は `uv run` が自動で入れます。

```sh
uv run python sim/check_small.py     # 例：5.1 節の探索の照合（30 秒ほど）
sh run_all.sh                        # 原稿のすべての数字を計算し直す（時間がかかる）
```

- 出力は `results/` に書き出されます。`results/` には原稿の計算で得た集計（`*_summary.csv`）と図 3 を入れてあるので，
  計算し直した結果と比べられます。学生ごとの結果（`*_summary` のない CSV）は大きいので含めていません。
- 乱数の種はスクリプトに固定してあるので，同じ結果が得られます。
- DA は既定で numba 版を使い，呼び出しの 1% を Python 版でも計算して一致を確かめます（`--backend`，`--check`，`--check-rate`）。
  原稿の計算では Rust 版（`da_rs/`）を使い，numba 版で検算しました。3 つの実装は同じ結果を返します（`sim/check_da.py`）。
  Rust 版を使うには Rust のツールチェーンを入れ，`uv run --extra rust python ...` とします。

## 原稿との対応

| 原稿 | 内容 | スクリプト | 出力（`results/`） |
|---|---|---|---|
| 5.1 節 | DA の 3 実装の一致と安定性 | `check_da.py`（Rust が必要） | 画面 |
| 5.1 節 | 偽りの申告の探索と全順列の総当たりの比較 | `check_small.py` | 画面 |
| 表 1 | 人気の偏り α と第1希望の集まり方 | `alpha_range.py` | `alpha_range_summary.csv` |
| 表 2，結果 1 | 得をできる学生の割合，改善幅 | `capacity_manipulation.py --rule F／L` | `capacity_manipulation_{F,L}_summary.csv` |
| 結果 1 | 95% 信頼区間，規則 F と L の差 | `summarize_uncertainty.py` | `uncertainty_summary.csv` |
| 結果 1 | 定員を左右できる学生（命題 5 の確認） | `pivotal.py` | `pivotal_summary.csv` |
| 結果 1 | 規則 F と L で得をできる学生の重なり | `summarize_overlap.py` | `overlap_summary.csv` |
| 結果 1 | 2 番目以降の並べ替えが必要な学生 | `summarize_reorder.py` | `reorder_summary.csv` |
| 表 3，結果 2 | 第1希望を偽ったときの本人と他の学生の損得 | `deviation_outcomes.py`，`summarize_deviation.py` | `deviation_outcomes_{F,L}_summary.csv` |
| 図 3，結果 3 | 学生数 288〜311 名での得をできる学生 | `student_count.py`，`plot_student_count.py` | `student_count_{F,L}_summary.csv`，`student_count.png` |
| 結果 3 | +1 の境界の差 g との関係 | `gap_vs_gain.py` | `gap_vs_gain_by_{gap,seats}_summary.csv` |
| 表 4，結果 4 | 規則 P との第1希望配属率の差（ρ ごと） | `prev_rule_sensitivity.py` | `prev_rule_sensitivity_summary.csv` |
| 第 7 節 | 市場の規模を変えた場合（学生 36〜102 名） | `capacity_manipulation.py --n --m` | `scale/` |

実行の順序と引数は `run_all.sh` にまとめてあります。

## ファイル

```
sim/
  da.py                      DA（Python・numba・Rust）と検算つきの呼び出し
  capacity_manipulation.py   市場の生成，定員規則，偽りの申告の探索（他のスクリプトの土台）
  （その他）                 上の表の各スクリプト
da_rs/                       DA の Rust 実装（任意）
results/                     原稿の計算で得た集計と図
run_all.sh                   すべてを計算し直す
```

## ライセンス

MIT License（`LICENSE` を参照）。
