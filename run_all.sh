#!/bin/sh
# 原稿の数字・表・図をすべて計算し直す。このディレクトリで sh run_all.sh として実行する。
# capacity_manipulation・student_count・deviation_outcomes は時間がかかる（並列に計算する）。
set -e
RUN="uv run python"
mkdir -p results results/scale

# 5.1 節：DA の実装の確認（Rust 版を含むので，Rust がある場合だけ）
if command -v cargo >/dev/null 2>&1; then
  uv run --extra rust python sim/check_da.py
fi

# 5.1 節：偽りの申告の探索を総当たりと比べる
$RUN sim/check_small.py
$RUN sim/check_small.py --sizes 12x5,14x6 --trials 1000 --alphas 0 0.1 0.2 0.5 --rules L

# 表 1：人気の偏り α と第1希望の集まり方
$RUN sim/alpha_range.py

# 表 2・結果 1：得をできる学生（規則 F・L，12 条件 × 100 市場）
for rule in F L; do
  $RUN sim/capacity_manipulation.py --rule $rule
done
$RUN sim/pivotal.py               # 定員を左右できる学生
$RUN sim/summarize_uncertainty.py # 95% 信頼区間，規則 F と L の差
$RUN sim/summarize_overlap.py     # 規則 F と L で得をできる学生の重なり

# 表 3・結果 2：第1希望を偽ったときの損得（γ = 0.5，各 30 市場）
for rule in F L; do
  $RUN sim/deviation_outcomes.py --rule $rule
  $RUN sim/summarize_deviation.py --csv results/deviation_outcomes_$rule.csv
done
$RUN sim/summarize_reorder.py     # 2 番目以降の並べ替えが必要な学生

# 図 3・結果 3：学生数 288〜311 名
for rule in F L; do
  $RUN sim/student_count.py --rule $rule
done
$RUN sim/plot_student_count.py
$RUN sim/gap_vs_gain.py

# 表 4・結果 4：規則 P との比較（前年度との人気の相関 ρ）
$RUN sim/prev_rule_sensitivity.py

# 第 7 節（本研究の限界）：市場の規模を変える
for nm in "102 12" "66 12" "36 8"; do
  set -- $nm
  for rule in F L; do
    $RUN sim/capacity_manipulation.py --n $1 --m $2 --rule $rule \
      --out results/scale/capacity_manipulation_n$1_m$2_$rule.csv
  done
done
