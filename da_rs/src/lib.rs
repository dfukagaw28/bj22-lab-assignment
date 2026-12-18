//! 学生提案型 DA（受入保留）アルゴリズムの Rust 実装。
//! sim/da.py の da_python・da_numba と同じ結果を返す（sim/check_da.py で確認）。

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

/// prefs: n × len の提出リスト（研究室番号、負の値はリストの終わり）
/// score: m × n の研究室による評価（大きいほど上位）
/// caps: 各研究室の定員
/// 戻り値: 各学生の配属先（未配属は -1）
fn da(prefs: &[i64], len: usize, score: &[f64], n: usize, caps: &[i64]) -> Vec<i64> {
    let m = caps.len();
    let maxcap = caps.iter().copied().max().unwrap_or(0).max(0) as usize + 1;
    // 研究室ごとの仮受入の学生と、その評価値（定員が小さいので最下位は線形探索で探す）
    let mut held = vec![0usize; m * maxcap];
    let mut held_score = vec![0f64; m * maxcap];
    let mut cnt = vec![0usize; m];
    let mut nxt = vec![0usize; n];
    let mut assign = vec![-1i64; n];
    // Python 版と同じく、学生 n-1 から順に処理し、断られた学生を次に処理する
    let mut stack: Vec<usize> = (0..n).collect();
    while let Some(i) = stack.pop() {
        if nxt[i] >= len {
            continue;
        }
        let j = prefs[i * len + nxt[i]];
        nxt[i] += 1;
        if j < 0 {
            nxt[i] = len;
            continue;
        }
        let j = j as usize;
        let cap = caps[j].max(0) as usize;
        let base = j * maxcap;
        let c = cnt[j];
        held[base + c] = i;
        held_score[base + c] = score[j * n + i];
        cnt[j] = c + 1;
        assign[i] = j as i64;
        if c + 1 > cap {
            let hs = &held_score[base..base + c + 1];
            let mut w = 0;
            for q in 1..=c {
                if hs[q] < hs[w] {
                    w = q;
                }
            }
            let k = held[base + w];
            held[base + w] = held[base + c];
            held_score[base + w] = held_score[base + c];
            cnt[j] = c;
            assign[k] = -1;
            stack.push(k);
        }
    }
    assign
}

#[pyfunction]
fn deferred_acceptance<'py>(
    py: Python<'py>,
    prefs: PyReadonlyArray2<'py, i64>,
    score: PyReadonlyArray2<'py, f64>,
    caps: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let p = prefs.as_array();
    let s = score.as_array();
    let (n, len) = p.dim();
    if s.dim().1 != n || s.dim().0 != caps.len()? {
        return Err(pyo3::exceptions::PyValueError::new_err("prefs, score, caps の大きさが合わない"));
    }
    // 連続でない配列はコピーしてから使う
    let p_vec;
    let p_slice = match p.as_slice() {
        Some(x) => x,
        None => {
            p_vec = p.iter().copied().collect::<Vec<_>>();
            &p_vec[..]
        }
    };
    let s_vec;
    let s_slice = match s.as_slice() {
        Some(x) => x,
        None => {
            s_vec = s.iter().copied().collect::<Vec<_>>();
            &s_vec[..]
        }
    };
    let c = caps.as_array().to_vec();
    let out = py.detach(|| da(p_slice, len, s_slice, n, &c));
    Ok(PyArray1::from_vec(py, out))
}

#[pymodule]
fn da_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(deferred_acceptance, m)?)?;
    Ok(())
}
