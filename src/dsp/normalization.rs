/// Sayısal olarak kararlı lojistik sigmoid: 1 / (1 + exp(-k * (x - x0))).
pub fn sigmoid(x: f64, k: f64, x0: f64) -> f64 {
    let z = (-k * (x - x0)).clamp(-60.0, 60.0);
    1.0 / (1.0 + z.exp())
}

/// Değeri [min_val, max_val] aralığından [0.0, 1.0] aralığına doğrusal ölçekler ve kırpar.
pub fn minmax_norm(x: f64, min_val: f64, max_val: f64) -> f64 {
    if max_val <= min_val {
        return 0.0;
    }
    ((x - min_val) / (max_val - min_val)).clamp(0.0, 1.0)
}

/// Yerinde `select_nth_unstable_by` (Quickselect, O(N)) ile yüzdelik hesabı.
/// NaN/Inf değerlerini güvenli biçimde filtreler ve tam sıralama ile aynı lineer
/// interpolasyon sonucunu üretir.
pub fn percentile_in_place(data: &mut [f64], q: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    for v in data.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    let n = data.len();
    if n == 1 {
        return data[0];
    }

    let q_clamped = q.clamp(0.0, 100.0);
    let pos = (q_clamped / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;

    let (_, lo_ref, right) = data.select_nth_unstable_by(lo, |a, b| a.total_cmp(b));
    let lo_val = *lo_ref;

    if hi == lo || right.is_empty() {
        return lo_val;
    }

    // `right` dilimi `data[lo + 1..]` içindeki tüm >= lo_val elemanları içerir;
    // bunların minimumu sıralı dizideki `sorted[lo + 1]` değerine eşittir.
    let hi_val = right
        .iter()
        .copied()
        .min_by(|a, b| a.total_cmp(b))
        .unwrap_or(lo_val);

    lo_val * (1.0 - frac) + hi_val * frac
}

/// Dilimi değiştirmeden yüzdelik hesaplar (tek kopya + O(N) Quickselect).
pub fn percentile(data: &[f64], q: f64) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut buf = data.to_vec();
    percentile_in_place(&mut buf, q)
}

/// Medyan hesabı (`percentile(data, 50.0)`).
pub fn median(data: &[f64]) -> f64 {
    percentile(data, 50.0)
}
