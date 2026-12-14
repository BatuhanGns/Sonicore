use ndarray::Array2;

use crate::dsp::{
    normalization::{minmax_norm, percentile_in_place, sigmoid},
    stft::spectral_flatness,
};

/// Aktif örnekler üzerinde Crest Factor (dB) bileşenini `[0.0, 1.0]` aralığında hesaplar.
/// Aktif örnek yoksa `None` döndürür.
pub fn compute_crest_score(y: &[f64], rms: &[f64]) -> Option<f64> {
    if y.is_empty() || rms.is_empty() {
        return None;
    }
    let max_rms = rms.iter().copied().fold(0.0_f64, f64::max);
    let active_sample_thresh = (0.01 * max_rms).max(1e-6);
    let mut abs_y: Vec<f64> = y
        .iter()
        .copied()
        .filter(|v| v.is_finite() && v.abs() > active_sample_thresh)
        .map(f64::abs)
        .collect();
    if abs_y.is_empty() {
        return None;
    }
    let rms_active =
        (abs_y.iter().map(|&v| v * v).sum::<f64>() / abs_y.len() as f64).sqrt() + 1e-12;
    let peak = percentile_in_place(&mut abs_y, 99.5) + 1e-9;
    let crest_db = 20.0 * (peak / rms_active).log10();
    Some(minmax_norm(crest_db, 5.0, 18.0))
}

/// Akustiklik için ham spektrogram ve RMS tabanlı ön-skoru (HPSS harmonik oranı hariç) hesaplar.
pub fn compute_acousticness_spectral_raw(
    crest_score: f64,
    s_mag: &Array2<f64>,
    freqs: &[f64],
    rms: &[f64],
) -> f64 {
    compute_acousticness_spectral_raw_with_ratio(crest_score, s_mag, freqs, rms).0
}

/// Akustiklik ön-skoruyla birlikte aktif çerçeve oranını (`active_frames / n_frames`) döndürür.
pub fn compute_acousticness_spectral_raw_with_ratio(
    crest_score: f64,
    s_mag: &Array2<f64>,
    freqs: &[f64],
    rms: &[f64],
) -> (f64, f64) {
    let (n_freqs, n_frames) = s_mag.dim();
    let max_rms = rms.iter().copied().fold(0.0_f64, f64::max);
    let active_thresh = 0.05 * max_rms;

    let active_frames: Vec<usize> = (0..n_frames.min(rms.len()))
        .filter(|&t| rms[t] > active_thresh)
        .collect();

    // 2. Sub-bas oranı (20-75 Hz vs 20-4000 Hz) ve Yüksek/Orta Frekans Oranı
    let mut sub_power = 0.0;
    let mut base_power = 0.0;
    let mut hi_power = 1e-12;
    let mut mid_power = 1e-12;

    for k in 0..n_freqs {
        let f = freqs[k];
        let mut row_pow = 0.0;
        for t in 0..n_frames {
            let m = s_mag[[k, t]];
            row_pow += m * m;
        }
        if (20.0..=75.0).contains(&f) {
            sub_power += row_pow;
        }
        if (20.0..=4000.0).contains(&f) {
            base_power += row_pow;
        }
        if (3000.0..=10000.0).contains(&f) {
            hi_power += row_pow;
        }
        if (100.0..3000.0).contains(&f) {
            mid_power += row_pow;
        }
    }
    let sub_ratio = sub_power / (base_power + 1e-12);
    let no_sub_score = 1.0 - minmax_norm(sub_ratio, 0.05, 0.45);

    // 3. Yüksek/Orta Frekans Oranı (dB) -> Sıcaklık
    let hi_mid_db = 10.0 * (hi_power / mid_power).log10();
    let warmth_score = 1.0 - minmax_norm(hi_mid_db, -24.0, -6.0);

    // 4. Üst-bant (2-8 kHz) ve tam-bant spektral düzlük (kopyasız, yalnızca aktif çerçeveler)
    let full_flatness = spectral_flatness(s_mag);
    let mean_full_flat = if !active_frames.is_empty() {
        active_frames.iter().map(|&t| full_flatness[t]).sum::<f64>() / active_frames.len() as f64
    } else {
        full_flatness.mean().unwrap_or(0.5)
    };

    let up_indices: Vec<usize> = freqs
        .iter()
        .enumerate()
        .filter_map(|(k, &f)| {
            if (2000.0..=8000.0).contains(&f) {
                Some(k)
            } else {
                None
            }
        })
        .collect();
    let mean_up_flat = if !up_indices.is_empty() {
        let inv_up = 1.0 / up_indices.len() as f64;
        let frames_to_eval: &[usize] = &active_frames;
        let mut flat_sum = 0.0;
        let count = if !frames_to_eval.is_empty() {
            for &t in frames_to_eval {
                let mut log_sum = 0.0;
                let mut power_sum = 0.0;
                for &k in &up_indices {
                    let m = s_mag[[k, t]];
                    let p = m * m + 1e-12;
                    log_sum += p.ln();
                    power_sum += p;
                }
                if power_sum >= 1e-9 {
                    let geo_mean = (log_sum * inv_up).exp();
                    let arith_mean = power_sum * inv_up + 1e-12;
                    flat_sum += (geo_mean / arith_mean).clamp(0.0, 1.0);
                }
            }
            frames_to_eval.len()
        } else {
            for t in 0..n_frames {
                let mut log_sum = 0.0;
                let mut power_sum = 0.0;
                for &k in &up_indices {
                    let m = s_mag[[k, t]];
                    let p = m * m + 1e-12;
                    log_sum += p.ln();
                    power_sum += p;
                }
                if power_sum >= 1e-9 {
                    let geo_mean = (log_sum * inv_up).exp();
                    let arith_mean = power_sum * inv_up + 1e-12;
                    flat_sum += (geo_mean / arith_mean).clamp(0.0, 1.0);
                }
            }
            n_frames
        };
        flat_sum / count.max(1) as f64
    } else {
        mean_full_flat
    };
    let combined_flat = 0.5 * mean_up_flat + 0.5 * mean_full_flat;
    let tonal_purity = 1.0 - minmax_norm(combined_flat, 0.02, 0.45);

    // 5. RMS dinamik varyasyonu (yalnızca aktif çerçeveler üzerinde CV = std / mean)
    let (mean_rms, count_rms) = if !active_frames.is_empty() {
        (
            active_frames.iter().map(|&t| rms[t]).sum::<f64>() / active_frames.len() as f64,
            active_frames.len(),
        )
    } else {
        (rms.iter().sum::<f64>() / rms.len() as f64, rms.len())
    };
    let var_rms = if !active_frames.is_empty() {
        active_frames
            .iter()
            .map(|&t| (rms[t] - mean_rms).powi(2))
            .sum::<f64>()
            / count_rms as f64
    } else {
        rms.iter().map(|&r| (r - mean_rms).powi(2)).sum::<f64>() / count_rms as f64
    };
    let rms_cv = var_rms.sqrt() / (mean_rms + 1e-9);
    let dyn_score = minmax_norm(rms_cv, 0.10, 0.75);

    let base_raw = 0.25 * crest_score
        + 0.25 * no_sub_score
        + 0.20 * warmth_score
        + 0.15 * tonal_purity
        + 0.10 * dyn_score;
    let active_ratio = if n_frames > 0 && !rms.is_empty() {
        (active_frames.len() as f64 / n_frames.min(rms.len()) as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (base_raw, active_ratio)
}

/// Ön-skoru HPSS harmonik/vurmalı enerji oranıyla birleştirerek nihai akustiklik değerini üretir.
pub fn finalize_acousticness(base_raw: f64, harmonic_energy: f64, percussive_energy: f64) -> f64 {
    let harmonic_ratio = harmonic_energy / (harmonic_energy + percussive_energy + 1e-12);
    sigmoid(base_raw + 0.05 * harmonic_ratio, 5.5, 0.52)
}

/// Akustiklik (0..1) hesaplar — akustik enstrüman/kayıt vs elektronik/yoğun işlenmiş prodüksiyon ayrımı.
pub fn compute_acousticness(
    y: &[f64],
    s_mag: &Array2<f64>,
    freqs: &[f64],
    s_harmonic: &Array2<f64>,
    s_percussive: &Array2<f64>,
    rms: &[f64],
) -> f64 {
    let Some(crest_score) = compute_crest_score(y, rms) else {
        return 0.0;
    };
    let base_raw = compute_acousticness_spectral_raw(crest_score, s_mag, freqs, rms);
    let e_h: f64 = s_harmonic.iter().map(|&v| v * v).sum();
    let e_p: f64 = s_percussive.iter().map(|&v| v * v).sum();
    finalize_acousticness(base_raw, e_h, e_p)
}
