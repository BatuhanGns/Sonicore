use ndarray::Array2;

use crate::dsp::{
    normalization::{minmax_norm, percentile, sigmoid},
    stft::{spectral_centroid, SpectralSummaries},
};

/// Algısal Enerji (0..1) hesaplar.
/// Doğrudan BPM bağımlılığı kaldırılmıştır (yavaş ama güçlü rock yüksek, hızlı ama sakin klasik
/// düşük-orta enerji alır). RMS ses şiddeti (%25), kazanç-bağımsız spektral akı (%25),
/// spektral parlaklık/centroid (%20), yüksek frekans enerji oranı (%15) ve P90 geçici akı
/// yoğunluğunu (%15) birleştirir.
pub fn compute_energy(
    s_mag_norm: &Array2<f64>,
    freqs: &[f64],
    rms: &[f64],
    onset_env: &[f64],
) -> f64 {
    // 1. Gerçek algısal RMS dBFS [-42, -6]
    let rms_mean = if rms.is_empty() {
        0.0
    } else {
        (rms.iter().map(|&v| v * v).sum::<f64>() / rms.len() as f64).sqrt()
    };
    let rms_db = 20.0 * (rms_mean + 1e-9).log10();
    let rms_norm = minmax_norm(rms_db, -42.0, -6.0);

    // 2. Kazanç-bağımsız Spektral Akı yoğunluğu (ortalama ve P90 geçici tepe yoğunluğu)
    let n_freqs = s_mag_norm.nrows().max(1);
    let mean_onset = if onset_env.is_empty() {
        0.0
    } else {
        onset_env.iter().sum::<f64>() / onset_env.len() as f64
    };
    let mean_flux_per_bin = mean_onset / n_freqs as f64;
    let flux_norm = minmax_norm(mean_flux_per_bin, 0.015, 0.40);

    let p90_flux_per_bin = percentile(onset_env, 90.0) / n_freqs as f64;
    let transient_norm = minmax_norm(p90_flux_per_bin, 0.02, 0.65);

    // 3. Spektral Centroid [300, 4500] Hz
    let centroids = spectral_centroid(s_mag_norm, freqs);
    let centroid_mean = centroids.mean().unwrap_or(300.0);
    let centroid_norm = minmax_norm(centroid_mean, 300.0, 4500.0);

    // 4. Yüksek frekans enerji oranı (> 3000 Hz)
    let (rows, cols) = s_mag_norm.dim();
    let mut total_power = 0.0;
    let mut hf_power = 0.0;
    for k in 0..rows {
        let is_hf = freqs[k] > 3000.0;
        for t in 0..cols {
            let p = s_mag_norm[[k, t]] * s_mag_norm[[k, t]];
            total_power += p;
            if is_hf {
                hf_power += p;
            }
        }
    }
    let hf_ratio = hf_power / (total_power + 1e-12);
    let hf_norm = minmax_norm(hf_ratio, 0.0, 0.45);

    let raw = 0.25 * rms_norm
        + 0.25 * flux_norm
        + 0.20 * centroid_norm
        + 0.15 * hf_norm
        + 0.15 * transient_norm;

    sigmoid(raw, 5.5, 0.40)
}

/// Ortak `SpectralSummaries` çıktısını kullanarak tekrarlı `spectral_centroid`, `total_power` ve
/// `hf_power` taramaları olmadan algısal enerji (0..1) hesaplar.
pub fn compute_energy_with_summaries(
    n_freqs: usize,
    rms: &[f64],
    onset_env: &[f64],
    summaries: &SpectralSummaries,
) -> f64 {
    let rms_mean = if rms.is_empty() {
        0.0
    } else {
        (rms.iter().map(|&v| v * v).sum::<f64>() / rms.len() as f64).sqrt()
    };
    let rms_db = 20.0 * (rms_mean + 1e-9).log10();
    let rms_norm = minmax_norm(rms_db, -42.0, -6.0);

    let n_freqs_nz = n_freqs.max(1);
    let mean_onset = if onset_env.is_empty() {
        0.0
    } else {
        onset_env.iter().sum::<f64>() / onset_env.len() as f64
    };
    let mean_flux_per_bin = mean_onset / n_freqs_nz as f64;
    let flux_norm = minmax_norm(mean_flux_per_bin, 0.015, 0.40);

    let p90_flux_per_bin = percentile(onset_env, 90.0) / n_freqs_nz as f64;
    let transient_norm = minmax_norm(p90_flux_per_bin, 0.02, 0.65);

    let centroid_norm = minmax_norm(summaries.mean_centroid, 300.0, 4500.0);
    let hf_ratio = summaries.hf_power / (summaries.total_power + 1e-12);
    let hf_norm = minmax_norm(hf_ratio, 0.0, 0.45);

    let raw = 0.25 * rms_norm
        + 0.25 * flux_norm
        + 0.20 * centroid_norm
        + 0.15 * hf_norm
        + 0.15 * transient_norm;

    sigmoid(raw, 5.5, 0.40)
}
