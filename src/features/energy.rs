use ndarray::Array2;

use crate::dsp::{
    normalization::{minmax_norm, percentile, sigmoid},
    stft::{spectral_centroid, SpectralSummaries},
};

/// Algısal Enerji (0..1) hesaplar.
/// Doğrudan BPM ve mastering ses yüksekliği bağımlılığı azaltılmıştır:
/// geçici spektral akı yoğunluğu (%30), P90 geçici tepe yoğunluğu (%20),
/// spektral parlaklık/centroid (%20), yüksek frekans enerji oranı (%15) ve
/// algısal RMS ses şiddetini (%15) birleştirir; `x0 = 0.50` merkezli sigmoid ile ölçeklenir.
pub fn compute_energy(
    s_mag_norm: &Array2<f64>,
    freqs: &[f64],
    rms: &[f64],
    onset_env: &[f64],
) -> f64 {
    let centroids = spectral_centroid(s_mag_norm, freqs);
    let centroid_mean = centroids.mean().unwrap_or(300.0);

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

    let summaries = SpectralSummaries {
        mean_centroid: centroid_mean,
        mean_flatness: 0.0,
        total_power,
        hf_power,
    };

    compute_energy_with_summaries(rows, rms, onset_env, &summaries)
}

/// Ortak `SpectralSummaries` çıktısını kullanarak tekrarlı `spectral_centroid`, `total_power` ve
/// `hf_power` taramaları olmadan algısal enerji (0..1) hesaplar.
pub fn compute_energy_with_summaries(
    n_freqs: usize,
    rms: &[f64],
    onset_env: &[f64],
    summaries: &SpectralSummaries,
) -> f64 {
    // 1. Algısal RMS dBFS [-40, -5] (mastering yüksekliğinin aşırı baskın olmasını önlemek için %15 ağırlık)
    let rms_mean = if rms.is_empty() {
        0.0
    } else {
        (rms.iter().map(|&v| v * v).sum::<f64>() / rms.len() as f64).sqrt()
    };
    let rms_db = 20.0 * (rms_mean + 1e-9).log10();
    let rms_norm = minmax_norm(rms_db, -40.0, -5.0);

    // 2. Kazanç-bağımsız Spektral Akı yoğunluğu (ortalama ve P90 geçici tepe yoğunluğu)
    let n_freqs_nz = n_freqs.max(1);
    let mean_onset = if onset_env.is_empty() {
        0.0
    } else {
        onset_env.iter().sum::<f64>() / onset_env.len() as f64
    };
    let mean_flux_per_bin = mean_onset / n_freqs_nz as f64;
    let flux_norm = minmax_norm(mean_flux_per_bin, 0.015, 0.35);

    let p90_flux_per_bin = percentile(onset_env, 90.0) / n_freqs_nz as f64;
    let transient_norm = minmax_norm(p90_flux_per_bin, 0.02, 0.60);

    // 3. Spektral Centroid [300, 4500] Hz
    let centroid_norm = minmax_norm(summaries.mean_centroid, 300.0, 4500.0);

    // 4. Yüksek frekans enerji oranı (> 3000 Hz)
    let hf_ratio = summaries.hf_power / (summaries.total_power + 1e-12);
    let hf_norm = minmax_norm(hf_ratio, 0.0, 0.45);

    let raw = 0.15 * rms_norm
        + 0.30 * flux_norm
        + 0.20 * transient_norm
        + 0.20 * centroid_norm
        + 0.15 * hf_norm;

    sigmoid(raw, 5.0, 0.50)
}
