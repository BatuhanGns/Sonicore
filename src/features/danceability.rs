use ndarray::Array2;

use crate::{dsp::normalization::minmax_norm, features::bpm::TempoAnalysis};

/// Dans edilebilirlik (0..1) hesaplar.
/// 75-165 BPM geniş dans platosu, nabız belirginliği, vuruş düzenliliği,
/// vurmalı bas groove'u (20-250 Hz), 2-vuruş ölçü tutarlılığı ve yarım-vuruş
/// ritmik alt-bölüm gücünü (`subdivision_strength`) birleştirir.
/// Not: `subdivision_strength` gerçek metrik senkop değil, vuruş-içi ritmik katman yoğunluğudur.
/// Güvenilir bir tempo ölçümü yoksa (`!tempo.is_reliable`) skor `0.35x` sönümlenir.
pub fn compute_danceability(
    s_mag_norm: &Array2<f64>,
    s_percussive: &Array2<f64>,
    freqs: &[f64],
    tempo: &TempoAnalysis,
) -> f64 {
    let (n_freqs, n_frames) = s_mag_norm.dim();
    let mut bass_perc_power = 0.0;
    for k in 0..n_freqs {
        if (20.0..=250.0).contains(&freqs[k]) {
            for t in 0..n_frames {
                let p = s_percussive[[k, t]];
                bass_perc_power += p * p;
            }
        }
    }
    compute_danceability_with_bass_power(s_mag_norm, bass_perc_power, tempo)
}

/// Önceden hesaplanmış `[20 Hz, 250 Hz]` vurmalı bas gücüyle dans edilebilirlik hesaplar
/// (`s_percussive` tam matrisini bellekte tutmaya gerek bırakmaz).
pub fn compute_danceability_with_bass_power(
    s_mag_norm: &Array2<f64>,
    bass_perc_power: f64,
    tempo: &TempoAnalysis,
) -> f64 {
    // 1. Geniş tempo uygunluğu: ölçüm güvenilir değilse 0.0; güvenilirse [75, 165] BPM arası 1.0,
    // dışarıda yumuşak Gauss düşüşü.
    let tempo_suitability = if !tempo.is_reliable {
        0.0
    } else if (75.0..=165.0).contains(&tempo.bpm) {
        1.0
    } else if tempo.bpm < 75.0 {
        (-0.5 * ((75.0 - tempo.bpm) / 25.0).powi(2)).exp()
    } else {
        (-0.5 * ((tempo.bpm - 165.0) / 30.0).powi(2)).exp()
    };

    // 2. Toplam güç ve vurmalı bas groove oranı
    let total_power: f64 = s_mag_norm.iter().map(|&m| m * m).sum();
    let bass_perc_ratio = bass_perc_power / (total_power + 1e-12);
    let bass_groove = minmax_norm(bass_perc_ratio, 0.01, 0.30);

    // 3. Yarım-vuruş alt-bölüm katmanı (yalnızca düzenli vuruşla birlikte anlamlıdır)
    let subdivision_layer =
        tempo.subdivision_strength * (0.5 * tempo.pulse_clarity + 0.5 * tempo.beat_regularity);

    let raw = 0.30 * tempo.pulse_clarity
        + 0.22 * tempo.beat_regularity
        + 0.15 * tempo_suitability
        + 0.13 * bass_groove
        + 0.13 * tempo.bar_consistency
        + 0.07 * subdivision_layer;

    let score = if tempo.is_reliable { raw } else { raw * 0.35 };
    score.clamp(0.0, 1.0)
}

/// Ortak `total_power` ve `bass_perc_power` skalerleriyle tekrarlı spektrogram taraması
/// yapmadan dans edilebilirlik (0..1) hesaplar.
pub fn compute_danceability_with_summaries(
    total_power: f64,
    bass_perc_power: f64,
    tempo: &TempoAnalysis,
) -> f64 {
    let tempo_suitability = if !tempo.is_reliable {
        0.0
    } else if (75.0..=165.0).contains(&tempo.bpm) {
        1.0
    } else if tempo.bpm < 75.0 {
        (-0.5 * ((75.0 - tempo.bpm) / 25.0).powi(2)).exp()
    } else {
        (-0.5 * ((tempo.bpm - 165.0) / 30.0).powi(2)).exp()
    };

    let bass_perc_ratio = bass_perc_power / (total_power + 1e-12);
    let bass_groove = minmax_norm(bass_perc_ratio, 0.01, 0.30);

    let subdivision_layer =
        tempo.subdivision_strength * (0.5 * tempo.pulse_clarity + 0.5 * tempo.beat_regularity);

    let raw = 0.30 * tempo.pulse_clarity
        + 0.22 * tempo.beat_regularity
        + 0.15 * tempo_suitability
        + 0.13 * bass_groove
        + 0.13 * tempo.bar_consistency
        + 0.07 * subdivision_layer;

    let score = if tempo.is_reliable { raw } else { raw * 0.35 };
    score.clamp(0.0, 1.0)
}
