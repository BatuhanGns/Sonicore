use ndarray::Array2;

use crate::{dsp::normalization::minmax_norm, features::bpm::TempoAnalysis};

fn tempo_suitability_curve(bpm: f64) -> f64 {
    if (75.0..=165.0).contains(&bpm) {
        1.0
    } else if bpm < 75.0 {
        (-0.5 * ((75.0 - bpm) / 25.0).powi(2)).exp()
    } else {
        (-0.5 * ((bpm - 165.0) / 30.0).powi(2)).exp()
    }
}

/// Dans edilebilirlik (0..1) hesaplar.
/// 75-165 BPM geniş dans platosu, nabız belirginliği, vuruş düzenliliği,
/// vurmalı bas groove'u (20-250 Hz), 2-vuruş ölçü tutarlılığı ve yarım-vuruş
/// ritmik alt-bölüm gücünü (`subdivision_strength`) sürekli bir modelde birleştirir.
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
    let total_power: f64 = s_mag_norm.iter().map(|&m| m * m).sum();
    compute_danceability_with_summaries(total_power, bass_perc_power, tempo)
}

/// Ortak `total_power` ve `bass_perc_power` skalerleriyle tekrarlı spektrogram taraması
/// yapmadan dans edilebilirlik (0..1) hesaplar.
///
/// İkili `is_reliable` eşiğine dayalı sert çarpım (`0.35x`) yerine sürekli ve kalibre edilmiş
/// ritmik hareket göstergeleri kullanır; böylece BPM belirsizliğinde yapay skor uçurumu oluşmaz.
pub fn compute_danceability_with_summaries(
    total_power: f64,
    bass_perc_power: f64,
    tempo: &TempoAnalysis,
) -> f64 {
    compute_danceability_with_flux(total_power, bass_perc_power, 0.025, tempo)
}

/// Akı yoğunluğu (`flux_density`) ve güvenilmez BPM durumlarında `raw_bpm_candidate`
/// katkısını güvenle ölçekleyen sürekli dans edilebilirlik modeli.
pub fn compute_danceability_with_flux(
    total_power: f64,
    bass_perc_power: f64,
    flux_density: f64,
    tempo: &TempoAnalysis,
) -> f64 {
    let cand_bpm = if tempo.bpm > 0.0 {
        tempo.bpm
    } else {
        tempo.raw_bpm_candidate
    };

    let conf = tempo.bpm_confidence.clamp(0.0, 1.0);
    let pulse = tempo.pulse_clarity.clamp(0.0, 1.0);
    let reg = tempo.beat_regularity.clamp(0.0, 1.0);

    let tempo_suitability = if tempo.is_reliable && tempo.bpm > 0.0 {
        tempo_suitability_curve(tempo.bpm) * (0.78 + 0.22 * conf)
    } else if cand_bpm > 0.0 {
        // Güvenilmez BPM adayını güven ve nabız belirginliğiyle orantılı kullan (baskın kılma)
        let cand_weight = (0.30 + 0.70 * conf) * (0.45 + 0.55 * pulse);
        tempo_suitability_curve(cand_bpm) * cand_weight
    } else {
        0.0
    };

    let bass_perc_ratio = bass_perc_power / (total_power + 1e-12);
    let bass_groove = minmax_norm(bass_perc_ratio, 0.01, 0.30);
    let flux_norm = minmax_norm(flux_density, 0.008, 0.035);

    let subdivision_layer = tempo.subdivision_strength * (0.5 * pulse + 0.5 * reg);

    let rhythmic_stability = if tempo.is_reliable {
        reg
    } else {
        reg * (0.55 + 0.45 * (0.6 * pulse + 0.4 * flux_norm))
    };

    let score = 0.25 * pulse
        + 0.21 * rhythmic_stability
        + 0.14 * tempo_suitability
        + 0.13 * bass_groove
        + 0.12 * tempo.bar_consistency
        + 0.06 * subdivision_layer
        + 0.05 * tempo.onset_strength
        + 0.04 * flux_norm;

    score.clamp(0.0, 1.0)
}
