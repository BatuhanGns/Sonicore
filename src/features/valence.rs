use ndarray::{Array2, Axis};

use crate::{
    dsp::{
        normalization::{minmax_norm, sigmoid},
        stft::{spectral_centroid, spectral_flatness, SpectralSummaries},
    },
    features::bpm::TempoAnalysis,
};

const KRUMHANSL_MAJOR: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const KRUMHANSL_MINOR: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

/// Yarım ton uzaklığı d in [1..=6] için müzik teorisi tabanlı armonik konsonans ağırlıkları:
/// d=1 (m2/M7: -1.0), d=2 (M2/m7: -0.2), d=3 (m3/M6: +0.5),
/// d=4 (M3/m6: +0.8), d=5 (P4/P5: +1.0), d=6 (triton: -0.7).
const INTERVAL_WEIGHTS: [f64; 7] = [0.0, -1.0, -0.2, 0.5, 0.8, 1.0, -0.7];

fn pearson_corr(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let mean_a = a.iter().sum::<f64>() / 12.0;
    let mean_b = b.iter().sum::<f64>() / 12.0;
    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for i in 0..12 {
        let da = a[i] - mean_a;
        let db = b[i] - mean_b;
        dot += da * db;
        norm_a += da * da;
        norm_b += db * db;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom < 1e-12 {
        0.0
    } else {
        dot / denom
    }
}

fn rotated_profile(profile: &[f64; 12], shift: usize) -> [f64; 12] {
    let mut out = [0.0; 12];
    for i in 0..12 {
        out[(i + shift) % 12] = profile[i];
    }
    out
}

/// Çerçeve bazlı ikili perde sınıfı aralık konsonansı [0.0, 1.0].
fn compute_frame_consonance(chroma: &Array2<f64>) -> f64 {
    let n_frames = chroma.ncols();
    if n_frames == 0 {
        return 0.5;
    }
    let mut sum_cons = 0.0;
    let mut active_count = 0usize;

    for t in 0..n_frames {
        let mut c = [0.0; 12];
        let mut c_sum = 0.0;
        for i in 0..12 {
            let v = chroma[[i, t]].max(0.0);
            c[i] = v;
            c_sum += v;
        }
        if c_sum < 1e-6 {
            continue;
        }
        for v in &mut c {
            *v /= c_sum;
        }

        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..12 {
            for j in (i + 1)..12 {
                let p = c[i] * c[j];
                if p > 1e-9 {
                    let diff = j - i;
                    let d = diff.min(12 - diff);
                    num += p * INTERVAL_WEIGHTS[d];
                    den += p;
                }
            }
        }
        let frame_cons = if den > 1e-4 {
            minmax_norm(num / den, -0.35, 0.65)
        } else {
            0.55
        };
        sum_cons += frame_cons;
        active_count += 1;
    }

    if active_count == 0 {
        0.5
    } else {
        sum_cons / active_count as f64
    }
}

/// Müzikal pozitiflik / valans tahmini (0..1).
/// Arousal (uyarılma) ile valans arasındaki ayrımı korumak için:
/// - Tempo katkısı doğrusal değil, 120 BPM çevresinde tepe yapan ve aşırı hızlı (>150 BPM)
///   tempolarda taban koruması olmadan düşen sınırlı bir eğridir.
/// - Parlaklık spektral netlik (`1 - düzlük`) ile çarpılarak modüle edilir; gürültülü veya
///   sert distorsiyonlu tizler yapay pozitiflik üretmez.
/// - Bir DSP motoru gerçek insan duygusunu kesin olarak ölçemez; bu skor göreli bir göstergedir.
pub fn compute_valence(
    s_mag_norm: &Array2<f64>,
    freqs: &[f64],
    chroma: &Array2<f64>,
    tempo: &TempoAnalysis,
) -> f64 {
    let mean_chroma_arr = chroma.mean_axis(Axis(1)).unwrap_or_default();
    let mut mean_chroma = [0.0; 12];
    for i in 0..12 {
        if i < mean_chroma_arr.len() {
            mean_chroma[i] = mean_chroma_arr[i];
        }
    }

    let chroma_sum: f64 = mean_chroma.iter().sum();

    // 1. Krumhansl-Schmuckler mod skoru + korelasyon güveni
    let mode_score = if chroma_sum > 1e-9 {
        let mut best_maj = f64::NEG_INFINITY;
        let mut best_min = f64::NEG_INFINITY;
        for shift in 0..12 {
            let maj_r = pearson_corr(&mean_chroma, &rotated_profile(&KRUMHANSL_MAJOR, shift));
            let min_r = pearson_corr(&mean_chroma, &rotated_profile(&KRUMHANSL_MINOR, shift));
            if maj_r > best_maj {
                best_maj = maj_r;
            }
            if min_r > best_min {
                best_min = min_r;
            }
        }
        let confidence = best_maj.max(best_min).clamp(0.0, 1.0);
        let raw_mode = sigmoid(best_maj - best_min, 7.5, 0.0);
        0.5 + confidence * (raw_mode - 0.5)
    } else {
        0.5
    };

    // 2. Tonal netlik ile modüle edilmiş spektral parlaklık (gürültü tabanı yok)
    let centroids = spectral_centroid(s_mag_norm, freqs);
    let raw_bright = minmax_norm(centroids.mean().unwrap_or(500.0), 500.0, 3500.0);
    let mean_flat = spectral_flatness(s_mag_norm).mean().unwrap_or(0.5);
    let tonal_clarity = 1.0 - minmax_norm(mean_flat, 0.05, 0.55);
    let tonal_brightness = raw_bright * tonal_clarity;

    // 3. Çerçeve bazlı armonik konsonans (gerilim/konsonans dengesi)
    let consonance = compute_frame_consonance(chroma);

    // 4. Doğrusal olmayan tempo eğrisi (yüksek tempolarda yapay taban olmadan)
    let cand_bpm = if tempo.bpm > 0.0 {
        tempo.bpm
    } else {
        tempo.raw_bpm_candidate
    };
    let tempo_w = if tempo.is_reliable && cand_bpm > 0.0 {
        1.0
    } else if cand_bpm > 0.0 {
        tempo.bpm_confidence.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let raw_score = if tempo_w > 1e-6 {
        let mut tempo_val = (-0.5 * ((cand_bpm - 120.0) / 45.0).powi(2)).exp();
        if cand_bpm < 120.0 {
            tempo_val *= 0.85 + 0.15 * minmax_norm(cand_bpm, 60.0, 120.0);
        }
        let rhythmic_stability =
            (0.60 * tempo.pulse_clarity + 0.40 * tempo.beat_regularity).clamp(0.0, 1.0);

        let w_t = 0.15 * tempo_w;
        let w_r = 0.10 * tempo_w;
        let rem = 1.0 - w_t - w_r;
        let base_tone = (0.30 * mode_score + 0.25 * consonance + 0.20 * tonal_brightness) / 0.75;
        rem * base_tone + w_t * tempo_val + w_r * rhythmic_stability
    } else {
        0.38 * mode_score + 0.37 * consonance + 0.25 * tonal_brightness
    };

    sigmoid(raw_score, 4.8, 0.50).clamp(0.0, 1.0)
}

/// Ortak `SpectralSummaries` çıktısını kullanarak tekrarlı `spectral_centroid` ve
/// `spectral_flatness` taraması yapmadan `(valence, key_correlation_strength)` döndürür.
pub fn compute_valence_with_summaries(
    chroma: &Array2<f64>,
    tempo: &TempoAnalysis,
    summaries: &SpectralSummaries,
) -> (f64, f64) {
    let mean_chroma_arr = chroma.mean_axis(Axis(1)).unwrap_or_default();
    let mut mean_chroma = [0.0; 12];
    for i in 0..12 {
        if i < mean_chroma_arr.len() {
            mean_chroma[i] = mean_chroma_arr[i];
        }
    }

    let chroma_sum: f64 = mean_chroma.iter().sum();

    let (mode_score, key_corr_strength) = if chroma_sum > 1e-9 {
        let mut best_maj = f64::NEG_INFINITY;
        let mut best_min = f64::NEG_INFINITY;
        for shift in 0..12 {
            let maj_r = pearson_corr(&mean_chroma, &rotated_profile(&KRUMHANSL_MAJOR, shift));
            let min_r = pearson_corr(&mean_chroma, &rotated_profile(&KRUMHANSL_MINOR, shift));
            if maj_r > best_maj {
                best_maj = maj_r;
            }
            if min_r > best_min {
                best_min = min_r;
            }
        }
        let confidence = best_maj.max(best_min).clamp(0.0, 1.0);
        let raw_mode = sigmoid(best_maj - best_min, 7.5, 0.0);
        (0.5 + confidence * (raw_mode - 0.5), confidence)
    } else {
        (0.5, 0.0)
    };

    let raw_bright = minmax_norm(summaries.mean_centroid, 500.0, 3500.0);
    let tonal_clarity = 1.0 - minmax_norm(summaries.mean_flatness, 0.05, 0.55);
    let tonal_brightness = raw_bright * tonal_clarity;

    let consonance = compute_frame_consonance(chroma);

    let mode_weight_scale = (key_corr_strength / 0.30).clamp(0.25, 1.0);
    let cand_bpm = if tempo.bpm > 0.0 {
        tempo.bpm
    } else {
        tempo.raw_bpm_candidate
    };
    let tempo_w = if tempo.is_reliable && cand_bpm > 0.0 {
        1.0
    } else if cand_bpm > 0.0 {
        tempo.bpm_confidence.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let w_t = 0.15 * tempo_w;
    let w_r = 0.10 * tempo_w;
    let rem = 1.0 - w_t - w_r;
    let w_mode = 0.40 * mode_weight_scale;
    let extra = 0.40 - w_mode;
    let w_cons = 0.33 + 0.55 * extra;
    let w_bright = 0.27 + 0.45 * extra;
    let base_tone = w_mode * mode_score + w_cons * consonance + w_bright * tonal_brightness;

    let raw_score = if tempo_w > 1e-6 {
        let mut tempo_val = (-0.5 * ((cand_bpm - 120.0) / 45.0).powi(2)).exp();
        if cand_bpm < 120.0 {
            tempo_val *= 0.85 + 0.15 * minmax_norm(cand_bpm, 60.0, 120.0);
        }
        let rhythmic_stability =
            (0.60 * tempo.pulse_clarity + 0.40 * tempo.beat_regularity).clamp(0.0, 1.0);
        rem * base_tone + w_t * tempo_val + w_r * rhythmic_stability
    } else {
        base_tone
    };

    (
        sigmoid(raw_score, 4.8, 0.50).clamp(0.0, 1.0),
        key_corr_strength,
    )
}
