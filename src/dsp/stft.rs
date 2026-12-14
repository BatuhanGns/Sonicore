use std::f64::consts::PI;

use ndarray::{Array1, Array2, ShapeBuilder};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};

/// Hann penceresi (NumPy `np.hanning(n_fft)` ile özdeş).
pub fn hann_window(n_fft: usize) -> Vec<f64> {
    if n_fft <= 1 {
        return vec![1.0; n_fft];
    }
    (0..n_fft)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (n_fft - 1) as f64).cos())
        .collect()
}

/// STFT genlik spektrogramı (n_freqs, n_frames) ve frekans ekseni (Hz) döndürür.
/// Rayon ile çerçeveler paralel hesaplanır; `collect()` sırası deterministiktir.
pub fn compute_stft_mag(
    y: &[f64],
    sr: u32,
    n_fft: usize,
    hop_length: usize,
) -> (Array2<f64>, Vec<f64>) {
    let mut padded;
    let signal: &[f64] = if y.len() < n_fft {
        padded = vec![0.0; n_fft];
        padded[..y.len()].copy_from_slice(y);
        &padded
    } else {
        y
    };

    let n_frames = 1 + (signal.len() - n_fft) / hop_length;
    let n_freqs = n_fft / 2 + 1;
    let window = hann_window(n_fft);

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n_fft);

    let mut flat = vec![0.0_f64; n_frames * n_freqs];
    flat.par_chunks_mut(n_freqs).enumerate().for_each_init(
        || {
            (
                vec![Complex::new(0.0, 0.0); n_fft],
                vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()],
            )
        },
        |(buf, scratch), (frame_idx, out_col)| {
            let start = frame_idx * hop_length;
            for i in 0..n_fft {
                buf[i] = Complex::new(signal[start + i] * window[i], 0.0);
            }
            fft.process_with_scratch(buf, scratch);
            for (dst, c) in out_col.iter_mut().zip(&buf[..n_freqs]) {
                *dst = c.norm();
            }
        },
    );

    let s_mag = Array2::from_shape_vec((n_freqs, n_frames).f(), flat)
        .expect("STFT şekli ve düz tampon boyutu uyumlu");

    let freqs: Vec<f64> = (0..n_freqs)
        .map(|k| k as f64 * sr as f64 / n_fft as f64)
        .collect();

    (s_mag, freqs)
}

/// Çerçeve bazlı Karekök Ortalama Kare (RMS) enerjisi.
/// `y.len() < frame_length` olan kısa sinyallerde sıfır dolgusu seyreltmesi yapmadan gerçek RMS'i hesaplar.
pub fn compute_rms(y: &[f64], frame_length: usize, hop_length: usize) -> Vec<f64> {
    if y.is_empty() {
        return vec![0.0];
    }
    if y.len() < frame_length {
        let mean_sq = y.iter().map(|&v| v * v).sum::<f64>() / y.len() as f64;
        return vec![(mean_sq + 1e-12).sqrt()];
    }

    let n_frames = 1 + (y.len() - frame_length) / hop_length;
    (0..n_frames)
        .into_par_iter()
        .map(|t| {
            let start = t * hop_length;
            let mean_sq = y[start..start + frame_length]
                .iter()
                .map(|&v| v * v)
                .sum::<f64>()
                / frame_length as f64;
            (mean_sq + 1e-12).sqrt()
        })
        .collect()
}

/// Spektral ağırlık merkezi (Hz) — her çerçeve için.
pub fn spectral_centroid(s_mag: &Array2<f64>, freqs: &[f64]) -> Array1<f64> {
    let (n_freqs, n_frames) = s_mag.dim();
    let mut centroids = Array1::<f64>::zeros(n_frames);
    for t in 0..n_frames {
        let mut weighted_sum = 0.0;
        let mut mag_sum = 1e-12;
        for k in 0..n_freqs {
            let m = s_mag[[k, t]];
            weighted_sum += freqs[k] * m;
            mag_sum += m;
        }
        centroids[t] = weighted_sum / mag_sum;
    }
    centroids
}

/// Spektral düzlük (Wiener entropisi) [0.0, 1.0].
pub fn spectral_flatness(s_mag: &Array2<f64>) -> Array1<f64> {
    let (n_freqs, n_frames) = s_mag.dim();
    let mut flatness = Array1::<f64>::zeros(n_frames);
    let inv_n = 1.0 / n_freqs as f64;

    for t in 0..n_frames {
        let mut log_sum = 0.0;
        let mut power_sum = 0.0;
        for k in 0..n_freqs {
            let p = s_mag[[k, t]] * s_mag[[k, t]] + 1e-12;
            log_sum += p.ln();
            power_sum += p;
        }
        if power_sum < 1e-9 {
            flatness[t] = 0.0;
        } else {
            let geo_mean = (log_sum * inv_n).exp();
            let arith_mean = power_sum * inv_n + 1e-12;
            flatness[t] = (geo_mean / arith_mean).clamp(0.0, 1.0);
        }
    }
    flatness
}

/// Tek PCM taramasında çerçeve RMS vektörünü, küresel RMS'i ve kırpma oranını (`|y| >= 0.999`) döndürür.
pub fn compute_rms_and_global(
    y: &[f64],
    frame_length: usize,
    hop_length: usize,
) -> (Vec<f64>, f64, f64) {
    if y.is_empty() {
        return (vec![0.0], 0.0, 0.0);
    }

    if y.len() < frame_length || frame_length == 0 || hop_length == 0 {
        let mut sum_sq = 0.0_f64;
        let mut clip_cnt = 0usize;
        for &v in y {
            sum_sq += v * v;
            if v.abs() >= 0.999 {
                clip_cnt += 1;
            }
        }
        let rms_global = (sum_sq / y.len() as f64).sqrt();
        let clip_ratio = clip_cnt as f64 / y.len() as f64;
        return (
            vec![(sum_sq / y.len() as f64 + 1e-12).sqrt()],
            rms_global,
            clip_ratio,
        );
    }

    // `frame_length` `hop_length`'in tam katıysa (ör. 2048 = 4 * 512) ayrık blok kısmi toplamlarıyla
    // tek DRAM geçişinde hem tam küresel RMS hem de örtüşen çerçeve RMS'i hesaplanır.
    if frame_length % hop_length == 0 {
        let ratio = frame_length / hop_length;
        let block_stats: Vec<(f64, usize)> = y
            .par_chunks(hop_length)
            .map(|chunk| {
                let mut s = 0.0_f64;
                let mut c = 0usize;
                for &v in chunk {
                    s += v * v;
                    if v.abs() >= 0.999 {
                        c += 1;
                    }
                }
                (s, c)
            })
            .collect();

        let mut total_sq = 0.0_f64;
        let mut total_clip = 0usize;
        for &(s, c) in &block_stats {
            total_sq += s;
            total_clip += c;
        }
        let rms_global = (total_sq / y.len() as f64).sqrt();
        let clip_ratio = total_clip as f64 / y.len() as f64;

        let n_frames = 1 + (y.len() - frame_length) / hop_length;
        let mut rms = Vec::with_capacity(n_frames);
        let mut win_sq: f64 = block_stats[..ratio].iter().map(|&(s, _)| s).sum();
        rms.push((win_sq / frame_length as f64 + 1e-12).sqrt());
        for t in 1..n_frames {
            win_sq += block_stats[t + ratio - 1].0 - block_stats[t - 1].0;
            rms.push((win_sq.max(0.0) / frame_length as f64 + 1e-12).sqrt());
        }
        return (rms, rms_global, clip_ratio);
    }

    let (sum_sq, clip_cnt) = y
        .par_chunks(4096)
        .map(|chunk| {
            let mut s = 0.0_f64;
            let mut c = 0usize;
            for &v in chunk {
                s += v * v;
                if v.abs() >= 0.999 {
                    c += 1;
                }
            }
            (s, c)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let rms_global = (sum_sq / y.len() as f64).sqrt();
    let clip_ratio = clip_cnt as f64 / y.len() as f64;
    let rms = compute_rms(y, frame_length, hop_length);
    (rms, rms_global, clip_ratio)
}

/// Normalize edilmiş spektrogram üzerinde tek geçişte hesaplanan ortak özet metrikler.
pub struct SpectralSummaries {
    pub mean_centroid: f64,
    pub mean_flatness: f64,
    pub total_power: f64,
    pub hf_power: f64,
}

/// `energy`, `danceability` ve `valence` tarafından ortak kullanılan spektral özetleri
/// sütun-bazlı tek geçişte (vektör tahsisi olmadan) hesaplar.
pub fn compute_spectral_summaries(s_mag_norm: &Array2<f64>, freqs: &[f64]) -> SpectralSummaries {
    let (n_freqs, n_frames) = s_mag_norm.dim();
    if n_freqs == 0 || n_frames == 0 {
        return SpectralSummaries {
            mean_centroid: 0.0,
            mean_flatness: 0.0,
            total_power: 0.0,
            hf_power: 0.0,
        };
    }

    let inv_n = 1.0 / n_freqs as f64;
    let is_hf: Vec<bool> = freqs.iter().map(|&f| f > 3000.0).collect();

    let (centroid_sum, flatness_sum, total_power, hf_power) = (0..n_frames)
        .into_par_iter()
        .map(|t| {
            let mut weighted_sum = 0.0_f64;
            let mut mag_sum = 1e-12_f64;
            let mut log_sum = 0.0_f64;
            let mut power_sum_flat = 0.0_f64;
            let mut col_total_pow = 0.0_f64;
            let mut col_hf_pow = 0.0_f64;

            for k in 0..n_freqs {
                let m = s_mag_norm[[k, t]];
                weighted_sum += freqs[k] * m;
                mag_sum += m;

                let m2 = m * m;
                col_total_pow += m2;
                if is_hf[k] {
                    col_hf_pow += m2;
                }

                let p = m2 + 1e-12;
                log_sum += p.ln();
                power_sum_flat += p;
            }

            let c_t = weighted_sum / mag_sum;
            let f_t = if power_sum_flat < 1e-9 {
                0.0
            } else {
                let geo_mean = (log_sum * inv_n).exp();
                let arith_mean = power_sum_flat * inv_n + 1e-12;
                (geo_mean / arith_mean).clamp(0.0, 1.0)
            };

            (c_t, f_t, col_total_pow, col_hf_pow)
        })
        .reduce(
            || (0.0, 0.0, 0.0, 0.0),
            |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3),
        );

    SpectralSummaries {
        mean_centroid: centroid_sum / n_frames as f64,
        mean_flatness: flatness_sum / n_frames as f64,
        total_power,
        hf_power,
    }
}
