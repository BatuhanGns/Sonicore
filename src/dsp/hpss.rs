use ndarray::Array2;
use rayon::prelude::*;

/// 1B vektör üzerinde `nearest` sınır uzatmalı medyan filtre (hazır dilime yazar).
fn median_filter_1d_nearest_into(
    input: &[f64],
    kernel_size: usize,
    window: &mut Vec<f64>,
    out: &mut [f64],
) {
    let n = input.len();
    if n == 0 || kernel_size <= 1 {
        out.copy_from_slice(input);
        return;
    }
    let half = kernel_size / 2;

    for (i, dst) in out.iter_mut().enumerate().take(n) {
        window.clear();
        for offset in 0..kernel_size {
            let raw_idx = i as isize + offset as isize - half as isize;
            let clamped = raw_idx.clamp(0, (n - 1) as isize) as usize;
            window.push(input[clamped]);
        }
        window.sort_by(|a, b| a.total_cmp(b));
        *dst = window[kernel_size / 2];
    }
}

/// Fitzgerald (2010) Harmonik / Vurmalı Kaynak Ayrıştırma (HPSS).
/// `scipy.ndimage.median_filter(..., mode="nearest")` ile birebir uyumludur.
/// Satır/sütun başına tahsis yerine iki düz `Vec<f64>` ve `par_chunks_mut` kullanır.
pub fn hpss(
    s_mag: &Array2<f64>,
    kernel_harmonic: usize,
    kernel_percussive: usize,
    power: f64,
) -> (Array2<f64>, Array2<f64>) {
    let (n_freqs, n_frames) = s_mag.dim();
    if n_freqs == 0 || n_frames == 0 {
        return (
            Array2::<f64>::zeros((n_freqs, n_frames)),
            Array2::<f64>::zeros((n_freqs, n_frames)),
        );
    }

    let mut h_med = vec![0.0_f64; n_freqs * n_frames];
    h_med.par_chunks_mut(n_frames).enumerate().for_each_init(
        || {
            (
                Vec::with_capacity(n_frames),
                Vec::with_capacity(kernel_harmonic),
            )
        },
        |(row, window), (k, out_row)| {
            row.clear();
            for t in 0..n_frames {
                row.push(s_mag[[k, t]]);
            }
            median_filter_1d_nearest_into(row, kernel_harmonic, window, out_row);
        },
    );

    let mut p_med = vec![0.0_f64; n_frames * n_freqs];
    p_med.par_chunks_mut(n_freqs).enumerate().for_each_init(
        || {
            (
                Vec::with_capacity(n_freqs),
                Vec::with_capacity(kernel_percussive),
            )
        },
        |(col, window), (t, out_col)| {
            col.clear();
            for k in 0..n_freqs {
                col.push(s_mag[[k, t]]);
            }
            median_filter_1d_nearest_into(col, kernel_percussive, window, out_col);
        },
    );

    let mut s_harmonic = Array2::<f64>::zeros((n_freqs, n_frames));
    let mut s_percussive = Array2::<f64>::zeros((n_freqs, n_frames));

    for k in 0..n_freqs {
        let h_offset = k * n_frames;
        for t in 0..n_frames {
            let h_p = h_med[h_offset + t].powf(power);
            let p_p = p_med[t * n_freqs + k].powf(power);
            let denom = h_p + p_p + 1e-12;
            let mag = s_mag[[k, t]];
            s_harmonic[[k, t]] = mag * (h_p / denom);
            s_percussive[[k, t]] = mag * (p_p / denom);
        }
    }

    (s_harmonic, s_percussive)
}

/// Tam spektrogram boyutlu `s_harmonic`, `s_percussive`, `h_med` ve `p_med` matrislerini
/// tahsis etmeden HPSS akış özetlerini doğrudan hesaplar.
pub struct HpssFeatureSummaries {
    pub onset_p: Vec<f64>,
    pub harmonic_energy: f64,
    pub percussive_energy: f64,
    pub bass_perc_power: f64,
}

/// Fitzgerald (2010) HPSS matematiğini koruyarak yalnızca özellik çıkarımında gereken
/// vurmalı onset zarfını ve skaler enerji toplamlarını blok-bazlı paralel hesaplar.
pub fn hpss_feature_summaries(
    s_mag_norm: &Array2<f64>,
    freqs: &[f64],
    kernel_harmonic: usize,
    kernel_percussive: usize,
    power: f64,
    gamma: f64,
) -> HpssFeatureSummaries {
    let (n_freqs, n_frames) = s_mag_norm.dim();
    if n_freqs == 0 || n_frames == 0 {
        return HpssFeatureSummaries {
            onset_p: vec![0.0; n_frames],
            harmonic_energy: 0.0,
            percussive_energy: 0.0,
            bass_perc_power: 0.0,
        };
    }

    let half_h = kernel_harmonic / 2;
    let half_p = kernel_percussive / 2;
    let is_bass: Vec<bool> = freqs.iter().map(|&f| (20.0..=250.0).contains(&f)).collect();

    const CHUNK_FRAMES: usize = 256;
    let n_chunks = n_frames.div_ceil(CHUNK_FRAMES);

    let chunk_results: Vec<(usize, Vec<f64>, f64, f64, f64)> = (0..n_chunks)
        .into_par_iter()
        .map_init(
            || {
                (
                    Vec::with_capacity(kernel_harmonic.max(1)),
                    Vec::with_capacity(kernel_percussive.max(1)),
                    vec![0.0_f64; n_freqs],
                    vec![0.0_f64; n_freqs],
                )
            },
            |(h_win, p_win, prev_ln, curr_ln), chunk_idx| {
                let t_start = chunk_idx * CHUNK_FRAMES;
                let t_end = (t_start + CHUNK_FRAMES).min(n_frames);
                let mut local_onset = vec![0.0_f64; t_end - t_start];
                let mut e_h = 0.0_f64;
                let mut e_p = 0.0_f64;
                let mut bass_p = 0.0_f64;

                let iter_start = t_start.saturating_sub(1);
                for t in iter_start..t_end {
                    let mut flux = 0.0_f64;
                    for k in 0..n_freqs {
                        let h_val = if kernel_harmonic <= 1 {
                            s_mag_norm[[k, t]]
                        } else {
                            h_win.clear();
                            for offset in 0..kernel_harmonic {
                                let raw_t = t as isize + offset as isize - half_h as isize;
                                let ct = raw_t.clamp(0, (n_frames - 1) as isize) as usize;
                                h_win.push(s_mag_norm[[k, ct]]);
                            }
                            h_win.sort_by(|a, b| a.total_cmp(b));
                            h_win[half_h]
                        };

                        let p_val = if kernel_percussive <= 1 {
                            s_mag_norm[[k, t]]
                        } else {
                            p_win.clear();
                            for offset in 0..kernel_percussive {
                                let raw_k = k as isize + offset as isize - half_p as isize;
                                let ck = raw_k.clamp(0, (n_freqs - 1) as isize) as usize;
                                p_win.push(s_mag_norm[[ck, t]]);
                            }
                            p_win.sort_by(|a, b| a.total_cmp(b));
                            p_win[half_p]
                        };

                        let h_p = h_val.powf(power);
                        let p_p = p_val.powf(power);
                        let denom = h_p + p_p + 1e-12;
                        let mag = s_mag_norm[[k, t]];
                        let s_h = mag * (h_p / denom);
                        let s_p = mag * (p_p / denom);

                        let ln_val = (gamma * s_p).ln_1p();
                        curr_ln[k] = ln_val;

                        if t >= t_start {
                            e_h += s_h * s_h;
                            let sp2 = s_p * s_p;
                            e_p += sp2;
                            if k < is_bass.len() && is_bass[k] {
                                bass_p += sp2;
                            }
                            if t > 0 {
                                let diff = ln_val - prev_ln[k];
                                if diff > 0.0 {
                                    flux += diff;
                                }
                            }
                        }
                    }

                    if t >= t_start && t > 0 {
                        local_onset[t - t_start] = flux;
                    }
                    std::mem::swap(prev_ln, curr_ln);
                }

                (t_start, local_onset, e_h, e_p, bass_p)
            },
        )
        .collect();

    let mut onset_p = vec![0.0_f64; n_frames];
    let mut harmonic_energy = 0.0_f64;
    let mut percussive_energy = 0.0_f64;
    let mut bass_perc_power = 0.0_f64;

    for (t_start, local_onset, e_h, e_p, bass_p) in chunk_results {
        onset_p[t_start..t_start + local_onset.len()].copy_from_slice(&local_onset);
        harmonic_energy += e_h;
        percussive_energy += e_p;
        bass_perc_power += bass_p;
    }

    HpssFeatureSummaries {
        onset_p,
        harmonic_energy,
        percussive_energy,
        bass_perc_power,
    }
}
