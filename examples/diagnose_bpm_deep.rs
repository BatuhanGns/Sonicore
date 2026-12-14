use std::{
    env, fs,
    path::{Path, PathBuf},
};

use sonicore::{
    dsp::{
        hpss::hpss,
        normalization::percentile,
        onset::{compute_onset_envelope, pick_onset_peaks},
        stft::compute_stft_mag,
    },
    io::{decode_audio_file, resample_mono},
    MusicFeatureEngine,
};

fn fold_bpm(mut bpm: f64) -> f64 {
    if bpm <= 0.0 || !bpm.is_finite() {
        return 0.0;
    }
    while bpm < 60.0 {
        bpm *= 2.0;
    }
    while bpm > 200.0 {
        bpm *= 0.5;
    }
    bpm
}

fn compute_unbiased_acf(onset_env: &[f64], fps: f64) -> Option<(Vec<f64>, usize, usize, usize)> {
    let n = onset_env.len();
    if n < 16 {
        return None;
    }
    let env_max = onset_env.iter().copied().fold(0.0_f64, f64::max);
    if env_max <= 1e-9 {
        return None;
    }

    let win = (0.5 * fps).round().max(3.0) as usize;
    let half = win / 2;
    let mut env_centered = vec![0.0; n];
    for i in 0..n {
        let start = i.saturating_sub(half);
        let end = (i + win - half).min(n);
        let actual_len = (end - start).max(1) as f64;
        let local_mean: f64 = onset_env[start..end].iter().sum::<f64>() / actual_len;
        env_centered[i] = (onset_env[i] - local_mean).max(0.0);
    }
    let mean_c: f64 = env_centered.iter().sum::<f64>() / n as f64;
    for v in &mut env_centered {
        *v -= mean_c;
    }

    let var0: f64 = env_centered.iter().map(|&v| v * v).sum::<f64>() / n as f64;
    if var0 <= 1e-12 {
        return None;
    }

    let lag_min = ((60.0 * fps / 210.0).floor() as usize).max(1);
    let lag_max = ((60.0 * fps / 50.0).ceil() as usize).min(n / 2);
    if lag_max <= lag_min {
        return None;
    }

    let ext_max = (2 * lag_max).min(n - 1);
    let mut acf_ext = vec![0.0; ext_max + 1];
    for lag in 1..=ext_max {
        let count = n - lag;
        let mut dot = 0.0;
        for t in 0..count {
            dot += env_centered[t] * env_centered[t + lag];
        }
        acf_ext[lag] = (dot / count as f64) / var0;
    }

    Some((acf_ext, lag_min, lag_max, ext_max))
}

fn score_candidates(
    acf_ext: &[f64],
    lag_min: usize,
    lag_max: usize,
    ext_max: usize,
    fps: f64,
    ioi_bpm: Option<f64>,
) -> Vec<(usize, f64, f64, f64, f64)> {
    let mut out = Vec::with_capacity(lag_max - lag_min + 1);
    for lag in lag_min..=lag_max {
        let bpm_c = 60.0 * fps / lag as f64;
        let prior = if bpm_c < 70.0 {
            (-0.5 * ((70.0 - bpm_c) / 20.0).powi(2)).exp()
        } else if bpm_c > 185.0 {
            (-0.5 * ((bpm_c - 185.0) / 25.0).powi(2)).exp()
        } else {
            1.0
        };

        let base = acf_ext[lag].max(0.0);
        let half_lag = lag / 2;
        let sub_penalty = if half_lag >= lag_min {
            let hl_lo = half_lag.saturating_sub(1).max(lag_min);
            let hl_hi = (lag.div_ceil(2) + 1).min(ext_max);
            let half_acf = acf_ext[hl_lo..=hl_hi]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            if half_acf > 0.80 * base {
                0.65
            } else {
                1.0
            }
        } else {
            1.0
        };

        let ioi_bonus = match ioi_bpm {
            Some(target) if ((bpm_c / target) - 1.0).abs() < 0.08 => 1.15,
            _ => 1.0,
        };

        let score = base * prior * sub_penalty * ioi_bonus;
        out.push((lag, bpm_c, base, score, sub_penalty));
    }
    out
}

fn deep_diagnose_file(path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<unknown>");

    let engine = MusicFeatureEngine::new();
    let features = engine.analyze_path(path)?;

    let (samples, src_sr) = decode_audio_file(path)?;
    let sanitized: Vec<f64> = samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    let y = resample_mono(&sanitized, src_sr, engine.sr)?;
    let (s_mag, _) = compute_stft_mag(&y, engine.sr, engine.n_fft, engine.hop_length);
    let mean_mag = (s_mag.iter().sum::<f64>() / s_mag.len().max(1) as f64) + 1e-12;
    let s_mag_norm = s_mag.mapv(|v| v / mean_mag);
    let (_, s_percussive) = hpss(&s_mag_norm, 17, 17, 2.0);

    let onset_p = compute_onset_envelope(&s_percussive, 10.0);
    let onset_all = compute_onset_envelope(&s_mag_norm, 10.0);
    let onset_env: Vec<f64> = onset_p
        .iter()
        .zip(onset_all.iter())
        .map(|(&p, &a)| 0.7 * p + 0.3 * a)
        .collect();

    let fps = engine.sr as f64 / engine.hop_length as f64;
    let n = onset_env.len();
    let dur_sec = n as f64 / fps;

    println!("\n================================================================================");
    println!(
        "DOSYA: {} | dur={:.2}s | frames={} | final_bpm={:.2} | dance={:.3}",
        filename, dur_sec, n, features.bpm, features.danceability
    );

    let (_, peak_times) =
        pick_onset_peaks(&onset_env, engine.sr, engine.hop_length, 0.25, 0.35, 0.08);
    let ibis: Vec<f64> = if peak_times.len() >= 2 {
        peak_times.windows(2).map(|w| w[1] - w[0]).collect()
    } else {
        Vec::new()
    };

    let ioi_bpm = if ibis.len() >= 3 {
        let med_ioi = percentile(&ibis, 50.0);
        if med_ioi > 0.15 {
            Some(60.0 / med_ioi)
        } else {
            None
        }
    } else {
        None
    };

    if !ibis.is_empty() {
        let p10 = percentile(&ibis, 10.0);
        let p25 = percentile(&ibis, 25.0);
        let p50 = percentile(&ibis, 50.0);
        let p75 = percentile(&ibis, 75.0);
        let p90 = percentile(&ibis, 90.0);
        println!(
            "  [1] IBI Dağılımı ({} tepe, {} IBI): P10={:.3}s({:.1}), P25={:.3}s({:.1}), P50={:.3}s({:.1}), P75={:.3}s({:.1}), P90={:.3}s({:.1})",
            peak_times.len(),
            ibis.len(),
            p10,
            60.0 / p10.max(1e-6),
            p25,
            60.0 / p25.max(1e-6),
            p50,
            60.0 / p50.max(1e-6),
            p75,
            60.0 / p75.max(1e-6),
            p90,
            60.0 / p90.max(1e-6)
        );
    }

    if let Some((acf_ext, lag_min, lag_max, ext_max)) = compute_unbiased_acf(&onset_env, fps) {
        let mut cands = score_candidates(&acf_ext, lag_min, lag_max, ext_max, fps, ioi_bpm);
        cands.sort_by(|a, b| b.3.total_cmp(&a.3));

        // Birbirinden >= %10 uzak en iyi 5 tepe adayı
        let mut top5: Vec<(usize, f64, f64, f64, f64)> = Vec::new();
        for &c in &cands {
            let distinct = top5.iter().all(|prev| ((c.1 / prev.1) - 1.0).abs() > 0.08);
            if distinct {
                top5.push(c);
                if top5.len() == 5 {
                    break;
                }
            }
        }

        println!("  [2] En İyi 5 Küresel ACF Adayı:");
        for (rank, (lag, bpm_c, base_acf, score, sub_pen)) in top5.iter().enumerate() {
            println!(
                "      #{}: lag={:>3}, bpm={:>6.2} (kat={:>6.2}), acf={:.3}, score={:.3}, sub_pen={:.2}",
                rank + 1,
                lag,
                bpm_c,
                fold_bpm(*bpm_c),
                base_acf,
                score,
                sub_pen
            );
        }

        if let Some(&(_, best_bpm, _, _, _)) = top5.first() {
            let period = 60.0 / best_bpm;
            if !peak_times.is_empty() {
                // Faz kümelenmesi (dairesel ortalama R in [0, 1])
                let mut sum_cos = 0.0;
                let mut sum_sin = 0.0;
                for &t in &peak_times {
                    let theta = 2.0 * std::f64::consts::PI * (t / period);
                    sum_cos += theta.cos();
                    sum_sin += theta.sin();
                }
                let r_phase = ((sum_cos / peak_times.len() as f64).powi(2)
                    + (sum_sin / peak_times.len() as f64).powi(2))
                .sqrt();

                // Harmonik IBI uyumu (0.5x, 1x, 1.5x, 2x periyot içinde ±%12)
                let harm_matches = ibis
                    .iter()
                    .filter(|&&ibi| {
                        [0.5, 1.0, 1.5, 2.0]
                            .iter()
                            .any(|&m| ((ibi / (m * period)) - 1.0).abs() <= 0.12)
                    })
                    .count();
                let harm_ratio = if ibis.is_empty() {
                    0.0
                } else {
                    harm_matches as f64 / ibis.len() as f64
                };
                println!(
                    "  [3] En İyi Aday ({:.2} BPM) Tutarlılığı: faz_kümelenmesi(R)={:.3}, harmonik_IBI_uyumu={:.1}% ({}/{})",
                    best_bpm,
                    r_phase,
                    harm_ratio * 100.0,
                    harm_matches,
                    ibis.len()
                );
            }
        }
    }

    // [4] Pencereli yerel ACF kararlılığı (8.0 sn pencere, 2.0 sn kayma)
    let win_frames = (8.0 * fps).round() as usize;
    let step_frames = (2.0 * fps).round().max(1.0) as usize;
    if n >= win_frames {
        let mut local_bpms = Vec::new();
        let mut local_pulses = Vec::new();
        let mut start = 0usize;
        while start + win_frames <= n {
            let slice = &onset_env[start..start + win_frames];
            if let Some((acf_ext, lmin, lmax, emax)) = compute_unbiased_acf(slice, fps) {
                let cands = score_candidates(&acf_ext, lmin, lmax, emax, fps, None);
                if let Some(&(lag, bpm_c, base_acf, _, _)) =
                    cands.iter().max_by(|a, b| a.3.total_cmp(&b.3))
                {
                    local_bpms.push(fold_bpm(bpm_c));
                    local_pulses.push(acf_ext[lag].max(base_acf).clamp(0.0, 1.0));
                }
            }
            start += step_frames;
        }
        if !local_pulses.is_empty() {
            let med_pulse = percentile(&local_pulses, 50.0);
            let max_pulse = local_pulses.iter().copied().fold(0.0_f64, f64::max);
            let med_bpm = percentile(&local_bpms, 50.0);
            let agree_count = local_bpms
                .iter()
                .filter(|&&b| {
                    ((b / med_bpm) - 1.0).abs() <= 0.06
                        || ((b / (med_bpm * 2.0)) - 1.0).abs() <= 0.06
                        || ((b / (med_bpm * 0.5)) - 1.0).abs() <= 0.06
                })
                .count();
            println!(
                "  [4] Pencereli ACF (8s/2s, {} pencere): med_pulse={:.3}, max_pulse={:.3}, med_bpm={:.2}, uyumlu_pencere={}/{}",
                local_pulses.len(),
                med_pulse,
                max_pulse,
                med_bpm,
                agree_count,
                local_pulses.len()
            );
        }
    } else {
        println!(
            "  [4] Pencereli ACF: dosya 8.0s'den kısa ({:.2}s), tek pencere.",
            dur_sec
        );
    }

    Ok(())
}

fn collect_audio_paths(args: &[String]) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for arg in args {
        let p = PathBuf::from(arg);
        if p.is_dir() {
            if let Ok(entries) = fs::read_dir(&p) {
                for entry in entries.flatten() {
                    let ep = entry.path();
                    if let Some(ext) = ep.extension().and_then(|e| e.to_str()) {
                        let ext_l = ext.to_ascii_lowercase();
                        if matches!(ext_l.as_str(), "wav" | "mp3" | "flac") {
                            paths.push(ep);
                        }
                    }
                }
            }
        } else if p.exists() {
            paths.push(p);
        } else {
            eprintln!("Uyarı: Yol bulunamadı -> {}", p.display());
        }
    }
    paths.sort();
    paths
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!(
            "Kullanım: cargo run --release --example diagnose_bpm_deep -- <klasor_veya_ses_dosyalari...>"
        );
        std::process::exit(1);
    }
    let paths = collect_audio_paths(&args);
    if paths.is_empty() {
        eprintln!("Analiz edilecek .wav/.mp3/.flac dosyası bulunamadı.");
        std::process::exit(1);
    }
    for path in &paths {
        if let Err(e) = deep_diagnose_file(path) {
            eprintln!("HATA ({}): {}", path.display(), e);
        }
    }
    Ok(())
}
