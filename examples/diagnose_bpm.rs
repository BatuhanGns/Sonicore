use std::{
    env, fs,
    path::{Path, PathBuf},
};

use sonicore::{
    dsp::{
        chroma::compute_chroma,
        hpss::hpss,
        normalization::percentile,
        onset::{compute_onset_envelope, pick_onset_peaks},
        stft::compute_stft_mag,
    },
    features::bpm::analyze_tempo,
    io::{decode_audio_file, resample_mono},
    MusicFeatureEngine,
};

struct BpmDiagnostic {
    filename: String,
    dur_sec: f64,
    n_frames: usize,
    n_freqs: usize,
    rms_global: f64,
    env_max: f64,
    flux_density: f64,
    early_exit: Option<&'static str>,
    raw_bpm: f64,
    folded_bpm: f64,
    final_bpm: f32,
    danceability: f32,
    is_reliable_bpm_mod: bool,
    is_reliable_final: bool,
    pulse_clarity: f64,
    med_acf: f64,
    acf_prominence: f64,
    beat_regularity: f64,
    peak_count: usize,
    ioi_bpm: Option<f64>,
    non_octave_ratio: f64,
    subdivision_strength: f64,
    bar_consistency: f64,
    has_clear_peak: bool,
    has_rhythmic_support: bool,
    not_ambiguous: bool,
    engine_flux_gate_pass: bool,
}

fn diagnose_file(path: &Path) -> Result<BpmDiagnostic, Box<dyn std::error::Error>> {
    let filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("<unknown>")
        .to_string();

    let engine = MusicFeatureEngine::new();
    let final_features = engine.analyze_path(path)?;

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
    let rms_global = (y.iter().map(|&v| v * v).sum::<f64>() / y.len().max(1) as f64).sqrt();

    if rms_global < 1e-7 {
        return Ok(BpmDiagnostic {
            filename,
            dur_sec: y.len() as f64 / engine.sr as f64,
            n_frames: 0,
            n_freqs: 0,
            rms_global,
            env_max: 0.0,
            flux_density: 0.0,
            early_exit: Some("silence_gate (rms_global < 1e-7)"),
            raw_bpm: 0.0,
            folded_bpm: 0.0,
            final_bpm: final_features.bpm,
            danceability: final_features.danceability,
            is_reliable_bpm_mod: false,
            is_reliable_final: false,
            pulse_clarity: 0.0,
            med_acf: 0.0,
            acf_prominence: 0.0,
            beat_regularity: 0.0,
            peak_count: 0,
            ioi_bpm: None,
            non_octave_ratio: 1.0,
            subdivision_strength: 0.0,
            bar_consistency: 0.0,
            has_clear_peak: false,
            has_rhythmic_support: false,
            not_ambiguous: false,
            engine_flux_gate_pass: false,
        });
    }

    let (s_mag, freqs) = compute_stft_mag(&y, engine.sr, engine.n_fft, engine.hop_length);
    let mean_mag = (s_mag.iter().sum::<f64>() / s_mag.len().max(1) as f64) + 1e-12;
    let s_mag_norm = s_mag.mapv(|v| v / mean_mag);
    let (_, s_percussive) = hpss(&s_mag_norm, 17, 17, 2.0);
    let _chroma = compute_chroma(&s_mag_norm, &freqs, 65.41, 2093.0);

    let onset_p = compute_onset_envelope(&s_percussive, 10.0);
    let onset_all = compute_onset_envelope(&s_mag_norm, 10.0);
    let onset_env: Vec<f64> = onset_p
        .iter()
        .zip(onset_all.iter())
        .map(|(&p, &a)| 0.7 * p + 0.3 * a)
        .collect();

    let n_freqs = s_mag_norm.nrows().max(1);
    let n = onset_env.len();
    let fps = engine.sr as f64 / engine.hop_length as f64;
    let dur_sec = n as f64 / fps;
    let env_max = onset_env.iter().copied().fold(0.0_f64, f64::max);
    let flux_density = env_max / n_freqs as f64;
    let engine_flux_gate_pass = flux_density >= 0.015;

    let tempo_mod = analyze_tempo(&onset_env, engine.sr, engine.hop_length, 60.0, 200.0);

    if n < 16 || dur_sec < 1.5 || env_max <= 1e-9 {
        let reason = if n < 16 {
            "n_frames < 16"
        } else if dur_sec < 1.5 {
            "dur_sec < 1.5"
        } else {
            "env_max <= 1e-9"
        };
        return Ok(BpmDiagnostic {
            filename,
            dur_sec,
            n_frames: n,
            n_freqs,
            rms_global,
            env_max,
            flux_density,
            early_exit: Some(reason),
            raw_bpm: 0.0,
            folded_bpm: 0.0,
            final_bpm: final_features.bpm,
            danceability: final_features.danceability,
            is_reliable_bpm_mod: tempo_mod.is_reliable,
            is_reliable_final: final_features.bpm > 0.0,
            pulse_clarity: tempo_mod.pulse_clarity,
            med_acf: 0.0,
            acf_prominence: 0.0,
            beat_regularity: tempo_mod.beat_regularity,
            peak_count: 0,
            ioi_bpm: None,
            non_octave_ratio: 1.0,
            subdivision_strength: tempo_mod.subdivision_strength,
            bar_consistency: tempo_mod.bar_consistency,
            has_clear_peak: false,
            has_rhythmic_support: false,
            not_ambiguous: false,
            engine_flux_gate_pass,
        });
    }

    // src/features/bpm.rs ile birebir aynı iç hesaplama (salt-okunur izleme)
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
    let lag_min = ((60.0 * fps / 210.0).floor() as usize).max(1);
    let lag_max = ((60.0 * fps / 50.0).ceil() as usize).min(n / 2);

    if var0 <= 1e-12 || lag_max <= lag_min {
        let reason = if var0 <= 1e-12 {
            "var0 <= 1e-12"
        } else {
            "lag_max <= lag_min"
        };
        return Ok(BpmDiagnostic {
            filename,
            dur_sec,
            n_frames: n,
            n_freqs,
            rms_global,
            env_max,
            flux_density,
            early_exit: Some(reason),
            raw_bpm: 0.0,
            folded_bpm: 0.0,
            final_bpm: final_features.bpm,
            danceability: final_features.danceability,
            is_reliable_bpm_mod: tempo_mod.is_reliable,
            is_reliable_final: final_features.bpm > 0.0,
            pulse_clarity: tempo_mod.pulse_clarity,
            med_acf: 0.0,
            acf_prominence: 0.0,
            beat_regularity: tempo_mod.beat_regularity,
            peak_count: 0,
            ioi_bpm: None,
            non_octave_ratio: 1.0,
            subdivision_strength: tempo_mod.subdivision_strength,
            bar_consistency: tempo_mod.bar_consistency,
            has_clear_peak: false,
            has_rhythmic_support: false,
            not_ambiguous: false,
            engine_flux_gate_pass,
        });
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

    let med_acf = percentile(&acf_ext[lag_min..=lag_max], 50.0);
    let (_, peak_times) =
        pick_onset_peaks(&onset_env, engine.sr, engine.hop_length, 0.25, 0.35, 0.08);
    let ioi_bpm = if peak_times.len() >= 4 {
        let mut ibis: Vec<f64> = peak_times.windows(2).map(|w| w[1] - w[0]).collect();
        ibis.sort_by(|a, b| a.total_cmp(b));
        let med_ioi = ibis[ibis.len() / 2];
        if med_ioi > 0.15 {
            Some(60.0 / med_ioi)
        } else {
            None
        }
    } else {
        None
    };

    let n_cands = lag_max - lag_min + 1;
    let mut scores = Vec::with_capacity(n_cands);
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

        scores.push(base * prior * sub_penalty * ioi_bonus);
    }

    let mut best_idx = 0usize;
    let mut best_s = scores[0];
    for (idx, &s) in scores.iter().enumerate() {
        if s > best_s {
            best_s = s;
            best_idx = idx;
        }
    }
    let best_lag = lag_min + best_idx;

    let mut second_non_octave = 0.0_f64;
    for (idx, &s) in scores.iter().enumerate() {
        let lag = lag_min + idx;
        let ratio = lag as f64 / best_lag as f64;
        let near_fundamental = (ratio - 1.0).abs() <= 0.15;
        let near_double = (ratio - 2.0).abs() <= 0.25;
        let near_half = (ratio - 0.5).abs() <= 0.10;
        if !near_fundamental && !near_double && !near_half && s > second_non_octave {
            second_non_octave = s;
        }
    }
    let non_octave_ratio = if best_s > 1e-12 {
        second_non_octave / best_s
    } else {
        1.0
    };

    let refined_lag = if best_idx > 0 && best_idx + 1 < scores.len() {
        let y0 = scores[best_idx - 1];
        let y1 = scores[best_idx];
        let y2 = scores[best_idx + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-12 {
            best_lag as f64 + (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };

    let raw_bpm = 60.0 * fps / refined_lag;
    let mut folded_bpm = raw_bpm;
    while folded_bpm < 60.0 {
        folded_bpm *= 2.0;
    }
    while folded_bpm > 200.0 {
        folded_bpm *= 0.5;
    }

    let pulse_clarity = acf_ext[best_lag].clamp(0.0, 1.0);
    let acf_prominence = acf_ext[best_lag] - med_acf;
    let beat_regularity = tempo_mod.beat_regularity;

    let has_clear_peak = pulse_clarity >= 0.15 && acf_prominence >= 0.10;
    let has_rhythmic_support =
        pulse_clarity >= 0.25 || (peak_times.len() >= 3 && beat_regularity >= 0.30);
    let not_ambiguous = pulse_clarity >= 0.30 || non_octave_ratio < 0.95;

    Ok(BpmDiagnostic {
        filename,
        dur_sec,
        n_frames: n,
        n_freqs,
        rms_global,
        env_max,
        flux_density,
        early_exit: None,
        raw_bpm,
        folded_bpm,
        final_bpm: final_features.bpm,
        danceability: final_features.danceability,
        is_reliable_bpm_mod: tempo_mod.is_reliable,
        is_reliable_final: final_features.bpm > 0.0,
        pulse_clarity,
        med_acf,
        acf_prominence,
        beat_regularity,
        peak_count: peak_times.len(),
        ioi_bpm,
        non_octave_ratio,
        subdivision_strength: tempo_mod.subdivision_strength,
        bar_consistency: tempo_mod.bar_consistency,
        has_clear_peak,
        has_rhythmic_support,
        not_ambiguous,
        engine_flux_gate_pass,
    })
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
            "Kullanım: cargo run --release --example diagnose_bpm -- <klasor_veya_ses_dosyalari...>"
        );
        std::process::exit(1);
    }

    let paths = collect_audio_paths(&args);
    if paths.is_empty() {
        eprintln!("Analiz edilecek .wav/.mp3/.flac dosyası bulunamadı.");
        std::process::exit(1);
    }

    println!(
        "{:<28} | {:>6} | {:>6} | {:>6} | {:>5} | {:>6} | {:>6} | {:>6} | {:>5} | {:>6} | {:>7} | Başarısız Koşullar",
        "Dosya",
        "HamBPM",
        "KatBPM",
        "SonBPM",
        "Rel",
        "Pulse",
        "Prom",
        "Reg",
        "Peaks",
        "NonOct",
        "FluxDen"
    );
    println!("{}", "-".repeat(130));

    for path in &paths {
        match diagnose_file(path) {
            Ok(d) => {
                let mut fails = Vec::new();
                if let Some(reason) = d.early_exit {
                    fails.push(format!("EARLY_EXIT({reason})"));
                } else {
                    if !d.has_clear_peak {
                        if d.pulse_clarity < 0.15 {
                            fails.push(format!("pulse_clarity({:.3}<0.15)", d.pulse_clarity));
                        }
                        if d.acf_prominence < 0.10 {
                            fails.push(format!("acf_prominence({:.3}<0.10)", d.acf_prominence));
                        }
                    }
                    if !d.has_rhythmic_support {
                        fails.push(format!(
                            "rhythmic_support(pulse={:.3}<0.25, peaks={}, reg={:.3}<0.30)",
                            d.pulse_clarity, d.peak_count, d.beat_regularity
                        ));
                    }
                    if !d.not_ambiguous {
                        fails.push(format!(
                            "not_ambiguous(pulse={:.3}<0.30, non_oct={:.3}>=0.95)",
                            d.pulse_clarity, d.non_octave_ratio
                        ));
                    }
                    if d.is_reliable_bpm_mod && !d.engine_flux_gate_pass {
                        fails.push(format!("engine_flux_gate({:.4}<0.015)", d.flux_density));
                    }
                }
                let fail_str = if fails.is_empty() {
                    "OK".to_string()
                } else {
                    fails.join("; ")
                };

                println!(
                    "{:<28} | {:>6.2} | {:>6.2} | {:>6.2} | {:>5} | {:>6.3} | {:>6.3} | {:>6.3} | {:>5} | {:>6.3} | {:>7.4} | {}",
                    d.filename,
                    d.raw_bpm,
                    d.folded_bpm,
                    d.final_bpm,
                    if d.is_reliable_final { "true" } else { "false" },
                    d.pulse_clarity,
                    d.acf_prominence,
                    d.beat_regularity,
                    d.peak_count,
                    d.non_octave_ratio,
                    d.flux_density,
                    fail_str
                );

                if !d.is_reliable_final {
                    println!(
                        "   -> DETAY [{}]: dur={:.2}s, frames={}, freqs={}, rms={:.4}, env_max={:.2}, med_acf={:.3}, ioi_bpm={:?}, subdiv={:.3}, bar={:.3}, dance={:.3}",
                        d.filename,
                        d.dur_sec,
                        d.n_frames,
                        d.n_freqs,
                        d.rms_global,
                        d.env_max,
                        d.med_acf,
                        d.ioi_bpm.map(|v| (v * 100.0).round() / 100.0),
                        d.subdivision_strength,
                        d.bar_consistency,
                        d.danceability
                    );
                }
            }
            Err(e) => {
                eprintln!("HATA ({}): {}", path.display(), e);
            }
        }
    }

    Ok(())
}
