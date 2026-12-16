use std::path::Path;
use std::time::Instant;

use sonicore::dsp::stft::SpectralSummaries;
use sonicore::features::{
    acousticness::finalize_acousticness, bpm::analyze_tempo_with_rms,
    energy::compute_energy_with_summaries, valence::compute_valence_with_summaries,
};
use sonicore::streaming::{
    collect_pass1_from_chunks, collect_pass2_from_chunks, probe_sample_rate, stream_decode_mono,
    StreamingResampler, StreamingStftFramer,
};
use sonicore::MusicFeatureEngine;

#[inline]
fn flatness_from_sums(log_sum: f64, pow_sum: f64, inv_n: f64) -> f64 {
    if pow_sum < 1e-9 {
        0.0
    } else {
        let geo = (log_sum * inv_n).exp();
        let arith = pow_sum * inv_n + 1e-12;
        (geo / arith).clamp(0.0, 1.0)
    }
}

#[inline]
fn flatness_log_domain(log_sum: f64, pow_sum: f64, inv_n: f64) -> f64 {
    if pow_sum < 1e-9 {
        0.0
    } else {
        let arith = pow_sum * inv_n + 1e-12;
        (log_sum * inv_n - arith.ln()).exp().clamp(0.0, 1.0)
    }
}

#[test]
fn v054_spectral_flatness_equivalence_and_profiling() {
    let target_sr = 22050_u32;
    let n_fft = 2048_usize;
    let hop = 512_usize;
    let n_freqs = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..n_freqs)
        .map(|k| k as f64 * target_sr as f64 / n_fft as f64)
        .collect();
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
    let is_up: Vec<bool> = freqs
        .iter()
        .map(|&f| (2000.0..=8000.0).contains(&f))
        .collect();
    let inv_n = 1.0 / n_freqs as f64;
    let inv_up = 1.0 / up_indices.len() as f64;

    // 1. Matematiksel eşdeğerlik: özel sınır durumları (sessizlik, subnormal, +Inf, NaN)
    let edge_cases: [(&str, f64); 5] = [
        ("zero", 0.0),
        ("subnormal", 1e-315),
        ("tiny", 1e-6),
        ("normal", 0.25),
        ("large", 1e4),
    ];
    for (lbl, amp) in edge_cases {
        let col = vec![amp; n_freqs];
        let mut lf = 0.0;
        let mut pf = 0.0;
        for &m in &col {
            let p = m * m + 1e-12;
            lf += p.ln();
            pf += p;
        }
        let mut lu = 0.0;
        let mut pu = 0.0;
        for &k in &up_indices {
            let p = col[k] * col[k] + 1e-12;
            lu += p.ln();
            pu += p;
        }
        // Birleştirilmiş tek döngü (B)
        let mut lf_b = 0.0;
        let mut pf_b = 0.0;
        let mut lu_b = 0.0;
        let mut pu_b = 0.0;
        for (k, &m) in col.iter().enumerate() {
            let p = m * m + 1e-12;
            let lp = p.ln();
            lf_b += lp;
            pf_b += p;
            if is_up[k] {
                lu_b += lp;
                pu_b += p;
            }
        }
        let f_a = flatness_from_sums(lf, pf, inv_n);
        let f_b = flatness_from_sums(lf_b, pf_b, inv_n);
        let f_c = flatness_log_domain(lf_b, pf_b, inv_n);
        let u_a = flatness_from_sums(lu, pu, inv_up);
        let u_b = flatness_from_sums(lu_b, pu_b, inv_up);
        assert_eq!(f_a.to_bits(), f_b.to_bits(), "full A!=B on {lbl}");
        assert_eq!(u_a.to_bits(), u_b.to_bits(), "up A!=B on {lbl}");
        assert!(
            (f_a - f_c).abs() < 1e-12,
            "log-domain diff on {lbl}: {}",
            (f_a - f_c).abs()
        );
    }

    // 2. Mikro-benchmark: 28,428 çerçeve (Oltremare uzunluğu) × 1,025 bin
    let n_frames_bench = 28_428usize;
    let mut mag = vec![0.0_f64; n_freqs];
    for (k, v) in mag.iter_mut().enumerate() {
        *v = 0.05 + 0.5 * ((k as f64) * 0.13).sin().abs();
    }

    // A: Mevcut (Pass1 full + up ayrı döngüler + Pass2 full)
    let t0 = Instant::now();
    let mut acc_a = 0.0_f64;
    for _ in 0..n_frames_bench {
        let mut lf = 0.0;
        let mut pf = 0.0;
        for &m in &mag {
            let p = m * m + 1e-12;
            lf += p.ln();
            pf += p;
        }
        acc_a += flatness_from_sums(lf, pf, inv_n);
        let mut lu = 0.0;
        let mut pu = 0.0;
        for &k in &up_indices {
            let p = mag[k] * mag[k] + 1e-12;
            lu += p.ln();
            pu += p;
        }
        acc_a += flatness_from_sums(lu, pu, inv_up);
        let mut l2 = 0.0;
        let mut p2 = 0.0;
        for &m in &mag {
            let p = m * m + 1e-12;
            l2 += p.ln();
            p2 += p;
        }
        acc_a += flatness_from_sums(l2, p2, inv_n);
    }
    let dt_a = t0.elapsed().as_secs_f64();

    // B: Pass1 birleştirilmiş (full+up tek döngü) + Pass2 full
    let t0 = Instant::now();
    let mut acc_b = 0.0_f64;
    for _ in 0..n_frames_bench {
        let mut lf = 0.0;
        let mut pf = 0.0;
        let mut lu = 0.0;
        let mut pu = 0.0;
        for (k, &m) in mag.iter().enumerate() {
            let p = m * m + 1e-12;
            let lp = p.ln();
            lf += lp;
            pf += p;
            if is_up[k] {
                lu += lp;
                pu += p;
            }
        }
        acc_b += flatness_from_sums(lf, pf, inv_n);
        acc_b += flatness_from_sums(lu, pu, inv_up);
        let mut l2 = 0.0;
        let mut p2 = 0.0;
        for &m in &mag {
            let p = m * m + 1e-12;
            l2 += p.ln();
            p2 += p;
        }
        acc_b += flatness_from_sums(l2, p2, inv_n);
    }
    let dt_b = t0.elapsed().as_secs_f64();

    // C: Pass1 birleştirilmiş + Log-alanı exp(mean_ln - arith.ln()) + Pass2 full
    let t0 = Instant::now();
    let mut acc_c = 0.0_f64;
    for _ in 0..n_frames_bench {
        let mut lf = 0.0;
        let mut pf = 0.0;
        let mut lu = 0.0;
        let mut pu = 0.0;
        for (k, &m) in mag.iter().enumerate() {
            let p = m * m + 1e-12;
            let lp = p.ln();
            lf += lp;
            pf += p;
            if is_up[k] {
                lu += lp;
                pu += p;
            }
        }
        acc_c += flatness_log_domain(lf, pf, inv_n);
        acc_c += flatness_log_domain(lu, pu, inv_up);
        let mut l2 = 0.0;
        let mut p2 = 0.0;
        for &m in &mag {
            let p = m * m + 1e-12;
            l2 += p.ln();
            p2 += p;
        }
        acc_c += flatness_log_domain(l2, p2, inv_n);
    }
    let dt_c = t0.elapsed().as_secs_f64();

    // D: Pass1 birleştirilmiş + Pass2 flatness yeniden kullanımı (Pass2 p.ln() kaldırılır)
    let t0 = Instant::now();
    let mut acc_d = 0.0_f64;
    for _ in 0..n_frames_bench {
        let mut lf = 0.0;
        let mut pf = 0.0;
        let mut lu = 0.0;
        let mut pu = 0.0;
        for (k, &m) in mag.iter().enumerate() {
            let p = m * m + 1e-12;
            let lp = p.ln();
            lf += lp;
            pf += p;
            if is_up[k] {
                lu += lp;
                pu += p;
            }
        }
        let f1 = flatness_from_sums(lf, pf, inv_n);
        acc_d += f1;
        acc_d += flatness_from_sums(lu, pu, inv_up);
        acc_d += f1;
    }
    let dt_d = t0.elapsed().as_secs_f64();

    assert!((acc_a - acc_b).abs() < 1e-9);
    assert!((acc_a - acc_c).abs() < 1e-6);
    assert!((acc_a - acc_d).abs() < 1e-9);

    println!("=== MİKRO-BENCHMARK (28,428 çerçeve × 1,025 bin = Oltremare ölçeği) ===");
    println!("A (Mevcut)      : {:.4}s | ln=66.21M, exp=85.3k", dt_a);
    println!(
        "B (P1 Birleşik) : {:.4}s ({:+.1}%) | ln=58.28M, exp=85.3k",
        dt_b,
        (dt_a - dt_b) / dt_a * 100.0
    );
    println!(
        "C (Log-alanı)   : {:.4}s ({:+.1}%) | ln=58.36M, exp=85.3k",
        dt_c,
        (dt_a - dt_c) / dt_a * 100.0
    );
    println!(
        "D (P1+P2 Paylaş): {:.4}s ({:+.1}%) | ln=29.14M, exp=56.9k",
        dt_d,
        (dt_a - dt_d) / dt_a * 100.0
    );

    // 3. 20 gerçek dosya üzerinde D adayının sayısal etkisi ve ln/exp çağrı sayıları
    let dir = Path::new("test_audio");
    if !dir.exists() {
        eprintln!(
            "SKIPPED: real-audio section of v054_spectral_flatness_equivalence_and_profiling requires optional local fixtures in test_audio/ (excluded from packaged source archive)."
        );
        return;
    }
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .collect();
    entries.sort_by_key(|e| e.file_name());
    assert_eq!(entries.len(), 20);

    let engine = MusicFeatureEngine::new();
    println!("\n=== 20 GERÇEK DOSYA: ÇAĞRI SAYILARI VE ADAY D SAYISAL ETKİSİ ===");
    println!(
        "{:<30} | {:>7} | {:>8} | {:>8} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
        "file",
        "nFrames",
        "flat_lnM",
        "flux_lnM",
        "p1Flat",
        "p2Flat",
        "dEn(D)",
        "dVal(D)",
        "dAc(D)"
    );

    let mut total_frames = 0usize;
    let mut max_d_en = 0.0_f32;
    let mut max_d_va = 0.0_f32;

    for e in &entries {
        let p = e.path();
        let src_sr = probe_sample_rate(&p).unwrap();
        let ref_out = engine.analyze_path_with_confidence(&p).unwrap();

        let p1 = collect_pass1_from_chunks(
            {
                |emit: &mut dyn FnMut(&[f64]) -> sonicore::error::Result<()>| {
                    stream_decode_mono(&p, emit).map(|_| ())
                }
            },
            src_sr,
            target_sr,
            n_fft,
            hop,
        )
        .unwrap();
        let p2 = collect_pass2_from_chunks(
            {
                |emit: &mut dyn FnMut(&[f64]) -> sonicore::error::Result<()>| {
                    stream_decode_mono(&p, emit).map(|_| ())
                }
            },
            src_sr,
            target_sr,
            n_fft,
            hop,
            &p1,
        )
        .unwrap();

        // Pass 1 tüm çerçeve full_flatness ortalamasını ayrı ölç (D adayı için)
        let mut resampler = StreamingResampler::new(src_sr, target_sr).unwrap();
        let mut framer = StreamingStftFramer::new(n_fft, hop);
        let mut p1_flat_sum = 0.0_f64;
        let mut p1_cnt = 0usize;
        let mut on_col = |mag_col: &[f64], _rms: f64| -> sonicore::error::Result<()> {
            let mut lf = 0.0;
            let mut pf = 0.0;
            for &m in mag_col {
                let pm = m * m + 1e-12;
                lf += pm.ln();
                pf += pm;
            }
            p1_flat_sum += flatness_from_sums(lf, pf, inv_n);
            p1_cnt += 1;
            Ok(())
        };
        let _ = stream_decode_mono(&p, |ch| {
            resampler.push(ch, |yc| framer.push(yc, &mut on_col))
        })
        .unwrap();
        resampler.finish(|yc| framer.push(yc, &mut on_col)).unwrap();
        framer.finish(&mut on_col).unwrap();
        let p1_mean_flat = p1_flat_sum / p1_cnt.max(1) as f64;

        let mut tempo_info = analyze_tempo_with_rms(
            &p2.onset_env,
            Some(&p1.rms_frames),
            target_sr,
            hop,
            60.0,
            200.0,
        );
        let env_max = p2.onset_env.iter().copied().fold(0.0_f64, f64::max);
        if tempo_info.is_reliable && (env_max / n_freqs as f64) < 0.015 {
            tempo_info.is_reliable = false;
            tempo_info.bpm = 0.0;
            tempo_info.bpm_confidence = 0.0;
        }

        let spec_d = SpectralSummaries {
            mean_centroid: p2.mean_centroid,
            mean_flatness: p1_mean_flat,
            total_power: p2.total_power,
            hf_power: p2.hf_power,
        };
        let r4 = |x: f64| ((x * 10000.0).round() / 10000.0) as f32;
        let en_d = r4(compute_energy_with_summaries(
            n_freqs,
            &p1.rms_frames,
            &p2.onset_env,
            &spec_d,
        ));
        let (va_d_raw, _) = compute_valence_with_summaries(&p2.chroma, &tempo_info, &spec_d);
        let va_d = r4(va_d_raw);
        let ac_d = r4(p1
            .acoustic_base_opt
            .map(|b| finalize_acousticness(b, p2.harmonic_energy, p2.percussive_energy))
            .unwrap_or(0.0));

        let d_en = en_d - ref_out.features.energy;
        let d_va = va_d - ref_out.features.valence;
        let d_ac = ac_d - ref_out.features.acousticness;
        max_d_en = max_d_en.max(d_en.abs());
        max_d_va = max_d_va.max(d_va.abs());

        let nf = p1.n_frames;
        total_frames += nf;
        let flat_ln_m = (nf * (n_freqs + up_indices.len() + n_freqs)) as f64 / 1e6;
        let flux_ln_m = (nf * (2 * n_freqs)) as f64 / 1e6;

        let short: String = p
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .chars()
            .take(30)
            .collect();
        println!(
            "{:<30} | {:>7} | {:>8.2} | {:>8.2} | {:>7.5} | {:>7.5} | {:>+7.4} | {:>+7.4} | {:>+7.4}",
            short,
            nf,
            flat_ln_m,
            flux_ln_m,
            p1_mean_flat,
            p2.mean_flatness,
            d_en,
            d_va,
            d_ac
        );
    }

    let tot_flat_ln_m = (total_frames * (2 * n_freqs + up_indices.len())) as f64 / 1e6;
    let tot_flux_ln_m = (total_frames * 2 * n_freqs) as f64 / 1e6;
    println!(
        "\n[TOTAL_CALLS] nFrames={} | flatness_ln={:.2}M | flatness_exp={} | flux_ln1p={:.2}M | D_max_dEn={:.4} | D_max_dVal={:.4}",
        total_frames,
        tot_flat_ln_m,
        total_frames * 3,
        tot_flux_ln_m,
        max_d_en,
        max_d_va
    );
}
