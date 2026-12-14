#[path = "synthetic.rs"]
mod synthetic;

use approx::assert_abs_diff_eq;
use sonicore::{
    dsp::{normalization::percentile_in_place, onset::pick_onset_peaks, stft::compute_rms},
    features::bpm::analyze_tempo,
    io::resample_mono,
    MusicFeatureEngine,
};
use std::f64::consts::PI;

#[test]
fn test_resampling_reference_sine_impulses_and_ratios() {
    let sr_in = 44100;
    let sr_out = 22050;
    let n_in = 44100;
    let freq = 440.0;
    let sine: Vec<f64> = (0..n_in)
        .map(|i| (2.0 * PI * freq * i as f64 / sr_in as f64).sin())
        .collect();
    let resampled = resample_mono(&sine, sr_in, sr_out).unwrap();
    let expected_len = (n_in as f64 * sr_out as f64 / sr_in as f64).round() as usize;
    assert_eq!(resampled.len(), expected_len);

    let mse: f64 = (100..(expected_len - 100))
        .map(|i| {
            let ref_v = (2.0 * PI * freq * i as f64 / sr_out as f64).sin();
            (resampled[i] - ref_v).powi(2)
        })
        .sum::<f64>()
        / (expected_len - 200) as f64;
    assert!(mse.sqrt() < 0.05, "sine rmse={}", mse.sqrt());

    let head_rms: f64 = (resampled[..100].iter().map(|v| v * v).sum::<f64>() / 100.0).sqrt();
    let tail_rms: f64 = (resampled[resampled.len() - 100..]
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        / 100.0)
        .sqrt();
    assert!(head_rms > 0.3, "head_rms={head_rms}");
    assert!(tail_rms > 0.3, "tail_rms={tail_rms}");

    for &imp_pos in &[100usize, 1000, 3900] {
        let mut impulse = vec![0.0_f64; 4096];
        impulse[imp_pos] = 1.0;
        let imp_out = resample_mono(&impulse, sr_in, sr_out).unwrap();
        let (peak_idx, _) = imp_out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let expected_peak = (imp_pos as f64 * sr_out as f64 / sr_in as f64).round() as isize;
        assert!(
            (peak_idx as isize - expected_peak).abs() <= 2,
            "imp_pos={imp_pos}, peak_idx={peak_idx}, expected={expected_peak}"
        );
    }

    for &short_len in &[1usize, 10, 300] {
        let short_in: Vec<f64> = (0..short_len)
            .map(|i| (2.0 * PI * 440.0 * i as f64 / sr_in as f64).sin())
            .collect();
        let short_out = resample_mono(&short_in, sr_in, sr_out).unwrap();
        let exp = (short_len as f64 * sr_out as f64 / sr_in as f64)
            .round()
            .max(1.0) as usize;
        assert_eq!(short_out.len(), exp);
        assert!(short_out.iter().all(|v| v.is_finite()));
    }

    for &(in_sr, out_sr, len, imp) in &[
        (48000u32, 22050u32, 4800usize, 2400usize),
        (22050, 44100, 2205, 1000),
        (44100, 48000, 4410, 2000),
    ] {
        let mut sig = vec![0.0_f64; len];
        sig[imp] = 1.0;
        let out = resample_mono(&sig, in_sr, out_sr).unwrap();
        let exp_len = (len as f64 * out_sr as f64 / in_sr as f64).round() as usize;
        assert_eq!(out.len(), exp_len);
        let (p, _) = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let exp_p = (imp as f64 * out_sr as f64 / in_sr as f64).round() as isize;
        assert!((p as isize - exp_p).abs() <= 2, "p={p}, exp={exp_p}");
    }
}

#[test]
fn test_bpm_local_mean_boundary_conditions() {
    let const_env = vec![1.0_f64; 300];
    let (peaks, _) = pick_onset_peaks(&const_env, 22050, 512, 0.25, 0.35, 0.08);
    assert!(peaks.is_empty(), "constant env produced peaks: {peaks:?}");
    let t_const = analyze_tempo(&const_env, 22050, 512, 60.0, 200.0);
    assert!(!t_const.is_reliable);
    assert_eq!(t_const.bpm, 0.0);

    let mut edge_env = vec![0.0_f64; 250];
    edge_env[0] = 5.0;
    edge_env[249] = 5.0;
    let t_edge = analyze_tempo(&edge_env, 22050, 512, 60.0, 200.0);
    assert!(!t_edge.is_reliable);

    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let short_rhythm = synthetic::make_metronome(110.0, 4.0, sr, false);
    let long_rhythm = synthetic::make_metronome(110.0, 10.0, sr, false);
    let sil = vec![0.0_f32; sr as usize * 3];
    let mut padded = sil.clone();
    padded.extend_from_slice(&long_rhythm);
    padded.extend_from_slice(&sil);

    let f_short = engine.analyze_samples(&short_rhythm, sr).unwrap();
    let f_long = engine.analyze_samples(&long_rhythm, sr).unwrap();
    let f_pad = engine.analyze_samples(&padded, sr).unwrap();
    assert!((f_short.bpm - 110.0).abs() <= 3.0);
    assert!((f_long.bpm - 110.0).abs() <= 2.5);
    assert!((f_pad.bpm - 110.0).abs() <= 2.5);
}

#[test]
fn test_bpm_octave_disambiguation_regimes() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. 70 BPM kick + hafif 5 kHz sekizlik hi-hat: kick-to-kick periyodu baskın -> 70 BPM
    let groove_70_light = synthetic::make_subdivided_rhythm(70.0, 10.0, sr, 2, 0.35);
    let f_70 = engine.analyze_samples(&groove_70_light, sr).unwrap();
    assert!(
        (f_70.bpm - 70.0).abs() <= 3.5,
        "expected ~70, got={}",
        f_70.bpm
    );

    // 2. 70 BPM kick (90 Hz) + güçlü 5 kHz sekizlik hi-hat (0.90):
    // Farklı spektral bantlardaki tınılar 70 BPM'de kendini tekrar ettiği için
    // yarım-vuruş otokorelasyonu %80 eşiğini aşmaz ve temel 70 BPM korunur
    // (gerçek müzikte yarım/çift tempo belirsizliği tını ayrımına bağlıdır).
    let groove_70_distinct = synthetic::make_subdivided_rhythm(70.0, 10.0, sr, 2, 0.90);
    let f_70_distinct = engine.analyze_samples(&groove_70_distinct, sr).unwrap();
    assert!(
        (f_70_distinct.bpm - 70.0).abs() <= 3.5,
        "expected ~70 for distinct kick/hat timbre, got={}",
        f_70_distinct.bpm
    );

    // 3. Tekdüze 140 BPM vuruş: her darbe aynı tınıda olduğu için half_acf > 0.80 * base
    // alt-harmonik cezası 70 BPM adayını bastırır ve IOI eşitlik kırıcısı 140 BPM seçer.
    let pure_140 = synthetic::make_metronome(140.0, 10.0, sr, false);
    let f_140 = engine.analyze_samples(&pure_140, sr).unwrap();
    assert!(
        (f_140.bpm - 140.0).abs() <= 3.5,
        "expected ~140, got={}",
        f_140.bpm
    );
}

#[test]
fn test_compute_rms_short_vs_normal() {
    let short_sig = vec![0.5_f64; 100];
    let rms_short = compute_rms(&short_sig, 2048, 512);
    assert_eq!(rms_short.len(), 1);
    assert_abs_diff_eq!(rms_short[0], 0.5, epsilon = 1e-4);

    let normal_sig = vec![0.5_f64; 4096];
    let rms_normal = compute_rms(&normal_sig, 2048, 512);
    assert_eq!(rms_normal.len(), 1 + (4096 - 2048) / 512);
    for r in rms_normal {
        assert_abs_diff_eq!(r, 0.5, epsilon = 1e-4);
    }
}

#[test]
fn test_percentile_quickselect_and_nan_safety() {
    let mut data = vec![10.0, 2.0, f64::NAN, 8.0, 4.0, f64::INFINITY, 6.0];
    let p50 = percentile_in_place(&mut data, 50.0);
    assert!(p50.is_finite());

    let mut exact = vec![1.0, 2.0, 3.0, 4.0];
    assert_abs_diff_eq!(percentile_in_place(&mut exact, 50.0), 2.5, epsilon = 1e-9);
}

#[test]
fn test_acousticness_silence_noise_padding_and_gain_invariance() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let base = synthetic::make_compressed_electronic(6.0, sr, 128.0);
    let silence_10s = vec![0.0_f32; sr as usize * 10];
    let quiet_hiss = synthetic::make_white_noise(6.0, sr, 0.001, 13);

    let mut head_sil = silence_10s.clone();
    head_sil.extend_from_slice(&base);

    let mut tail_hiss = base.clone();
    tail_hiss.extend_from_slice(&quiet_hiss);

    let scaled: Vec<f32> = base.iter().map(|&s| s * 0.25).collect();

    let f_base = engine.analyze_samples(&base, sr).unwrap();
    let f_head = engine.analyze_samples(&head_sil, sr).unwrap();
    let f_hiss = engine.analyze_samples(&tail_hiss, sr).unwrap();
    let f_scaled = engine.analyze_samples(&scaled, sr).unwrap();

    assert_abs_diff_eq!(f_base.acousticness, f_head.acousticness, epsilon = 0.015);
    assert_abs_diff_eq!(f_base.acousticness, f_hiss.acousticness, epsilon = 0.03);
    assert_abs_diff_eq!(f_base.acousticness, f_scaled.acousticness, epsilon = 0.02);
}

#[test]
fn test_bpm_fallback_and_unreliable_signals() {
    let short_env = vec![0.1, 0.5, 0.2, 0.1];
    let t_short = analyze_tempo(&short_env, 22050, 512, 60.0, 200.0);
    assert!(!t_short.is_reliable);
    assert_eq!(t_short.bpm, 0.0);

    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let click_120 = synthetic::make_metronome(120.0, 8.0, sr, false);
    let f = engine.analyze_samples(&click_120, sr).unwrap();
    assert!((f.bpm - 120.0).abs() <= 2.5, "got bpm={}", f.bpm);

    let noise = synthetic::make_white_noise(6.0, sr, 0.2, 42);
    let f_noise = engine.analyze_samples(&noise, sr).unwrap();
    assert_eq!(f_noise.bpm, 0.0, "white noise bpm={}", f_noise.bpm);

    let drone = synthetic::make_ambient_drone(8.0, sr);
    let f_drone = engine.analyze_samples(&drone, sr).unwrap();
    assert_eq!(f_drone.bpm, 0.0, "drone bpm={}", f_drone.bpm);
    assert!(
        f_drone.danceability < 0.35,
        "drone danceability={}",
        f_drone.danceability
    );
}

#[test]
fn test_silence_and_nan_safety() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    let silence = vec![0.0_f32; sr as usize * 2];
    let f_sil = engine.analyze_samples(&silence, sr).unwrap();
    assert_eq!(f_sil.acousticness, 0.0);
    assert_eq!(f_sil.energy, 0.0);
    assert_eq!(f_sil.danceability, 0.0);
    assert_eq!(f_sil.bpm, 0.0);
    assert_eq!(f_sil.valence, 0.5);

    let with_nan = vec![f32::NAN, f32::INFINITY, 0.1, -0.1, 0.2, -0.2];
    let f_nan = engine.analyze_samples(&with_nan, sr).unwrap();
    assert!(f_nan.acousticness.is_finite());
    assert!(f_nan.energy.is_finite());
    assert!(f_nan.bpm.is_finite());
}

#[test]
fn test_determinism() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let sig = synthetic::make_compressed_electronic(6.0, sr, 125.0);
    let f1 = engine.analyze_samples(&sig, sr).unwrap();
    let f2 = engine.analyze_samples(&sig, sr).unwrap();
    assert_eq!(f1, f2);
}

#[test]
fn test_pure_sine_bounds_and_acousticness() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let sine = synthetic::make_sine(440.0, 4.0, sr, 0.1);
    let f = engine
        .analyze_samples(&sine, sr)
        .expect("sine analysis failed");

    assert!((0.0..=1.0).contains(&f.acousticness));
    assert!((0.0..=1.0).contains(&f.energy));
    assert!((0.0..=1.0).contains(&f.danceability));
    assert!((0.0..=1.0).contains(&f.valence));
    assert_eq!(f.bpm, 0.0);
    assert!(f.acousticness > 0.65);
    assert!(f.energy < 0.35);
}

#[test]
fn test_acoustic_vs_compressed_electronic() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let acoustic = synthetic::make_acoustic_plucked(8.0, sr);
    let electronic = synthetic::make_compressed_electronic(8.0, sr, 128.0);

    let f_ac = engine.analyze_samples(&acoustic, sr).unwrap();
    let f_el = engine.analyze_samples(&electronic, sr).unwrap();

    assert!(f_ac.acousticness > 0.65, "acoustic={}", f_ac.acousticness);
    assert!(f_el.acousticness < 0.35, "electronic={}", f_el.acousticness);
}

#[test]
fn test_danceability_rhythmic_patterns() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    for &(target_bpm, syncopated) in &[
        (60.0_f32, false),
        (70.0, false),
        (72.0, false),
        (80.0, false),
        (90.0, false),
        (100.0, false),
        (120.0, false),
        (140.0, false),
        (144.0, false),
        (179.0, true),
        (180.0, false),
    ] {
        let sig = synthetic::make_metronome(target_bpm, 10.0, sr, syncopated);
        let f = engine.analyze_samples(&sig, sr).unwrap();
        assert!(
            (f.bpm - target_bpm).abs() <= 3.5,
            "target={target_bpm}, got={}",
            f.bpm
        );
        if (80.0..=180.0).contains(&target_bpm) {
            assert!(
                f.danceability > 0.65,
                "target={target_bpm} danceability={}",
                f.danceability
            );
        }
    }

    let flat = synthetic::make_metronome(120.0, 8.0, sr, false);
    let accented = synthetic::make_metronome(120.0, 8.0, sr, true);
    let eighth_hat = synthetic::make_subdivided_rhythm(120.0, 8.0, sr, 2, 0.45);
    let synco = synthetic::make_syncopated_groove(120.0, 8.0, sr);
    let irregular = synthetic::make_irregular_percussion(8.0, sr, 99);
    let drone = synthetic::make_ambient_drone(8.0, sr);

    let f_flat = engine.analyze_samples(&flat, sr).unwrap();
    let f_acc = engine.analyze_samples(&accented, sr).unwrap();
    let f_hat = engine.analyze_samples(&eighth_hat, sr).unwrap();
    let f_syn = engine.analyze_samples(&synco, sr).unwrap();
    let f_irr = engine.analyze_samples(&irregular, sr).unwrap();
    let f_drn = engine.analyze_samples(&drone, sr).unwrap();

    // Düz metronom ile senkoplu/alt-bölümlü ritimlerin ayrımı:
    // `synco` bas-kick + off-beat trampet katmanıyla (`bass_groove` + `subdivision_strength`)
    // `flat` metronomdan yüksek çıkar; ancak `subdivision_strength` gerçek metrik senkop
    // (ölçü başı fazı) değil, vuruş-içi alt-bölüm yoğunluğunu ölçer.
    assert!(f_flat.danceability > 0.70);
    assert!(f_acc.danceability > 0.65);
    assert!(f_hat.danceability > 0.65);
    assert!(f_syn.danceability > 0.55);
    assert!(f_syn.danceability > f_flat.danceability);
    assert!(f_hat.danceability > f_flat.danceability);
    assert!(f_flat.danceability > f_irr.danceability);
    assert!(f_hat.danceability > f_irr.danceability);
    assert!(f_drn.danceability < 0.30);
}

#[test]
fn test_valence_tonality_timbre_tempo_and_dissonance() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. Majör, minör ve disonant akorlar
    let c_maj = synthetic::make_chord(&[261.63, 329.63, 392.00], 4.0, sr, 0.15);
    let c_min = synthetic::make_chord(&[261.63, 311.13, 392.00], 4.0, sr, 0.15);
    let dissonant = synthetic::make_chord(&[261.63, 277.18, 369.99], 4.0, sr, 0.15);

    let f_maj = engine.analyze_samples(&c_maj, sr).unwrap();
    let f_min = engine.analyze_samples(&c_min, sr).unwrap();
    let f_dis = engine.analyze_samples(&dissonant, sr).unwrap();
    assert!(f_maj.valence > f_min.valence);
    assert!(f_maj.valence > f_dis.valence);
    assert!(f_min.valence > f_dis.valence);

    // 2. Aynı tonalitede (C minör) parlak ve karanlık tınılar
    let cmin_dark = synthetic::make_chord(&[130.81, 155.56, 196.00], 4.0, sr, 0.2);
    let cmin_bright = synthetic::make_chord(&[523.25, 622.25, 783.99], 4.0, sr, 0.2);
    let f_dark = engine.analyze_samples(&cmin_dark, sr).unwrap();
    let f_bright = engine.analyze_samples(&cmin_bright, sr).unwrap();
    assert!(f_bright.valence > f_dark.valence);

    // 3. Aynı tonalitede (C minör) 80 BPM vs 140 BPM karşılaştırması:
    // Hızlı tempo tek başına skoru yapay biçimde uçurmamalı, tonalite belirleyici kalmalıdır.
    let make_pulsed_chord = |freqs: &[f32], bpm: f32, dur_sec: f32| -> Vec<f32> {
        let n = (sr as f32 * dur_sec) as usize;
        let mut sig = vec![0.0_f32; n];
        let beat_int = 60.0 / bpm;
        for (i, sample) in sig.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            let phase = (t % beat_int) / beat_int;
            let env = (-phase * 10.0).exp();
            let mut s = 0.0_f32;
            for &f in freqs {
                s += (2.0 * std::f32::consts::PI * f * t).sin();
            }
            *sample = 0.18 * env * s / freqs.len() as f32;
        }
        sig
    };

    let cmin_80 = make_pulsed_chord(&[261.63, 311.13, 392.00], 80.0, 6.0);
    let cmin_140 = make_pulsed_chord(&[261.63, 311.13, 392.00], 140.0, 6.0);
    let f_cmin_80 = engine.analyze_samples(&cmin_80, sr).unwrap();
    let f_cmin_140 = engine.analyze_samples(&cmin_140, sr).unwrap();
    assert!((0.0..=1.0).contains(&f_cmin_80.valence));
    assert!((0.0..=1.0).contains(&f_cmin_140.valence));
    assert!(
        (f_cmin_140.valence - f_cmin_80.valence).abs() < 0.15,
        "tempo farkı tonaliteyi bastırmamalı: 80={}, 140={}",
        f_cmin_80.valence,
        f_cmin_140.valence
    );

    // 4. Hızlı fakat disonant örnek vs yavaş fakat konsonant örnek:
    // Hızlı tempo armonik disonansı "pozitif" yapmamalıdır.
    let fast_dissonant = make_pulsed_chord(&[261.63, 277.18, 369.99], 140.0, 6.0);
    let slow_consonant = make_pulsed_chord(&[261.63, 329.63, 392.00], 80.0, 6.0);
    let f_fast_dis = engine.analyze_samples(&fast_dissonant, sr).unwrap();
    let f_slow_cons = engine.analyze_samples(&slow_consonant, sr).unwrap();
    assert!(
        f_slow_cons.valence > f_fast_dis.valence,
        "yavaş konsonant ({}) hızlı disonanttan ({}) yüksek olmalı",
        f_slow_cons.valence,
        f_fast_dis.valence
    );

    // 5. Beyaz gürültü (tonal belirsizlik) yapay yüksek pozitiflik üretmemeli
    let noise = synthetic::make_white_noise(4.0, sr, 0.2, 42);
    let f_noise = engine.analyze_samples(&noise, sr).unwrap();
    assert!(f_noise.valence < 0.50, "noise valence={}", f_noise.valence);
}

#[test]
fn test_energy_gain_and_spectral_sensitivity() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();
    let full = synthetic::make_compressed_electronic(6.0, sr, 128.0);
    let quiet: Vec<f32> = full.iter().map(|&s| s * 0.25).collect();

    let f_full = engine.analyze_samples(&full, sr).unwrap();
    let f_quiet = engine.analyze_samples(&quiet, sr).unwrap();
    assert!(f_full.energy > f_quiet.energy);
    assert!(
        f_quiet.energy > 0.45,
        "gain-invariant features should preserve intensity"
    );
}

#[test]
fn test_bpm_classical_variable_notes_and_sectional_consensus() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. Davulsuz değişken nota süreli klasik/akustik desen (dörtlük + sekizlik + onaltılık + sus)
    // Ham IBI CV'si yüksek olsa bile net ACF periyodu (~132 BPM veya ~66 BPM oktavı) yakalanmalı.
    let dur = 10.0_f32;
    let n = (sr as f32 * dur) as usize;
    let mut classical = vec![0.0_f32; n];
    let beat = 60.0 / 132.0;
    let pattern = [1.0_f32, 0.5, 0.5, 0.25, 0.25, 0.5, 1.0]; // değişken nota değerleri
    let freqs = [261.63_f32, 329.63, 392.00, 523.25, 440.00, 392.00, 329.63];
    let mut t_pos = 0.0_f32;
    let mut step = 0usize;
    while t_pos < dur - 0.1 {
        let idx = (t_pos * sr as f32) as usize;
        let note_dur = pattern[step % pattern.len()] * beat;
        let f0 = freqs[step % freqs.len()];
        let amp = if step % pattern.len() == 0 {
            0.45
        } else {
            0.25
        };
        let note_len = ((note_dur * 0.9) * sr as f32) as usize;
        for j in 0..note_len.min(n - idx) {
            let tt = j as f32 / sr as f32;
            let env = (1.0 - (-tt * 120.0).exp()) * (-tt * 6.0).exp();
            classical[idx + j] += amp * env * (2.0 * std::f32::consts::PI * f0 * tt).sin();
        }
        t_pos += note_dur;
        step += 1;
    }
    let f_cls = engine.analyze_samples(&classical, sr).unwrap();
    assert!(
        f_cls.bpm > 0.0,
        "değişken nota süreli klasik motifte BPM 0.0 olmamalı, got={}",
        f_cls.bpm
    );

    // 2. Bölümsel 104 BPM ritim: %75 aktif ritmik bölüm + %25 yumuşak geçiş (pencereli ACF uzlaşısı)
    let mut sectional = synthetic::make_metronome(104.0, 12.0, sr, true);
    let pad = synthetic::make_ambient_drone(4.0, sr);
    sectional.extend_from_slice(&pad);
    let f_sec = engine.analyze_samples(&sectional, sr).unwrap();
    assert!(
        (f_sec.bpm - 104.0).abs() <= 4.0,
        "bölümsel 104 BPM korunmalı, got={}",
        f_sec.bpm
    );

    // 3. Aperiodik yoğun geçici akış (01-2670.wav benzeri): pencereler uzlaşmadığı için 0.0 kalmalı
    let dur_ap = 16.0_f32;
    let n_ap = (sr as f32 * dur_ap) as usize;
    let mut aperiodic = vec![0.0_f32; n_ap];
    let mut st = 777_u64;
    let mut pos_ap = 0.05_f32;
    while pos_ap < dur_ap - 0.05 {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((st >> 11) as f64 / (1u64 << 53) as f64) as f32;
        let idx = (pos_ap * sr as f32) as usize;
        let clen = ((0.03 * sr as f32) as usize).min(n_ap - idx);
        for j in 0..clen {
            let tt = j as f32 / sr as f32;
            aperiodic[idx + j] +=
                (2.0 * std::f32::consts::PI * 180.0 * tt).sin() * (-tt * 80.0).exp();
        }
        pos_ap += 0.08 + 0.55 * u * u;
    }
    let f_ap = engine.analyze_samples(&aperiodic, sr).unwrap();
    assert_eq!(
        f_ap.bpm, 0.0,
        "yoğun aperiodik akışta BPM 0.0 kalmalı, got={}",
        f_ap.bpm
    );
}

#[test]
fn test_v43_octave_pairs_and_subdivision_vs_sparse_beats() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. 60/120, 70/140, 80/160 saf vuruş çiftleri
    for &(slow, fast) in &[(60.0_f32, 120.0_f32), (70.0, 140.0), (80.0, 160.0)] {
        let s_slow = synthetic::make_metronome(slow, 10.0, sr, false);
        let s_fast = synthetic::make_metronome(fast, 10.0, sr, false);
        let f_slow = engine.analyze_samples(&s_slow, sr).unwrap();
        let f_fast = engine.analyze_samples(&s_fast, sr).unwrap();
        assert!(
            (f_slow.bpm - slow).abs() <= 3.5,
            "slow={slow}, got={}",
            f_slow.bpm
        );
        assert!(
            (f_fast.bpm - fast).abs() <= 3.5,
            "fast={fast}, got={}",
            f_fast.bpm
        );
    }

    // 2. Gerçek beat 70 BPM iken hızlı onaltılık subdivision içeren sinyal
    let fast_sub_70 = synthetic::make_subdivided_rhythm(70.0, 10.0, sr, 4, 0.35);
    let f_sub70 = engine.analyze_samples(&fast_sub_70, sr).unwrap();
    assert!(
        (f_sub70.bpm - 70.0).abs() <= 3.5,
        "70 BPM + hızlı 16'lık subdivision 70 kalmalı, got={}",
        f_sub70.bpm
    );

    // 3. Gerçek beat 140 BPM iken seyrek onset (bazı vuruşlar atlanmış ama grid 140 BPM)
    let dur = 12.0_f32;
    let n = (sr as f32 * dur) as usize;
    let mut sparse_140 = vec![0.0_f32; n];
    let beat_int = 60.0 / 140.0;
    let click_len = (0.035 * sr as f32) as usize;
    let mut step = 0usize;
    let mut pos = 0.0_f32;
    while pos < dur - 0.05 {
        // Her 4 vuruşun 3'ünde vuruş (seyrek ama 140 BPM gridinde)
        if step % 4 != 3 {
            let idx = (pos * sr as f32) as usize;
            let amp = if step % 2 == 0 { 0.9 } else { 0.75 };
            for j in 0..click_len.min(n - idx) {
                let t = j as f32 / sr as f32;
                sparse_140[idx + j] +=
                    amp * (2.0 * std::f32::consts::PI * 950.0 * t).sin() * (-t * 80.0).exp();
            }
        }
        pos += beat_int;
        step += 1;
    }
    let f_sp140 = engine.analyze_samples(&sparse_140, sr).unwrap();
    assert!(
        (f_sp140.bpm - 140.0).abs() <= 4.0,
        "140 BPM seyrek grid 140 BPM veya güvenilir yakalanmalı, got={}",
        f_sp140.bpm
    );
}

#[test]
fn test_v43_arpeggio_tempo_change_and_window_conflicts() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. Piyano arpej benzeri hızlı nota dizisi (75 BPM temel akor nabzı + 300 BPM 16'lık arpej notaları)
    let dur = 12.0_f32;
    let n = (sr as f32 * dur) as usize;
    let mut arp = vec![0.0_f32; n];
    let sixteenth = 60.0 / (75.0 * 4.0);
    let arp_notes = [
        130.81_f32, 196.00, 261.63, 329.63, 392.00, 329.63, 261.63, 196.00,
    ];
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur - 0.1 {
        let idx = (pos * sr as f32) as usize;
        let is_beat = step % 4 == 0;
        let amp = if is_beat { 0.70 } else { 0.22 };
        let f0 = arp_notes[step % arp_notes.len()];
        let len = ((0.18 * sr as f32) as usize).min(n - idx);
        for j in 0..len {
            let t = j as f32 / sr as f32;
            arp[idx + j] += amp * (2.0 * std::f32::consts::PI * f0 * t).sin() * (-t * 14.0).exp();
        }
        pos += sixteenth;
        step += 1;
    }
    let f_arp = engine.analyze_samples(&arp, sr).unwrap();
    assert!(
        (f_arp.bpm - 75.0).abs() <= 4.0,
        "75 BPM arpej 150 BPM'e sıçramamalı, got={}",
        f_arp.bpm
    );

    // 2. Yerel pencerelerde yarım/çift tempo çatışması (ilk yarı 70 BPM, ikinci yarı 140 BPM)
    let half1 = synthetic::make_metronome(70.0, 10.0, sr, false);
    let half2 = synthetic::make_metronome(140.0, 10.0, sr, false);
    let mut conflict = half1.clone();
    conflict.extend_from_slice(&half2);
    let f_conf = engine.analyze_samples(&conflict, sr).unwrap();
    // Çatışma varken güvenilirlik düşürülmeli veya 0.0 döndürülmeli / danceability yüksek olmamalı
    assert!(
        f_conf.bpm == 0.0 || f_conf.danceability < 0.75,
        "70 vs 140 pencere çatışması yakalanmalı: bpm={}, dance={}",
        f_conf.bpm,
        f_conf.danceability
    );

    // 3. Ciddi tempo değişimi içeren bölümler (85 BPM -> 135 BPM)
    let sec1 = synthetic::make_metronome(85.0, 10.0, sr, false);
    let sec2 = synthetic::make_metronome(135.0, 10.0, sr, false);
    let mut shift = sec1;
    shift.extend_from_slice(&sec2);
    let f_shift = engine.analyze_samples(&shift, sr).unwrap();
    assert_eq!(
        f_shift.bpm, 0.0,
        "85->135 BPM sert tempo değişiminde kesin BPM üretilmemeli, got={}",
        f_shift.bpm
    );

    // 4. ACF ve IOI sonuçlarının çeliştiği örnek (100 BPM periyodik bas + rastgele sık yüksek frekans tıklamaları)
    let mut contradict = synthetic::make_metronome(100.0, 10.0, sr, false);
    let mut st = 4242_u64;
    let mut p_rnd = 0.07_f32;
    while p_rnd < 9.9 {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((st >> 11) as f64 / (1u64 << 53) as f64) as f32;
        let idx = (p_rnd * sr as f32) as usize;
        for j in 0..((0.02 * sr as f32) as usize).min(contradict.len() - idx) {
            let t = j as f32 / sr as f32;
            contradict[idx + j] +=
                0.35 * (2.0 * std::f32::consts::PI * 3500.0 * t).sin() * (-t * 120.0).exp();
        }
        p_rnd += 0.14 + 0.19 * u;
    }
    let f_con = engine.analyze_samples(&contradict, sr).unwrap();
    assert!(
        f_con.bpm == 0.0 || (f_con.bpm - 100.0).abs() <= 4.0,
        "çelişkili akışta ya 100 BPM korunmalı ya 0.0 dönmeli, got={}",
        f_con.bpm
    );
}

#[test]
fn test_v45a_feature_confidences_bounds_and_independence() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. Sessiz sinyal -> tüm güvenilirlik değerleri 0.0 olmalı
    let silence = vec![0.0_f32; sr as usize * 3];
    let a_sil = engine
        .analyze_samples_with_confidence(&silence, sr)
        .unwrap();
    assert_eq!(a_sil.confidences.acousticness, 0.0);
    assert_eq!(a_sil.confidences.energy, 0.0);
    assert_eq!(a_sil.confidences.bpm, 0.0);
    assert_eq!(a_sil.confidences.danceability, 0.0);
    assert_eq!(a_sil.confidences.valence, 0.0);

    // 2. Düzenli 120 BPM metronom -> bpm & danceability güvenilirliği yüksek, tümü [0, 1]
    let met = synthetic::make_metronome(120.0, 10.0, sr, false);
    let a_met = engine.analyze_samples_with_confidence(&met, sr).unwrap();
    let f_met = engine.analyze_samples(&met, sr).unwrap();
    assert_eq!(a_met.features, f_met);
    for v in [
        a_met.confidences.acousticness,
        a_met.confidences.energy,
        a_met.confidences.bpm,
        a_met.confidences.danceability,
        a_met.confidences.valence,
    ] {
        assert!((0.0..=1.0).contains(&v), "confidence aralık dışı: {v}");
    }
    assert!(
        a_met.confidences.bpm > 0.5,
        "metronom bpm_confidence={}",
        a_met.confidences.bpm
    );
    assert!(a_met.confidences.danceability > 0.3);

    // 3. Saf sinüs -> BPM güvenilmez (0.0) iken bpm_confidence ve danceability_confidence 0.0
    let irr = synthetic::make_sine(440.0, 6.0, sr, 0.5);
    let a_irr = engine.analyze_samples_with_confidence(&irr, sr).unwrap();
    assert_eq!(a_irr.features.bpm, 0.0);
    assert_eq!(a_irr.confidences.bpm, 0.0);
    assert_eq!(a_irr.confidences.danceability, 0.0);

    // 4. Tekrarlanabilirlik
    let a_met2 = engine.analyze_samples_with_confidence(&met, sr).unwrap();
    assert_eq!(a_met, a_met2);
}

#[test]
fn test_v45b_streaming_resampler_equivalence() {
    use sonicore::io::resample_mono;
    use sonicore::streaming::StreamingResampler;

    for &(src_sr, target_sr) in &[(44100_u32, 22050_u32), (48000, 22050)] {
        let dur = 2.5_f64;
        let n = (src_sr as f64 * dur) as usize;
        let input: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / src_sr as f64;
                0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                    + 0.3 * (2.0 * std::f64::consts::PI * 1320.0 * t).sin()
            })
            .collect();

        let ref_y = resample_mono(&input, src_sr, target_sr).unwrap();

        let mut res = StreamingResampler::new(src_sr, target_sr).unwrap();
        let mut stream_y = Vec::with_capacity(ref_y.len());
        let pkt_sizes = [113usize, 512, 1024, 1777, 257];
        let mut pos = 0usize;
        let mut step = 0usize;
        while pos < input.len() {
            let take = pkt_sizes[step % pkt_sizes.len()].min(input.len() - pos);
            res.push(&input[pos..pos + take], |out| {
                stream_y.extend_from_slice(out);
                Ok(())
            })
            .unwrap();
            pos += take;
            step += 1;
        }
        res.finish(|out| {
            stream_y.extend_from_slice(out);
            Ok(())
        })
        .unwrap();

        assert_eq!(stream_y.len(), ref_y.len(), "sr={src_sr}->{target_sr}");
        let max_diff = stream_y
            .iter()
            .zip(ref_y.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "StreamingResampler farkı yüksek: sr={src_sr}->{target_sr}, max_diff={max_diff}"
        );
    }
}

#[test]
fn test_v45b_short_signal_under_17_frames_and_crest_approx() {
    use sonicore::dsp::stft::compute_rms;
    use sonicore::features::acousticness::compute_crest_score;
    use sonicore::streaming::CrestHistogram;

    let engine = MusicFeatureEngine::new();
    let sr = 44100;

    // 1. < n_fft (0.02s) ve < 17 çerçeve (0.3s) sınır durumları
    let tiny = synthetic::make_sine(440.0, 0.02, sr, 0.5);
    let a_tiny = engine.analyze_samples_with_confidence(&tiny, sr).unwrap();
    assert!(a_tiny.features.energy.is_finite());
    assert!(a_tiny.features.acousticness.is_finite());

    let short_03 = synthetic::make_metronome(120.0, 0.3, sr, false);
    let a_03a = engine
        .analyze_samples_with_confidence(&short_03, sr)
        .unwrap();
    let a_03b = engine
        .analyze_samples_with_confidence(&short_03, sr)
        .unwrap();
    assert_eq!(a_03a, a_03b);
    assert!(a_03a.features.energy > 0.0);

    // 2. CrestHistogram vs kesin quickselect P99.5 yaklaşım hatası
    let dyn_sig: Vec<f64> = synthetic::make_metronome(110.0, 6.0, 22050, false)
        .into_iter()
        .map(|v| v as f64)
        .collect();
    let rms = compute_rms(&dyn_sig, 2048, 512);
    let max_rms = rms.iter().copied().fold(0.0_f64, f64::max);
    let exact_crest = compute_crest_score(&dyn_sig, &rms).unwrap();

    let mut hist = CrestHistogram::new();
    for &s in &dyn_sig {
        hist.push(s);
    }
    let approx_crest = hist.crest_score(max_rms).unwrap();
    let err = (exact_crest - approx_crest).abs();
    assert!(
        err < 0.02,
        "CrestHistogram hatası beklenenden yüksek: exact={exact_crest}, approx={approx_crest}, err={err}"
    );
}

#[test]
fn test_v46_stage2_drum_balance_generalization() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. Snare ağırlıklı 4/4 backbeat (122 BPM)
    let snare_heavy = synthetic::make_4_4_custom_balance(122.0, 14.0, sr, 0.45, 1.0, 0.0);
    let f_sn = engine
        .analyze_samples_with_confidence(&snare_heavy, sr)
        .unwrap();
    assert!(
        (f_sn.features.bpm - 122.0).abs() <= 3.5,
        "Snare ağırlıklı 122 BPM yarı/çift tempoya kaymamalı, got={}",
        f_sn.features.bpm
    );

    // 2. Kick ağırlıklı 4/4 backbeat (124 BPM)
    let kick_heavy = synthetic::make_4_4_custom_balance(124.0, 14.0, sr, 1.0, 0.48, 0.0);
    let f_kk = engine
        .analyze_samples_with_confidence(&kick_heavy, sr)
        .unwrap();
    assert!(
        (f_kk.features.bpm - 124.0).abs() <= 3.5,
        "Kick ağırlıklı 124 BPM yarı tempoya düşmemeli, got={}",
        f_kk.features.bpm
    );

    // 3. Eşit enerjili kick-snare 4/4 backbeat (128 BPM)
    let equal_ks = synthetic::make_4_4_custom_balance(128.0, 14.0, sr, 0.80, 0.80, 0.0);
    let f_eq = engine
        .analyze_samples_with_confidence(&equal_ks, sr)
        .unwrap();
    assert!(
        (f_eq.features.bpm - 128.0).abs() <= 3.5,
        "Eşit enerjili 128 BPM korunmalı, got={}",
        f_eq.features.bpm
    );

    // 4. Güçlü sub-bas içeren elektronik ritim (130 BPM)
    let bass_elec = synthetic::make_4_4_custom_balance(130.0, 14.0, sr, 0.85, 0.65, 0.45);
    let f_be = engine
        .analyze_samples_with_confidence(&bass_elec, sr)
        .unwrap();
    assert!(
        (f_be.features.bpm - 130.0).abs() <= 3.5,
        "Güçlü sub-baslı 130 BPM korunmalı, got={}",
        f_be.features.bpm
    );

    // 5. Zayıf baslı akustik ritim (112 BPM)
    let weak_bass_ac = synthetic::make_waltz_3_4(112.0, 14.0, sr);
    let f_wb = engine
        .analyze_samples_with_confidence(&weak_bass_ac, sr)
        .unwrap();
    assert!(
        (f_wb.features.bpm - 112.0).abs() <= 3.5,
        "Zayıf baslı akustik 112 BPM korunmalı, got={}",
        f_wb.features.bpm
    );
}

#[test]
fn test_v46_stage3_dp_beat_metrics() {
    use sonicore::dsp::{
        hpss::hpss,
        onset::compute_onset_envelope,
        stft::{compute_rms, compute_stft_mag},
    };
    use sonicore::features::bpm::analyze_tempo_with_rms;

    let sr = 22050_u32;
    let eval_dp = |label: &str, sig: &[f32]| {
        let f64_s: Vec<f64> = sig.iter().map(|&v| v as f64).collect();
        let rms = compute_rms(&f64_s, 2048, 512);
        let (s_mag, _) = compute_stft_mag(&f64_s, sr, 2048, 512);
        let mean_mag = (s_mag.iter().sum::<f64>() / s_mag.len().max(1) as f64) + 1e-12;
        let s_mag_norm = s_mag.mapv(|v| v / mean_mag);
        let (_, s_p) = hpss(&s_mag_norm, 17, 17, 2.0);
        let op = compute_onset_envelope(&s_p, 10.0);
        let oa = compute_onset_envelope(&s_mag_norm, 10.0);
        let onset_env: Vec<f64> = op
            .iter()
            .zip(oa.iter())
            .map(|(&p, &a)| 0.7 * p + 0.3 * a)
            .collect();
        let t = analyze_tempo_with_rms(&onset_env, Some(&rms), sr, 512, 60.0, 200.0);
        println!(
            "{label:<24} | bpm={:>6.2} rel={:<5} | reg={:.4} phase={:.4} offbeat={:.4} stab={:.4} conf={:.4}",
            t.bpm, t.is_reliable, t.beat_regularity, t.beat_phase_consistency,
            t.offbeat_energy_ratio, t.tempo_stability, t.bpm_confidence
        );
        t
    };

    let t_met = eval_dp(
        "metronome_120",
        &synthetic::make_metronome(120.0, 14.0, sr, false),
    );
    let t_bb8 = eval_dp(
        "backbeat_8th_120",
        &synthetic::make_4_4_backbeat(120.0, 14.0, sr),
    );
    let t_sub16 = eval_dp(
        "subdiv_70_16th",
        &synthetic::make_subdivided_rhythm(70.0, 14.0, sr, 4, 0.35),
    );
    let t_sync = eval_dp(
        "syncopated_115",
        &synthetic::make_syncopated_groove(115.0, 14.0, sr),
    );
    let t_waltz = eval_dp("waltz_3_4_108", &synthetic::make_waltz_3_4(108.0, 14.0, sr));
    let t_68 = eval_dp(
        "compound_6_8_96",
        &synthetic::make_compound_6_8(96.0, 14.0, sr),
    );
    let t_rub = eval_dp("rubato_100", &synthetic::make_rubato_beat(100.0, 18.0, sr));
    let t_acc = eval_dp(
        "accel_90_126",
        &synthetic::make_accelerando_beat(90.0, 126.0, 18.0, sr),
    );
    let t_cls = eval_dp(
        "soft_classical_88",
        &synthetic::make_soft_classical_beat(88.0, 14.0, sr),
    );
    let t_irr = eval_dp(
        "white_noise",
        &synthetic::make_white_noise(14.0, sr, 0.25, 1),
    );

    // Aynı BPM'de (120 BPM) farklı yoğunluklar: alt-bölüm artarken offbeat oranı artmalı, düzenlilik korunmalı
    assert!(t_met.beat_regularity > 0.90 && t_met.beat_phase_consistency > 0.90);
    assert!(
        t_bb8.beat_regularity > 0.85 && t_bb8.offbeat_energy_ratio > t_met.offbeat_energy_ratio
    );
    assert!(
        t_sub16.beat_regularity > 0.85 && t_sub16.offbeat_energy_ratio > t_met.offbeat_energy_ratio
    );

    // Senkoplu ritimde offbeat yüksek ama faz tutarlılığı yüksek kalmalı
    assert!(
        t_sync.offbeat_energy_ratio > 0.10
            && t_sync.offbeat_energy_ratio > t_met.offbeat_energy_ratio
    );
    assert!(t_sync.beat_phase_consistency > 0.85);

    // 3/4, 6/8, klasik motiflerde tüm DP metrikleri sonlu ve [0, 1] aralığında
    for t in [t_waltz, t_68, t_cls] {
        assert!(t.is_reliable);
        assert!((0.0..=1.0).contains(&t.beat_phase_consistency));
        assert!((0.0..=1.0).contains(&t.offbeat_energy_ratio));
        assert!((0.0..=1.0).contains(&t.tempo_stability));
    }

    // Rubato ve accelerando'da küresel faz tutarlılığı sabit metronoma göre düşmeli
    assert!(t_rub.beat_phase_consistency < t_met.beat_phase_consistency);
    assert!(t_acc.beat_phase_consistency < t_met.beat_phase_consistency);

    // Düzensiz perküsyonda güvenilmez ve DP metrikleri 0.0
    assert!(!t_irr.is_reliable);
    assert_eq!(t_irr.beat_phase_consistency, 0.0);
    assert_eq!(t_irr.offbeat_energy_ratio, 0.0);
    assert_eq!(t_irr.tempo_stability, 0.0);
}
