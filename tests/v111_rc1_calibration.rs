use sonicore::{
    features::{
        bpm::{analyze_tempo_with_bands, BandOnsets, TempoAnalysis},
        danceability::compute_danceability_with_flux,
    },
    MusicFeatureEngine,
};

fn synth_pulse_train(
    sr: u32,
    dur_sec: f64,
    bpm: f64,
    amp_fn: impl Fn(f64, usize) -> (f64, f64),
) -> Vec<f32> {
    let n = (sr as f64 * dur_sec).round() as usize;
    let mut out = vec![0.0_f32; n];
    let period = 60.0 / bpm;
    let mut beat_idx = 0usize;
    loop {
        let t_beat = beat_idx as f64 * period;
        if t_beat >= dur_sec {
            break;
        }
        let (bass_amp, high_amp) = amp_fn(t_beat, beat_idx);
        let start = (t_beat * sr as f64).round() as usize;
        let len = (0.08 * sr as f64) as usize;
        for j in 0..len {
            if start + j >= n {
                break;
            }
            let dt = j as f64 / sr as f64;
            let env = (-dt * 45.0).exp();
            let kick = bass_amp * (2.0 * std::f64::consts::PI * 75.0 * dt).sin();
            let click = high_amp * (2.0 * std::f64::consts::PI * 1400.0 * dt).sin();
            out[start + j] += ((kick + click) * env) as f32;
        }
        beat_idx += 1;
    }
    out
}

#[test]
fn test_v111_quiet_to_loud_transition() {
    let sr = 22050;
    let samples = synth_pulse_train(sr, 24.0, 118.0, |t, _| {
        if t < 10.0 {
            (0.15, 0.10)
        } else {
            (0.75, 0.45)
        }
    });
    let res = MusicFeatureEngine::new()
        .analyze_samples_with_diagnostics(&samples, sr)
        .unwrap();
    assert!(
        (res.features.bpm - 118.0).abs() <= 4.0,
        "expected ~118 BPM across quiet-to-loud transition, got {}",
        res.features.bpm
    );
}

#[test]
fn test_v111_verse_to_chorus_transition() {
    let sr = 22050;
    let mut samples = synth_pulse_train(sr, 26.0, 124.0, |t, idx| {
        if t < 12.0 {
            if idx % 2 == 0 {
                (0.45, 0.25)
            } else {
                (0.10, 0.15)
            }
        } else {
            (0.80, 0.50)
        }
    });
    // Add harmonic pad in chorus
    for (i, s) in samples.iter_mut().enumerate() {
        let t = i as f64 / sr as f64;
        if t >= 12.0 {
            *s += (0.08 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()) as f32;
        }
    }
    let res = MusicFeatureEngine::new()
        .analyze_samples_with_diagnostics(&samples, sr)
        .unwrap();
    assert!(
        (res.features.bpm - 124.0).abs() <= 4.0,
        "expected ~124 BPM across verse-to-chorus transition, got {}",
        res.features.bpm
    );
}

#[test]
fn test_v111_genuine_slow_60_to_75_bpm() {
    let sr = 22050;
    let samples = synth_pulse_train(sr, 24.0, 66.0, |_, idx| {
        if idx % 2 == 0 {
            (0.85, 0.30)
        } else {
            (0.35, 0.65)
        }
    });
    let res = MusicFeatureEngine::new()
        .analyze_samples_with_diagnostics(&samples, sr)
        .unwrap();
    assert!(
        (60.0..=75.0).contains(&res.features.bpm),
        "genuine 66 BPM track should stay in 60..=75 BPM, got {}",
        res.features.bpm
    );
}

#[test]
fn test_v111_halftime_trap_pattern() {
    let sr = 22050;
    // 130 BPM kick grid with strong half-time (65 BPM) snare accent on every 2nd beat
    let samples = synth_pulse_train(sr, 24.0, 130.0, |_, idx| {
        if idx % 4 == 0 {
            (0.90, 0.20)
        } else if idx % 4 == 2 {
            (0.65, 0.85)
        } else {
            (0.55, 0.35)
        }
    });
    let res = MusicFeatureEngine::new()
        .analyze_samples_with_diagnostics(&samples, sr)
        .unwrap();
    assert!(
        res.features.bpm > 0.0,
        "half-time trap pattern should yield non-zero BPM, got 0"
    );
    let in_family =
        (res.features.bpm - 130.0).abs() <= 5.0 || (res.features.bpm - 65.0).abs() <= 4.0;
    assert!(
        in_family,
        "expected 65/130 BPM family, got {}",
        res.features.bpm
    );
}

#[test]
fn test_v111_genuine_fast_170_to_200_bpm() {
    let sr = 22050;
    let samples = synth_pulse_train(sr, 20.0, 184.0, |_, _| (0.75, 0.60));
    let res = MusicFeatureEngine::new()
        .analyze_samples_with_diagnostics(&samples, sr)
        .unwrap();
    assert!(
        (175.0..=195.0).contains(&res.features.bpm),
        "genuine 184 BPM uniform pulse should remain ~184 BPM, got {}",
        res.features.bpm
    );
}

#[test]
fn test_v111_double_time_misclassification_guarded() {
    let sr = 22050;
    // 90 BPM beat with dense 180 BPM light hi-hat subdivisions (much weaker than kick/snare)
    let samples = synth_pulse_train(sr, 22.0, 180.0, |_, idx| {
        if idx % 2 == 0 {
            (0.85, 0.70)
        } else {
            (0.02, 0.12)
        }
    });
    let res = MusicFeatureEngine::new()
        .analyze_samples_with_diagnostics(&samples, sr)
        .unwrap();
    assert!(
        (85.0..=95.0).contains(&res.features.bpm),
        "90 BPM with weak 180 BPM subdivisions should demote to ~90 BPM, got {}",
        res.features.bpm
    );
}

#[test]
fn test_v111_competing_vocal_and_percussion_acf_peaks() {
    let sr = 22050_u32;
    let hop = 512_usize;
    let fps = sr as f64 / hop as f64;
    let n = (20.0 * fps).round() as usize;
    let period_120 = (60.0 * fps / 120.0).round() as usize;
    let period_clutter = (60.0 * fps / 155.0).round() as usize;

    let mut broadband = vec![0.05_f64; n];
    let mut low = vec![0.02_f64; n];
    let mut mid = vec![0.05_f64; n];
    let high = vec![0.03_f64; n];

    for i in 0..n {
        if i % period_120 == 0 {
            low[i] = 1.8;
            broadband[i] += 0.7;
        }
        if i % period_clutter == 0 {
            mid[i] = 1.6;
            broadband[i] += 0.9;
        }
    }
    let bands = BandOnsets {
        low: &low,
        mid: &mid,
        high: &high,
    };
    let tempo = analyze_tempo_with_bands(&broadband, None, Some(bands), sr, hop, 60.0, 200.0);
    assert!(
        tempo.is_reliable && tempo.bpm > 0.0,
        "band-balanced onset should resolve competing peaks, got bpm={} reason={:?}",
        tempo.bpm,
        tempo.rejection_reason
    );
}

#[test]
fn test_v111_weak_low_frequency_content() {
    let sr = 22050;
    let n = (20.0 * sr as f64) as usize;
    let mut samples = vec![0.0_f32; n];
    let period = 60.0 / 110.0;
    let mut t_beat = 0.0;
    while t_beat < 20.0 {
        let start = (t_beat * sr as f64).round() as usize;
        for j in 0..800 {
            if start + j >= n {
                break;
            }
            let dt = j as f64 / sr as f64;
            // Pure mid/high acoustic pluck (no 40-150 Hz energy)
            let env = (-dt * 35.0).exp();
            samples[start + j] +=
                (0.6 * env * (2.0 * std::f64::consts::PI * 880.0 * dt).sin()) as f32;
        }
        t_beat += period;
    }
    let res = MusicFeatureEngine::new()
        .analyze_samples_with_diagnostics(&samples, sr)
        .unwrap();
    assert!(
        (res.features.bpm - 110.0).abs() <= 4.0,
        "weak-bass mid/high rhythmic track should still detect ~110 BPM, got {}",
        res.features.bpm
    );
}

#[test]
fn test_v111_danceability_bpm0_usable_vs_nonrhythmic_and_continuity() {
    let usable_unreliable = TempoAnalysis {
        bpm: 0.0,
        pulse_clarity: 0.28,
        beat_regularity: 0.62,
        onset_strength: 0.45,
        bar_consistency: 0.22,
        subdivision_strength: 0.20,
        beat_phase_consistency: 0.0,
        offbeat_energy_ratio: 0.0,
        tempo_stability: 0.0,
        is_reliable: false,
        bpm_confidence: 0.22,
        raw_bpm_candidate: 120.0,
        window_active_count: 15,
        window_family_agree_ratio: 0.50,
        window_exact_agree_ratio: 0.40,
        window_octave_conflict_ratio: 0.10,
        rejection_reason: Some("ambiguous_non_octave_peaks"),
    };
    let non_rhythmic = TempoAnalysis {
        bpm: 0.0,
        pulse_clarity: 0.04,
        beat_regularity: 0.12,
        onset_strength: 0.08,
        bar_consistency: 0.03,
        subdivision_strength: 0.02,
        beat_phase_consistency: 0.0,
        offbeat_energy_ratio: 0.0,
        tempo_stability: 0.0,
        is_reliable: false,
        bpm_confidence: 0.03,
        raw_bpm_candidate: 0.0,
        window_active_count: 2,
        window_family_agree_ratio: 0.10,
        window_exact_agree_ratio: 0.10,
        window_octave_conflict_ratio: 0.0,
        rejection_reason: Some("weak_acf_peak"),
    };
    let reliable_mid = TempoAnalysis {
        bpm: 120.0,
        is_reliable: true,
        bpm_confidence: 0.36,
        rejection_reason: Some("window_tempo_family_disagreement"),
        ..usable_unreliable
    };

    let d_usable = compute_danceability_with_flux(1000.0, 120.0, 0.025, &usable_unreliable);
    let d_non = compute_danceability_with_flux(1000.0, 20.0, 0.009, &non_rhythmic);
    let d_rel = compute_danceability_with_flux(1000.0, 120.0, 0.025, &reliable_mid);

    assert!(
        d_usable > d_non + 0.15,
        "usable raw candidate should score meaningfully above non-rhythmic: {d_usable} vs {d_non}"
    );
    assert!(
        d_non < 0.20,
        "non-rhythmic track should remain low: {d_non}"
    );
    assert!(
        (d_rel - d_usable).abs() < 0.22,
        "danceability transition across confidence boundary should be smooth: {d_usable} vs {d_rel}"
    );
}
