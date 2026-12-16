#[path = "synthetic.rs"]
mod synthetic;

use sonicore::MusicFeatureEngine;

fn make_30s_with_break(bpm: f32, sr: u32) -> Vec<f32> {
    // 12s groove + 6s sparse ambient break + 12s groove (30s total)
    let mut sig = synthetic::make_4_4_backbeat(bpm, 12.0, sr);
    sig.extend_from_slice(&synthetic::make_ambient_drone(6.0, sr));
    sig.extend_from_slice(&synthetic::make_4_4_backbeat(bpm, 12.0, sr));
    sig
}

fn make_95_trap_halftime(sr: u32) -> Vec<f32> {
    // 95 BPM kick/snare backbeat + dense 16th hi-hats (380/min) + 8th hats (190/min)
    let dur = 30.0_f32;
    let n = (sr as f32 * dur) as usize;
    let mut sig = vec![0.0_f32; n];
    let sixteenth = 60.0 / (95.0 * 4.0);
    let hit_len = (0.04 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        let slot = step % 16;
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            if slot == 0 || slot == 8 || slot == 10 {
                // Kick / 808 on beats 1 & 3 (95 BPM)
                sig[idx + j] +=
                    0.85 * (2.0 * std::f32::consts::PI * 65.0 * t).sin() * (-t * 35.0).exp();
            }
            if slot == 4 || slot == 12 {
                // Snare/clap on beats 2 & 4 (95 BPM)
                sig[idx + j] +=
                    0.80 * (2.0 * std::f32::consts::PI * 1600.0 * t).sin() * (-t * 85.0).exp();
            }
            // Dense 8th/16th hi-hats
            let hat_amp = if slot % 2 == 0 { 0.30 } else { 0.16 };
            sig[idx + j] +=
                hat_amp * (2.0 * std::f32::consts::PI * 5500.0 * t).sin() * (-t * 160.0).exp();
        }
        pos += sixteenth;
        step += 1;
    }
    sig
}

fn make_loud_compressed_ballad(sr: u32) -> Vec<f32> {
    // Loud mastered sustained pad + slow chord (high RMS, low musical flux/transients)
    let chord = synthetic::make_chord(&[220.0, 261.63, 329.63, 440.0], 16.0, sr, 0.9);
    chord.into_iter().map(|s| (2.5 * s).tanh() * 0.85).collect()
}

fn make_energetic_bright_acoustic(sr: u32) -> Vec<f32> {
    // Energetic acoustic guitar strumming: harmonic rich, dynamic, no sub-bass
    let dur = 16.0_f32;
    let n = (sr as f32 * dur) as usize;
    let mut sig = vec![0.0_f32; n];
    let step_sec = 0.25_f32;
    let mut pos = 0.0_f32;
    let freqs = [196.0_f32, 246.94, 293.66, 392.00, 493.88, 587.33];
    let mut step = 0usize;
    while pos < dur - 0.1 {
        let idx = (pos * sr as f32) as usize;
        let len = ((0.35 * sr as f32) as usize).min(n - idx);
        let f0 = freqs[step % freqs.len()];
        for j in 0..len {
            let t = j as f32 / sr as f32;
            let env = (-t * 5.0).exp();
            let tone = 0.50 * (2.0 * std::f32::consts::PI * f0 * t).sin()
                + 0.30 * (2.0 * std::f32::consts::PI * 2.0 * f0 * t).sin()
                + 0.20 * (2.0 * std::f32::consts::PI * 3.0 * f0 * t).sin()
                + 0.12 * (2.0 * std::f32::consts::PI * 4.0 * f0 * t).sin();
            sig[idx + j] += 0.45 * tone * env;
        }
        pos += step_sec;
        step += 1;
    }
    sig
}

#[test]
fn v110_targeted_calibration_and_determinism() {
    let sr = 22050;
    let engine = MusicFeatureEngine::new();

    // 1. 30-second rhythmic preview with stable tempo
    let stable_30s = synthetic::make_4_4_backbeat(118.0, 30.0, sr);
    let a_stable = engine
        .analyze_samples_with_diagnostics(&stable_30s, sr)
        .unwrap();
    let a_stable_2 = engine
        .analyze_samples_with_diagnostics(&stable_30s, sr)
        .unwrap();
    assert_eq!(a_stable, a_stable_2, "must be bitwise deterministic");
    assert!(
        (a_stable.features.bpm - 118.0).abs() <= 3.5,
        "got={}",
        a_stable.features.bpm
    );
    assert!(a_stable.features.danceability > 0.65);

    // 2. 30-second preview containing a rhythmic break
    let break_30s = make_30s_with_break(112.0, sr);
    let a_break = engine
        .analyze_samples_with_diagnostics(&break_30s, sr)
        .unwrap();
    assert!(
        (a_break.features.bpm - 112.0).abs() <= 4.0,
        "break_30s should preserve 112 BPM, got={} reason={}",
        a_break.features.bpm,
        a_break.diagnostics.tempo.reliability_reason
    );
    assert!(a_break.features.danceability > 0.50);

    // 3. Half-time / double-time trap/rap (95 BPM kick/snare + 190/380 hats)
    let trap_95 = make_95_trap_halftime(sr);
    let f_trap = engine.analyze_samples(&trap_95, sr).unwrap();
    assert!(
        (f_trap.bpm - 95.0).abs() <= 4.5,
        "95 BPM trap with dense hats should not jump to 190, got={}",
        f_trap.bpm
    );

    // 4. Genuine high-tempo material (184 BPM 4/4 backbeat)
    let fast_184 = synthetic::make_4_4_backbeat(184.0, 30.0, sr);
    let f_fast = engine.analyze_samples(&fast_184, sr).unwrap();
    assert!(
        (f_fast.bpm - 184.0).abs() <= 5.0,
        "genuine 184 BPM should stay ~184, got={}",
        f_fast.bpm
    );

    // 5. Dense hi-hat subdivisions at 76 BPM
    let sub_76 = synthetic::make_subdivided_rhythm(76.0, 30.0, sr, 4, 0.35);
    let f_sub76 = engine.analyze_samples(&sub_76, sr).unwrap();
    assert!(
        (f_sub76.bpm - 76.0).abs() <= 4.0,
        "76 BPM with 16th hats should stay ~76, got={}",
        f_sub76.bpm
    );

    // 6. Low-energy rhythmic material (quiet 108 BPM)
    let quiet_rhythm: Vec<f32> = synthetic::make_4_4_backbeat(108.0, 20.0, sr)
        .into_iter()
        .map(|s| s * 0.15)
        .collect();
    let a_qr = engine
        .analyze_samples_with_diagnostics(&quiet_rhythm, sr)
        .unwrap();
    let f_qr = a_qr.features;
    assert!(
        (f_qr.bpm - 108.0).abs() <= 3.5,
        "quiet_rhythm got={} diag={:?}",
        f_qr.bpm,
        a_qr.diagnostics
    );
    assert!(f_qr.danceability > 0.55);

    // 7. Non-rhythmic material (ambient drone & white noise)
    let drone = synthetic::make_ambient_drone(20.0, sr);
    let noise = synthetic::make_white_noise(20.0, sr, 0.25, 101);
    let a_drone = engine.analyze_samples_with_diagnostics(&drone, sr).unwrap();
    let f_drone = a_drone.features;
    let a_noise = engine.analyze_samples_with_diagnostics(&noise, sr).unwrap();
    let f_noise = a_noise.features;
    assert_eq!(f_drone.bpm, 0.0, "drone diag={:?}", a_drone.diagnostics);
    assert_eq!(f_noise.bpm, 0.0, "noise diag={:?}", a_noise.diagnostics);
    assert!(f_drone.danceability < 0.30);
    assert!(f_noise.danceability < 0.35);

    // 8. Danceability continuity on uncertain-tempo rhythmic shift (85 -> 135 BPM)
    let mut shift = synthetic::make_4_4_backbeat(85.0, 15.0, sr);
    shift.extend_from_slice(&synthetic::make_4_4_backbeat(135.0, 15.0, sr));
    let a_shift = engine.analyze_samples_with_diagnostics(&shift, sr).unwrap();
    assert_eq!(
        a_shift.features.bpm, 0.0,
        "shift diag={:?}",
        a_shift.diagnostics
    );
    assert!(
        a_shift.features.danceability > 0.30,
        "rhythmic shift should not collapse danceability via 0.35x cliff, got={}",
        a_shift.features.danceability
    );
    assert!(a_shift.diagnostics.tempo.raw_bpm_candidate > 0.0);
    assert!(a_shift.diagnostics.tempo.continuous_confidence > 0.0);

    // 9. Acoustic energetic material vs loud mastered low-intensity pad
    let ac_bright = make_energetic_bright_acoustic(sr);
    let loud_ballad = make_loud_compressed_ballad(sr);
    let elec_drop = synthetic::make_compressed_electronic(16.0, sr, 128.0);
    let f_ac = engine.analyze_samples(&ac_bright, sr).unwrap();
    let f_bal = engine.analyze_samples(&loud_ballad, sr).unwrap();
    let f_elec = engine.analyze_samples(&elec_drop, sr).unwrap();

    assert!(
        f_ac.acousticness > 0.60,
        "energetic bright acoustic should remain acoustic, got={}",
        f_ac.acousticness
    );
    assert!(
        f_elec.energy > f_bal.energy,
        "intense electronic ({}) should exceed loud static ballad ({})",
        f_elec.energy,
        f_bal.energy
    );
    assert!(
        f_bal.energy < 0.45,
        "loud static ballad should not saturate energy, got={}",
        f_bal.energy
    );
}
