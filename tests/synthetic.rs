#![allow(clippy::needless_range_loop)]
#![allow(dead_code)]

use std::f32::consts::PI;

pub fn make_sine(freq: f32, dur_sec: f32, sr: u32, amp: f32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / sr as f32;
            amp * (2.0 * PI * freq * t).sin()
        })
        .collect()
}

pub fn make_chord(freqs: &[f32], dur_sec: f32, sr: u32, amp: f32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let scale = amp / freqs.len().max(1) as f32;
    (0..n)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let sum: f32 = freqs.iter().map(|&f| (2.0 * PI * f * t).sin()).sum();
            sum * scale
        })
        .collect()
}

pub fn make_metronome(bpm: f32, dur_sec: f32, sr: u32, syncopated: bool) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let interval = 60.0 / bpm;
    let click_len = (0.035 * sr as f32) as usize;

    let mut click = Vec::with_capacity(click_len);
    for i in 0..click_len {
        let t = i as f32 / sr as f32;
        let kick = (2.0 * PI * 90.0 * t).sin() * (-t * 60.0).exp();
        let hat = 0.25 * (2.0 * PI * 2500.0 * t).sin() * (-t * 120.0).exp();
        click.push(kick + hat);
    }

    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + click_len);
        let w = if !syncopated || step % 2 == 0 {
            1.0
        } else {
            0.65
        };
        for j in 0..(end - idx) {
            sig[idx + j] += w * click[j];
        }
        pos += interval;
        step += 1;
    }
    sig
}

/// Alt-bölümlü ritim (ör. 8'lik hi-hat veya 6/8 üçlemeli vuruş).
pub fn make_subdivided_rhythm(
    bpm: f32,
    dur_sec: f32,
    sr: u32,
    subdiv_mult: usize,
    subdiv_amp: f32,
) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let step_int = 60.0 / (bpm * subdiv_mult.max(1) as f32);
    let click_len = (0.035 * sr as f32) as usize;

    let mut kick = Vec::with_capacity(click_len);
    let mut hat = Vec::with_capacity(click_len);
    for i in 0..click_len {
        let t = i as f32 / sr as f32;
        kick.push(
            (2.0 * PI * 90.0 * t).sin() * (-t * 60.0).exp()
                + 0.25 * (2.0 * PI * 2500.0 * t).sin() * (-t * 120.0).exp(),
        );
        hat.push(0.5 * (2.0 * PI * 5000.0 * t).sin() * (-t * 150.0).exp());
    }

    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + click_len);
        let src = if step % subdiv_mult.max(1) == 0 {
            &kick
        } else {
            &hat
        };
        let w = if step % subdiv_mult.max(1) == 0 {
            1.0
        } else {
            subdiv_amp
        };
        for j in 0..(end - idx) {
            sig[idx + j] += w * src[j];
        }
        pos += step_int;
        step += 1;
    }
    sig
}

/// Senkoplu sentetik ritim: vuruşta kick, 1.5 ve 3.5 vuruşta aksanlı off-beat snare/hat.
pub fn make_syncopated_groove(bpm: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let eighth = 60.0 / (bpm * 2.0);
    let click_len = (0.04 * sr as f32) as usize;

    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + click_len);
        let beat_slot = step % 8; // 4/4 ölçüde 8 sekizlik
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            if beat_slot == 0 || beat_slot == 4 {
                sig[idx + j] += (2.0 * PI * 80.0 * t).sin() * (-t * 50.0).exp();
            } else if beat_slot == 3 || beat_slot == 7 {
                sig[idx + j] += 0.75 * (2.0 * PI * 1800.0 * t).sin() * (-t * 90.0).exp();
            } else if beat_slot % 2 == 1 {
                sig[idx + j] += 0.25 * (2.0 * PI * 4500.0 * t).sin() * (-t * 140.0).exp();
            }
        }
        pos += eighth;
        step += 1;
    }
    sig
}

/// Düzensiz perküsyon (deterministik PRNG ile rastgele aralıklı vuruşlar).
pub fn make_irregular_percussion(dur_sec: f32, sr: u32, seed: u64) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let click_len = (0.035 * sr as f32) as usize;
    let mut state = seed;
    let mut next_u01 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) as f32
    };

    let mut pos = 0.1_f32;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + click_len);
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            sig[idx + j] += (2.0 * PI * 110.0 * t).sin() * (-t * 70.0).exp();
        }
        pos += 0.18 + 0.65 * next_u01();
    }
    sig
}

/// Yavaş akışkan ambient drone (ritimsiz).
pub fn make_ambient_drone(dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    (0..n)
        .map(|i| {
            let t = i as f32 / sr as f32;
            let env = 0.5 + 0.3 * (2.0 * PI * 0.15 * t).sin();
            0.2 * env * ((2.0 * PI * 110.0 * t).sin() + 0.5 * (2.0 * PI * 165.0 * t).sin())
        })
        .collect()
}

pub fn make_white_noise(dur_sec: f32, sr: u32, amp: f32, seed: u64) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut state = seed;
    let mut next_u01 = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };

    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u01().max(1e-12);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32 * amp);
        if out.len() < n {
            out.push((r * theta.sin()) as f32 * amp);
        }
    }
    out
}

/// Doğal akustik gitar benzeri sinyal: geniş dinamik aralık, sub-bas yok, dik tiz düşüşü.
pub fn make_acoustic_plucked(dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    for sec in 0..(dur_sec as usize) {
        let start = sec * sr as usize;
        for i in start..n {
            let tt = (i - start) as f32 / sr as f32;
            let env = (-tt * 2.2).exp();
            let tone = 0.6 * (2.0 * PI * 196.0 * tt).sin()
                + 0.25 * (2.0 * PI * 392.0 * tt).sin()
                + 0.1 * (2.0 * PI * 588.0 * tt).sin();
            sig[i] += 0.4 * tone * env;
        }
    }
    sig
}

/// Yoğun sıkıştırılmış elektronik/pop sinyali: 55 Hz sub-bas, parlak tizler, tanh brickwall kompresyon.
pub fn make_compressed_electronic(dur_sec: f32, sr: u32, bpm: f32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = Vec::with_capacity(n);
    let noise = make_white_noise(dur_sec, sr, 0.35, 7);
    let beat_int = 60.0 / bpm;

    for i in 0..n {
        let t = i as f32 / sr as f32;
        let sub = 0.6 * (2.0 * PI * 55.0 * t).sin();
        let synth = 0.3
            * ((2.0 * PI * 220.0 * t).sin()
                + 0.5 * (2.0 * PI * 440.0 * t).sin()
                + 0.4 * (2.0 * PI * 1320.0 * t).sin()
                + 0.3 * (2.0 * PI * 4400.0 * t).sin());
        let phase_in_eighth = (t % (beat_int * 0.5)) / 0.006;
        let hat = noise[i] * (-phase_in_eighth).exp();
        sig.push((2.5 * (sub + synth + hat)).tanh() * 0.7);
    }
    sig
}

/// 4/4 backbeat (kick 1&3, snare 2&4, 8'lik hi-hat) — açık ground-truth BPM.
pub fn make_4_4_backbeat(bpm: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let eighth = 60.0 / (bpm * 2.0);
    let hit_len = (0.045 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        let slot = step % 8;
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            if slot == 0 || slot == 4 {
                sig[idx + j] += 0.90 * (2.0 * PI * 75.0 * t).sin() * (-t * 45.0).exp();
            } else if slot == 2 || slot == 6 {
                sig[idx + j] += 0.70 * (2.0 * PI * 220.0 * t).sin() * (-t * 55.0).exp()
                    + 0.35 * (2.0 * PI * 1900.0 * t).sin() * (-t * 95.0).exp();
            }
            if slot % 2 == 1 {
                sig[idx + j] += 0.22 * (2.0 * PI * 5200.0 * t).sin() * (-t * 150.0).exp();
            }
        }
        pos += eighth;
        step += 1;
    }
    sig
}

/// 3/4 vals ölçüsü: 1. vuruş güçlü bas+akor, 2. ve 3. vuruş daha hafif orta-tiz eşlik.
/// Ground-truth BPM = dörtlük vuruş hızı (`bpm`).
pub fn make_waltz_3_4(bpm: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let beat_int = 60.0 / bpm;
    let hit_len = (0.12 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    let mut beat = 0usize;
    while pos < dur_sec - 0.12 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        let is_downbeat = beat % 3 == 0;
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            if is_downbeat {
                sig[idx + j] += 0.85 * (2.0 * PI * 98.0 * t).sin() * (-t * 28.0).exp();
            } else {
                sig[idx + j] += 0.38
                    * ((2.0 * PI * 293.66 * t).sin() + 0.6 * (2.0 * PI * 440.0 * t).sin())
                    * (-t * 38.0).exp();
            }
        }
        pos += beat_int;
        beat += 1;
    }
    sig
}

/// 6/8 bileşik ikili ölçü: ana vuruş noktalı dörtlük (`bpm`), her vuruşta 3 sekizlik alt-bölüm.
/// 1. vuruş güçlü bas, 4. sekizlik (2. ana vuruş) orta bas-trampet, ara sekizlikler hafif.
pub fn make_compound_6_8(bpm: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let eighth = 60.0 / (bpm * 3.0);
    let hit_len = (0.045 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        let slot = step % 6;
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            if slot == 0 {
                sig[idx + j] += 0.90 * (2.0 * PI * 82.0 * t).sin() * (-t * 45.0).exp();
            } else if slot == 3 {
                sig[idx + j] += 0.72 * (2.0 * PI * 140.0 * t).sin() * (-t * 50.0).exp();
            } else {
                sig[idx + j] += 0.25 * (2.0 * PI * 3200.0 * t).sin() * (-t * 130.0).exp();
            }
        }
        pos += eighth;
        step += 1;
    }
    sig
}

/// Sıkıştırılmış pad altında half-time feel: ana nabız `bpm` (ör. 76 BPM kick-snare),
/// üzerinde 2x/4x hi-hat ve sürekli synth pad (RMS kontrastını düzleştirir).
pub fn make_compressed_halftime(bpm: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let sixteenth = 60.0 / (bpm * 4.0);
    let hit_len = (0.035 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        let slot = step % 8; // 2 ana vuruş = 8 onaltılık
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            if slot == 0 {
                sig[idx + j] += 0.95 * (2.0 * PI * 65.0 * t).sin() * (-t * 40.0).exp();
            } else if slot == 4 {
                sig[idx + j] += 0.85 * (2.0 * PI * 210.0 * t).sin() * (-t * 55.0).exp();
            } else if slot % 2 == 0 {
                sig[idx + j] += 0.30 * (2.0 * PI * 5000.0 * t).sin() * (-t * 150.0).exp();
            }
        }
        pos += sixteenth;
        step += 1;
    }
    // Sürekli synth pad + yumuşak brickwall sınırlama
    for (i, s) in sig.iter_mut().enumerate() {
        let t = i as f32 / sr as f32;
        let pad = 0.35 * (2.0 * PI * 110.0 * t).sin() + 0.25 * (2.0 * PI * 220.0 * t).sin();
        *s = (2.2 * (*s + pad)).tanh() * 0.75;
    }
    sig
}

/// Rubato ritim: nominal `bpm` etrafında sinüsoidal tempo esnemesi (±%8).
pub fn make_rubato_beat(bpm: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let hit_len = (0.045 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        let w = if step % 2 == 0 { 0.9 } else { 0.65 };
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            sig[idx + j] += w * (2.0 * PI * 110.0 * t).sin() * (-t * 55.0).exp();
        }
        let local_bpm = bpm * (1.0 + 0.08 * (2.0 * PI * pos / 7.5).sin());
        pos += 60.0 / local_bpm;
        step += 1;
    }
    sig
}

/// Kademeli tempo artışı (accelerando): `bpm_start` -> `bpm_end` doğrusal geçiş.
pub fn make_accelerando_beat(bpm_start: f32, bpm_end: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let hit_len = (0.040 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            sig[idx + j] += 0.85 * (2.0 * PI * 105.0 * t).sin() * (-t * 55.0).exp();
        }
        let alpha = (pos / dur_sec).clamp(0.0, 1.0);
        let local_bpm = bpm_start + alpha * (bpm_end - bpm_start);
        pos += 60.0 / local_bpm;
    }
    sig
}

/// Zayıf perküsyonlu / yumuşak atak klasik motif (`bpm` vuruşlu legato nota dizisi).
pub fn make_soft_classical_beat(bpm: f32, dur_sec: f32, sr: u32) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let beat_int = 60.0 / bpm;
    let notes = [261.63_f32, 329.63, 392.00, 329.63];
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.1 {
        let idx = (pos * sr as f32) as usize;
        let note_len = ((beat_int * 0.95) * sr as f32) as usize;
        let end = n.min(idx + note_len);
        let f0 = notes[step % notes.len()];
        let amp = if step % 4 == 0 { 0.45 } else { 0.28 };
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            // Yumuşak yaylı/piyano atağı (35 ms yükselme)
            let env = (1.0 - (-t * 28.0).exp()) * (-t * 3.5).exp();
            sig[idx + j] +=
                amp * env * ((2.0 * PI * f0 * t).sin() + 0.35 * (2.0 * PI * 2.0 * f0 * t).sin());
        }
        pos += beat_int;
        step += 1;
    }
    sig
}

/// Özelleştirilebilir kick/snare genlik oranlı 4/4 backbeat (davul dengesi genellemesi testi).
pub fn make_4_4_custom_balance(
    bpm: f32,
    dur_sec: f32,
    sr: u32,
    kick_amp: f32,
    snare_amp: f32,
    sub_bass_amp: f32,
) -> Vec<f32> {
    let n = (sr as f32 * dur_sec) as usize;
    let mut sig = vec![0.0_f32; n];
    let eighth = 60.0 / (bpm * 2.0);
    let hit_len = (0.045 * sr as f32) as usize;
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < dur_sec - 0.05 {
        let idx = (pos * sr as f32) as usize;
        let end = n.min(idx + hit_len);
        let slot = step % 8;
        for j in 0..(end - idx) {
            let t = j as f32 / sr as f32;
            if slot == 0 || slot == 4 {
                sig[idx + j] += kick_amp * (2.0 * PI * 75.0 * t).sin() * (-t * 45.0).exp();
            } else if slot == 2 || slot == 6 {
                sig[idx + j] += snare_amp
                    * (0.75 * (2.0 * PI * 220.0 * t).sin() * (-t * 55.0).exp()
                        + 0.40 * (2.0 * PI * 1900.0 * t).sin() * (-t * 95.0).exp());
            }
            if slot % 2 == 1 {
                sig[idx + j] += 0.20 * (2.0 * PI * 5200.0 * t).sin() * (-t * 150.0).exp();
            }
        }
        pos += eighth;
        step += 1;
    }
    if sub_bass_amp > 0.0 {
        for (i, s) in sig.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s = (*s + sub_bass_amp * (2.0 * PI * 55.0 * t).sin()).clamp(-0.98, 0.98);
        }
    }
    sig
}
