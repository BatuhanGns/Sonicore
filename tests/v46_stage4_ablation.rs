#[path = "synthetic.rs"]
mod synthetic;

use sonicore::dsp::hpss::{hpss, hpss_feature_summaries};
use sonicore::dsp::onset::compute_onset_envelope;
use sonicore::dsp::stft::{compute_rms, compute_spectral_summaries, compute_stft_mag};
use sonicore::features::bpm::{analyze_tempo_with_rms, TempoAnalysis};
use sonicore::features::danceability::compute_danceability_with_summaries;
use sonicore::MusicFeatureEngine;

struct EvalCase {
    name: &'static str,
    group: &'static str,
    expected_bpm: Option<f32>,
    tolerance: f32,
    signal: Vec<f32>,
}

fn extract_tempo_and_power(signal: &[f32], sr: u32) -> (TempoAnalysis, f64, f64, usize, f64) {
    let n_fft = 2048;
    let hop_length = 512;
    let f64_s: Vec<f64> = signal.iter().map(|&v| v as f64).collect();
    let rms_frames = compute_rms(&f64_s, n_fft, hop_length);
    let (s_mag, freqs) = compute_stft_mag(&f64_s, sr, n_fft, hop_length);
    let n_freqs = s_mag.nrows();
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
    let env_max = onset_env.iter().copied().fold(0.0_f64, f64::max);
    let flux_density = env_max / n_freqs.max(1) as f64;

    let spec = compute_spectral_summaries(&s_mag_norm, &freqs);
    let hpss_sum = hpss_feature_summaries(&s_mag_norm, &freqs, 17, 17, 2.0, 10.0);
    let tempo = analyze_tempo_with_rms(&onset_env, Some(&rms_frames), sr, hop_length, 60.0, 200.0);
    (
        tempo,
        spec.total_power,
        hpss_sum.bass_perc_power,
        n_freqs,
        flux_density,
    )
}

fn pearson_r(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() < 3 || xs.len() != ys.len() {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let den = (dx2 * dy2).sqrt();
    if den > 1e-12 {
        num / den
    } else {
        0.0
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = q * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[test]
fn v46_stage4_ablation_and_diagnostics() {
    let sr = 22050_u32;
    let engine = MusicFeatureEngine::new();

    let mut ambient_click = synthetic::make_ambient_drone(16.0, sr);
    let click_start = (8.0 * sr as f32) as usize;
    for j in 0..(0.03 * sr as f32) as usize {
        let t = j as f32 / sr as f32;
        ambient_click[click_start + j] +=
            0.9 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin() * (-t * 100.0).exp();
    }

    let mut shift_92_132 = synthetic::make_4_4_backbeat(92.0, 10.0, sr);
    shift_92_132.extend_from_slice(&synthetic::make_4_4_backbeat(132.0, 10.0, sr));

    let mut arp_75 = vec![0.0_f32; (12.0 * sr as f32) as usize];
    let sixteenth = 60.0 / (75.0 * 4.0);
    let arp_notes = [
        130.81_f32, 196.00, 261.63, 329.63, 392.00, 329.63, 261.63, 196.00,
    ];
    let mut pos = 0.0_f32;
    let mut step = 0usize;
    while pos < 11.9 {
        let idx = (pos * sr as f32) as usize;
        let amp = if step % 4 == 0 { 0.70 } else { 0.22 };
        let f0 = arp_notes[step % arp_notes.len()];
        let len = ((0.18 * sr as f32) as usize).min(arp_75.len() - idx);
        for j in 0..len {
            let t = j as f32 / sr as f32;
            arp_75[idx + j] +=
                amp * (2.0 * std::f32::consts::PI * f0 * t).sin() * (-t * 14.0).exp();
        }
        pos += sixteenth;
        step += 1;
    }

    let cases = vec![
        EvalCase {
            name: "4_4_backbeat_120",
            group: "steady",
            expected_bpm: Some(120.0),
            tolerance: 3.0,
            signal: synthetic::make_4_4_backbeat(120.0, 16.0, sr),
        },
        EvalCase {
            name: "4_4_high_178",
            group: "steady",
            expected_bpm: Some(178.0),
            tolerance: 4.5,
            signal: synthetic::make_4_4_backbeat(178.0, 16.0, sr),
        },
        EvalCase {
            name: "waltz_3_4_108",
            group: "steady",
            expected_bpm: Some(108.0),
            tolerance: 3.5,
            signal: synthetic::make_waltz_3_4(108.0, 16.0, sr),
        },
        EvalCase {
            name: "compound_6_8_96",
            group: "subdivision",
            expected_bpm: Some(96.0),
            tolerance: 3.5,
            signal: synthetic::make_compound_6_8(96.0, 16.0, sr),
        },
        EvalCase {
            name: "syncopated_115",
            group: "syncopated",
            expected_bpm: Some(115.0),
            tolerance: 3.5,
            signal: synthetic::make_syncopated_groove(115.0, 16.0, sr),
        },
        EvalCase {
            name: "compressed_halftime_76",
            group: "steady",
            expected_bpm: Some(76.0),
            tolerance: 3.5,
            signal: synthetic::make_compressed_halftime(76.0, 16.0, sr),
        },
        EvalCase {
            name: "doubletime_160",
            group: "steady",
            expected_bpm: Some(160.0),
            tolerance: 4.0,
            signal: synthetic::make_4_4_backbeat(160.0, 16.0, sr),
        },
        EvalCase {
            name: "arpeggio_75",
            group: "subdivision",
            expected_bpm: Some(75.0),
            tolerance: 3.0,
            signal: arp_75,
        },
        EvalCase {
            name: "soft_classical_88",
            group: "steady",
            expected_bpm: Some(88.0),
            tolerance: 3.5,
            signal: synthetic::make_soft_classical_beat(88.0, 16.0, sr),
        },
        EvalCase {
            name: "rubato_100",
            group: "tempo_shift",
            expected_bpm: Some(100.0),
            tolerance: 10.0,
            signal: synthetic::make_rubato_beat(100.0, 18.0, sr),
        },
        EvalCase {
            name: "accelerando_90_126",
            group: "tempo_shift",
            expected_bpm: Some(108.0),
            tolerance: 18.0,
            signal: synthetic::make_accelerando_beat(90.0, 126.0, 18.0, sr),
        },
        EvalCase {
            name: "multisection_92_132",
            group: "non_steady",
            expected_bpm: None,
            tolerance: 0.0,
            signal: shift_92_132,
        },
        EvalCase {
            name: "ambient_single_click",
            group: "non_rhythmic",
            expected_bpm: None,
            tolerance: 0.0,
            signal: ambient_click,
        },
        EvalCase {
            name: "subdiv_120_8th_hihat",
            group: "subdivision",
            expected_bpm: Some(120.0),
            tolerance: 3.0,
            signal: synthetic::make_subdivided_rhythm(120.0, 14.0, sr, 2, 0.30),
        },
        EvalCase {
            name: "subdiv_120_16th_hihat",
            group: "subdivision",
            expected_bpm: Some(120.0),
            tolerance: 3.0,
            signal: synthetic::make_subdivided_rhythm(120.0, 14.0, sr, 4, 0.30),
        },
        EvalCase {
            name: "subdiv_70_16th_hihat",
            group: "subdivision",
            expected_bpm: Some(70.0),
            tolerance: 3.0,
            signal: synthetic::make_subdivided_rhythm(70.0, 14.0, sr, 4, 0.30),
        },
        EvalCase {
            name: "ambient_drone",
            group: "non_rhythmic",
            expected_bpm: None,
            tolerance: 0.0,
            signal: synthetic::make_ambient_drone(14.0, sr),
        },
        EvalCase {
            name: "irregular_percussion",
            group: "non_rhythmic",
            expected_bpm: None,
            tolerance: 0.0,
            signal: synthetic::make_irregular_percussion(14.0, sr, 42),
        },
        EvalCase {
            name: "white_noise",
            group: "non_rhythmic",
            expected_bpm: None,
            tolerance: 0.0,
            signal: synthetic::make_white_noise(12.0, sr, 0.25, 7),
        },
    ];

    println!("=== STAGE 4 SYNTHETIC EVALUATION (19 SCENARIOS) ===");
    println!(
        "{:<24} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>5}",
        "scenario",
        "engBPM",
        "dirBPM",
        "dance",
        "confB",
        "reg",
        "phase",
        "offb",
        "stab",
        "fluxD",
        "dirRel"
    );

    struct Row {
        name: &'static str,
        group: &'static str,
        expected_bpm: Option<f32>,
        tolerance: f32,
        eng_bpm: f32,
        dance: f32,
        total_power: f64,
        bass_perc_power: f64,
        tempo: TempoAnalysis,
    }

    let mut rows = Vec::new();
    for c in &cases {
        let out = engine
            .analyze_samples_with_confidence(&c.signal, sr)
            .expect("engine ok");
        let (tempo, total_power, bass_perc_power, _nf, flux_density) =
            extract_tempo_and_power(&c.signal, sr);
        println!(
            "{:<24} | {:>6.2} | {:>6.2} | {:>6.4} | {:>6.4} | {:>6.4} | {:>6.4} | {:>6.4} | {:>6.4} | {:>7.4} | {:>5}",
            c.name,
            out.features.bpm,
            tempo.bpm,
            out.features.danceability,
            out.confidences.bpm,
            tempo.beat_regularity,
            tempo.beat_phase_consistency,
            tempo.offbeat_energy_ratio,
            tempo.tempo_stability,
            flux_density,
            tempo.is_reliable
        );
        rows.push(Row {
            name: c.name,
            group: c.group,
            expected_bpm: c.expected_bpm,
            tolerance: c.tolerance,
            eng_bpm: out.features.bpm,
            dance: out.features.danceability,
            total_power,
            bass_perc_power,
            tempo,
        });
    }

    let rel_rows: Vec<&Row> = rows.iter().filter(|r| r.eng_bpm > 0.0).collect();
    let mut regs: Vec<f64> = rel_rows.iter().map(|r| r.tempo.beat_regularity).collect();
    let mut phases: Vec<f64> = rel_rows
        .iter()
        .map(|r| r.tempo.beat_phase_consistency)
        .collect();
    let mut offbs: Vec<f64> = rel_rows
        .iter()
        .map(|r| r.tempo.offbeat_energy_ratio)
        .collect();
    let mut stabs: Vec<f64> = rel_rows.iter().map(|r| r.tempo.tempo_stability).collect();
    let confs: Vec<f64> = rel_rows.iter().map(|r| r.tempo.bpm_confidence).collect();
    let dances: Vec<f64> = rel_rows.iter().map(|r| r.dance as f64).collect();

    println!(
        "\n=== DISTRIBUTIONS ON RELIABLE ENGINE TRACKS (n={}) ===",
        rel_rows.len()
    );
    for (label, v) in [
        ("beat_regularity", &mut regs),
        ("beat_phase_consistency", &mut phases),
        ("offbeat_energy_ratio", &mut offbs),
        ("tempo_stability", &mut stabs),
    ] {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "{:<24}: min={:.4} p25={:.4} med={:.4} p75={:.4} max={:.4}",
            label,
            quantile(v, 0.0),
            quantile(v, 0.25),
            quantile(v, 0.50),
            quantile(v, 0.75),
            quantile(v, 1.0)
        );
    }

    let regs_u: Vec<f64> = rel_rows.iter().map(|r| r.tempo.beat_regularity).collect();
    let phases_u: Vec<f64> = rel_rows
        .iter()
        .map(|r| r.tempo.beat_phase_consistency)
        .collect();
    let offbs_u: Vec<f64> = rel_rows
        .iter()
        .map(|r| r.tempo.offbeat_energy_ratio)
        .collect();
    let stabs_u: Vec<f64> = rel_rows.iter().map(|r| r.tempo.tempo_stability).collect();

    println!("\n=== EXPLORATORY CORRELATIONS (n={}) ===", rel_rows.len());
    println!(
        "r(beat_regularity, bpm_confidence) = {:.4}",
        pearson_r(&regs_u, &confs)
    );
    println!(
        "r(beat_regularity, danceability)   = {:.4}",
        pearson_r(&regs_u, &dances)
    );
    println!(
        "r(beat_phase_cons, danceability)   = {:.4}",
        pearson_r(&phases_u, &dances)
    );
    println!(
        "r(offbeat_ratio, danceability)     = {:.4}",
        pearson_r(&offbs_u, &dances)
    );
    println!(
        "r(tempo_stability, danceability)   = {:.4}",
        pearson_r(&stabs_u, &dances)
    );

    println!("\n=== CONTROLLED ABLATION (A-E) ===");
    #[allow(clippy::type_complexity)]
    let exp_configs: &[(&str, fn(&TempoAnalysis) -> bool)] = &[
        ("A_baseline_v46", |t| t.is_reliable),
        ("B_phase>=0.35", |t| {
            t.is_reliable && t.beat_phase_consistency >= 0.35
        }),
        ("B_phase>=0.50", |t| {
            t.is_reliable && t.beat_phase_consistency >= 0.50
        }),
        ("C_stab>=0.85", |t| {
            t.is_reliable && t.tempo_stability >= 0.85
        }),
        ("C_stab>=0.90", |t| {
            t.is_reliable && t.tempo_stability >= 0.90
        }),
        ("D_offbeat<=0.45", |t| {
            t.is_reliable && t.offbeat_energy_ratio <= 0.45
        }),
        ("E_combined_strict", |t| {
            t.is_reliable
                && t.beat_phase_consistency >= 0.35
                && t.tempo_stability >= 0.85
                && t.offbeat_energy_ratio <= 0.45
        }),
    ];

    for (exp_name, pred) in exp_configs {
        let mut changed = 0usize;
        let mut false_rejects = Vec::new();
        let mut bad_accepted = Vec::new();
        let mut dance_deltas = Vec::new();

        for r in &rows {
            let base_rel = r.eng_bpm > 0.0;
            let new_rel = base_rel && pred(&r.tempo);
            if base_rel != new_rel {
                changed += 1;
            }
            let mut sim_t = r.tempo;
            if !new_rel {
                sim_t.is_reliable = false;
                sim_t.bpm = 0.0;
                sim_t.bpm_confidence = 0.0;
            }
            let new_dance =
                compute_danceability_with_summaries(r.total_power, r.bass_perc_power, &sim_t);
            let dd = new_dance - (r.dance as f64);
            if dd.abs() > 1e-4 {
                dance_deltas.push((r.name, (dd * 10000.0).round() / 10000.0));
            }
            if let Some(exp) = r.expected_bpm {
                let bpm_ok = (r.eng_bpm - exp).abs() <= r.tolerance;
                if bpm_ok && !new_rel {
                    false_rejects.push((r.name, r.group));
                }
                if !bpm_ok && new_rel {
                    bad_accepted.push((r.name, r.eng_bpm, exp));
                }
            } else if new_rel {
                bad_accepted.push((r.name, r.eng_bpm, 0.0));
            }
        }
        println!(
            "{:<20} | changed={} | false_rejects={:?} | bad_accepted={:?} | dance_deltas={:?}",
            exp_name, changed, false_rejects, bad_accepted, dance_deltas
        );
    }

    assert!(!rows.is_empty());
}
