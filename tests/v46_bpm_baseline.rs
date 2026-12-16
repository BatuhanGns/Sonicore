#[path = "synthetic.rs"]
mod synthetic;

use std::time::Instant;

use sonicore::MusicFeatureEngine;

struct BaselineCase {
    name: &'static str,
    category: &'static str,
    expected_bpm: Option<f32>,
    tolerance_bpm: f32,
    interpretation: &'static str,
    signal: Vec<f32>,
}

#[test]
#[allow(clippy::print_literal)]
fn v46_a_synthetic_bpm_baseline_report() {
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
        BaselineCase {
            name: "4_4_backbeat_120",
            category: "4/4 Standart",
            expected_bpm: Some(120.0),
            tolerance_bpm: 3.0,
            interpretation: "Kick 1&3, snare 2&4, 8'lik hi-hat -> 120.0 BPM dörtlük nabız",
            signal: synthetic::make_4_4_backbeat(120.0, 16.0, sr),
        },
        BaselineCase {
            name: "4_4_high_178",
            category: "4/4 Yüksek Tempo",
            expected_bpm: Some(178.0),
            tolerance_bpm: 4.5,
            interpretation: "178.0 BPM hızlı 4/4 backbeat (yarı-tempo 89'a düşmemeli)",
            signal: synthetic::make_4_4_backbeat(178.0, 16.0, sr),
        },
        BaselineCase {
            name: "waltz_3_4_108",
            category: "3/4 Ölçü",
            expected_bpm: Some(108.0),
            tolerance_bpm: 3.5,
            interpretation: "3/4 vals (1. vuruş güçlü bas, 2&3 hafif akor) -> 108.0 BPM",
            signal: synthetic::make_waltz_3_4(108.0, 16.0, sr),
        },
        BaselineCase {
            name: "compound_6_8_96",
            category: "6/8 Bileşik Ölçü",
            expected_bpm: Some(96.0),
            tolerance_bpm: 3.5,
            interpretation: "6/8 noktalı dörtlük 96.0 BPM (her ana vuruşta 3 sekizlik alt-bölüm)",
            signal: synthetic::make_compound_6_8(96.0, 16.0, sr),
        },
        BaselineCase {
            name: "syncopated_115",
            category: "Senkoplu 4/4",
            expected_bpm: Some(115.0),
            tolerance_bpm: 3.5,
            interpretation: "Off-beat aksanlı 4/4 funk/groove -> 115.0 BPM",
            signal: synthetic::make_syncopated_groove(115.0, 16.0, sr),
        },
        BaselineCase {
            name: "compressed_halftime_76",
            category: "Half-Time + Pad",
            expected_bpm: Some(76.0),
            tolerance_bpm: 3.5,
            interpretation:
                "76.0 BPM kick-snare + 152 BPM hi-hat + sürekli sıkıştırılmış synth pad",
            signal: synthetic::make_compressed_halftime(76.0, 16.0, sr),
        },
        BaselineCase {
            name: "doubletime_160",
            category: "Double-Time",
            expected_bpm: Some(160.0),
            tolerance_bpm: 4.0,
            interpretation: "160.0 BPM sürükleyici kick-snare-hat (80 BPM'e düşmemeli)",
            signal: synthetic::make_4_4_backbeat(160.0, 16.0, sr),
        },
        BaselineCase {
            name: "arpeggio_75",
            category: "Arpej / Alt-bölüm",
            expected_bpm: Some(75.0),
            tolerance_bpm: 4.0,
            interpretation: "75.0 BPM temel akor nabzı + 300 BPM 16'lık arpej",
            signal: arp_75,
        },
        BaselineCase {
            name: "rubato_100",
            category: "Rubato (±%8)",
            expected_bpm: Some(100.0),
            tolerance_bpm: 8.0,
            interpretation: "100.0 BPM nominal (±%8 sinüsoidal tempo esnemesi, [92..108])",
            signal: synthetic::make_rubato_beat(100.0, 18.0, sr),
        },
        BaselineCase {
            name: "accelerando_90_126",
            category: "Kademeli Değişim",
            expected_bpm: Some(108.0),
            tolerance_bpm: 18.0,
            interpretation:
                "90->126 BPM doğrusal hızlanma (orta nokta ~108 BPM; tek sabit BPM yok)",
            signal: synthetic::make_accelerando_beat(90.0, 126.0, 18.0, sr),
        },
        BaselineCase {
            name: "multisection_92_132",
            category: "Çok Bölümlü",
            expected_bpm: None,
            tolerance_bpm: 0.0,
            interpretation: "10s @ 92 BPM + 10s @ 132 BPM -> tek sabit tempo yok (0.0 beklenir)",
            signal: shift_92_132,
        },
        BaselineCase {
            name: "soft_classical_88",
            category: "Zayıf Perküsyon",
            expected_bpm: Some(88.0),
            tolerance_bpm: 4.0,
            interpretation: "88.0 BPM yumuşak atak klasik legato motif (perküsyon yok)",
            signal: synthetic::make_soft_classical_beat(88.0, 16.0, sr),
        },
        BaselineCase {
            name: "ambient_single_click",
            category: "Ambient + Tek Darbe",
            expected_bpm: None,
            tolerance_bpm: 0.0,
            interpretation:
                "16s ritimsiz ambient drone + t=8s tek darbe -> ölçülemez (0.0 beklenir)",
            signal: ambient_click,
        },
    ];

    let t0 = Instant::now();
    println!("\n=== V4.6-A SENTETİK BPM & DANCEABILITY BAZ ÇİZGİSİ (V4.5-B MOTORU) ===");
    println!(
        "{:<24} | {:<17} | {:>7} | {:>7} | {:>7} | {:>4} | {:>7} | {:>7} | {:>7} | {}",
        "Senaryo",
        "Kategori",
        "Beklenen",
        "Tahmin",
        "MutlakH",
        "Güv",
        "ConfBPM",
        "Dance",
        "ConfDnc",
        "Durum"
    );
    println!("{}", "-".repeat(120));

    for c in &cases {
        let res = engine
            .analyze_samples_with_confidence(&c.signal, sr)
            .expect("analysis failed");
        let f = res.features;
        let conf = res.confidences;
        assert!(f.bpm.is_finite() && conf.bpm.is_finite() && f.danceability.is_finite());

        let (exp_str, err_str, status) = match c.expected_bpm {
            Some(exp) => {
                let err = (f.bpm - exp).abs();
                let ok = f.bpm > 0.0 && err <= c.tolerance_bpm;
                (
                    format!("{exp:.1}"),
                    format!("{err:.2}"),
                    if ok { "PASS" } else { "FAIL" },
                )
            }
            None => {
                let ok = f.bpm == 0.0;
                (
                    "0.0(N/A)".to_string(),
                    if f.bpm == 0.0 {
                        "0.00".to_string()
                    } else {
                        format!("{:.2}", f.bpm)
                    },
                    if ok { "PASS" } else { "FAIL" },
                )
            }
        };

        println!(
            "{:<24} | {:<17} | {:>7} | {:>7.2} | {:>7} | {:>4} | {:>7.4} | {:>7.4} | {:>7.4} | {} ({})",
            c.name,
            c.category,
            exp_str,
            f.bpm,
            err_str,
            if f.bpm > 0.0 { "evet" } else { "hayr" },
            conf.bpm,
            f.danceability,
            conf.danceability,
            status,
            c.interpretation
        );
    }
    println!("Toplam analiz süresi: {:.3}s\n", t0.elapsed().as_secs_f64());
}
