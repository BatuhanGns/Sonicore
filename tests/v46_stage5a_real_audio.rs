use std::path::Path;

use sonicore::features::bpm::analyze_tempo_with_rms;
use sonicore::streaming::{
    collect_pass1_from_chunks, collect_pass2_from_chunks, probe_sample_rate, stream_decode_mono,
};
use sonicore::Result;

#[test]
fn v46_stage5a_real_audio_dp_diagnostics() {
    let dir = Path::new("test_audio");
    if !dir.exists() {
        println!("test_audio/ not present; skipping.");
        return;
    }

    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .collect();
    entries.sort_by_key(|e| e.file_name());

    let target_sr = 22050_u32;
    let n_fft = 2048_usize;
    let hop_length = 512_usize;

    println!(
        "{:<42} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>6} | {:>5}",
        "file", "bpm", "pulse", "reg", "phase", "offb", "stab", "fluxD", "confB", "rel"
    );

    for e in &entries {
        let path = e.path();
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("?")
            .to_string();
        let src_sr = probe_sample_rate(&path).expect("probe sr");
        let mut stream_source = |on_chunk: &mut dyn FnMut(&[f64]) -> Result<()>| -> Result<()> {
            stream_decode_mono(&path, |chunk| on_chunk(chunk))?;
            Ok(())
        };

        let p1 =
            collect_pass1_from_chunks(&mut stream_source, src_sr, target_sr, n_fft, hop_length)
                .expect("p1");
        let p2 = collect_pass2_from_chunks(
            &mut stream_source,
            src_sr,
            target_sr,
            n_fft,
            hop_length,
            &p1,
        )
        .expect("p2");

        let mut tempo = analyze_tempo_with_rms(
            &p2.onset_env,
            Some(&p1.rms_frames),
            target_sr,
            hop_length,
            60.0,
            200.0,
        );
        let n_freqs = p1.n_freqs.max(1);
        let env_max = p2.onset_env.iter().copied().fold(0.0_f64, f64::max);
        let flux_density = env_max / n_freqs as f64;
        if tempo.is_reliable && flux_density < 0.015 {
            tempo.is_reliable = false;
            tempo.bpm = 0.0;
            tempo.bpm_confidence = 0.0;
        }

        let short_name: String = fname.chars().take(42).collect();
        println!(
            "{:<42} | {:>6.2} | {:>6.4} | {:>6.4} | {:>6.4} | {:>6.4} | {:>6.4} | {:>7.4} | {:>6.4} | {:>5}",
            short_name,
            tempo.bpm,
            tempo.pulse_clarity,
            tempo.beat_regularity,
            tempo.beat_phase_consistency,
            tempo.offbeat_energy_ratio,
            tempo.tempo_stability,
            flux_density,
            tempo.bpm_confidence,
            tempo.is_reliable
        );
    }
}
