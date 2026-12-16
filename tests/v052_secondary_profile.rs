use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use sonicore::dsp::stft::SpectralSummaries;
use sonicore::error::Result;
use sonicore::features::{
    acousticness::finalize_acousticness, bpm::analyze_tempo_with_rms,
    danceability::compute_danceability_with_summaries, energy::compute_energy_with_summaries,
    valence::compute_valence_with_summaries,
};
use sonicore::streaming::{
    collect_pass1_from_chunks, collect_pass2_from_chunks, probe_sample_rate, stream_decode_mono,
    StreamingResampler, StreamingStftFramer,
};
use sonicore::MusicFeatureEngine;

fn read_proc_status_field(key: &str) -> String {
    if let Ok(f) = File::open("/proc/self/status") {
        let reader = BufReader::new(f);
        for line in reader.lines().map_while(std::result::Result::ok) {
            if let Some(rest) = line.strip_prefix(key) {
                return rest.trim().to_string();
            }
        }
    }
    "N/A".to_string()
}

#[test]
fn v052_secondary_bottleneck_breakdown() {
    let dir = Path::new("test_audio");
    if !dir.exists() {
        eprintln!(
            "SKIPPED: v052_secondary_bottleneck_breakdown requires optional local fixtures in test_audio/ (excluded from packaged source archive)."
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
    let target_sr = engine.sr;
    let n_fft = engine.n_fft;
    let hop = engine.hop_length;

    // Warm-up on first file
    let _ = engine
        .analyze_path_with_confidence(entries[0].path())
        .unwrap();

    println!(
        "[PROC_BEFORE] Threads={} VmHWM={}",
        read_proc_status_field("Threads:"),
        read_proc_status_field("VmHWM:")
    );
    println!(
        "{:<30} | {:>5} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>7} | {:>6}",
        "file",
        "sr",
        "dur_s",
        "1xDec",
        "1xRes",
        "1xSTFT",
        "p1Stat",
        "p2Hpss",
        "bpm_s",
        "tot_s",
        "nFrames",
        "O(N)_MB"
    );

    let mut sum_dec2 = 0.0;
    let mut sum_res2 = 0.0;
    let mut sum_stft2 = 0.0;
    let mut sum_p1stat = 0.0;
    let mut sum_p2hpss = 0.0;
    let mut sum_bpm = 0.0;
    let mut sum_post = 0.0;
    let mut sum_tot = 0.0;

    for e in &entries {
        let p = e.path();
        let fname: String = p
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .chars()
            .take(30)
            .collect();

        // 0. Probe
        let t0 = Instant::now();
        let src_sr = probe_sample_rate(&p).unwrap();
        let dt_probe = t0.elapsed().as_secs_f64();

        // 1. Pure Decode
        let t0 = Instant::now();
        let mut sample_count = 0usize;
        let _ = stream_decode_mono(&p, |ch| {
            sample_count += ch.len();
            Ok(())
        })
        .unwrap();
        let dt_decode = t0.elapsed().as_secs_f64();
        let dur_s = sample_count as f64 / src_sr.max(1) as f64;

        // 2. Decode + Resample
        let t0 = Instant::now();
        let mut resampler = StreamingResampler::new(src_sr, target_sr).unwrap();
        let _ = stream_decode_mono(&p, |ch| resampler.push(ch, &mut |_: &[f64]| Ok(()))).unwrap();
        resampler.finish(&mut |_: &[f64]| Ok(())).unwrap();
        let dt_dec_res = t0.elapsed().as_secs_f64();
        let dt_resample = (dt_dec_res - dt_decode).max(0.0);

        // 3. Decode + Resample + STFT
        let t0 = Instant::now();
        let mut resampler2 = StreamingResampler::new(src_sr, target_sr).unwrap();
        let mut framer = StreamingStftFramer::new(n_fft, hop);
        let mut stft_frames = 0usize;
        let _ = stream_decode_mono(&p, |ch| {
            resampler2.push(ch, |yc| {
                framer.push(yc, |_, _| {
                    stft_frames += 1;
                    Ok(())
                })
            })
        })
        .unwrap();
        resampler2
            .finish(|yc| {
                framer.push(yc, |_, _| {
                    stft_frames += 1;
                    Ok(())
                })
            })
            .unwrap();
        framer
            .finish(|_, _| {
                stft_frames += 1;
                Ok(())
            })
            .unwrap();
        let dt_dec_res_stft = t0.elapsed().as_secs_f64();
        let dt_stft = (dt_dec_res_stft - dt_dec_res).max(0.0);

        // 4. Pass 1 full
        let t0 = Instant::now();
        let p1 = collect_pass1_from_chunks(
            {
                |emit: &mut dyn FnMut(&[f64]) -> Result<()>| {
                    stream_decode_mono(&p, emit).map(|_| ())
                }
            },
            src_sr,
            target_sr,
            n_fft,
            hop,
        )
        .unwrap();
        let dt_p1 = t0.elapsed().as_secs_f64();
        let dt_p1_stat = (dt_p1 - dt_dec_res_stft).max(0.0);

        // 5. Pass 2 full
        let t0 = Instant::now();
        let p2 = collect_pass2_from_chunks(
            {
                |emit: &mut dyn FnMut(&[f64]) -> Result<()>| {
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
        let dt_p2 = t0.elapsed().as_secs_f64();
        let dt_p2_hpss = (dt_p2 - dt_dec_res_stft).max(0.0);

        // 6. BPM + DP
        let t0 = Instant::now();
        let mut tempo_info = analyze_tempo_with_rms(
            &p2.onset_env,
            Some(&p1.rms_frames),
            target_sr,
            hop,
            60.0,
            200.0,
        );
        let n_freqs = p1.n_freqs.max(1);
        let env_max = p2.onset_env.iter().copied().fold(0.0_f64, f64::max);
        if tempo_info.is_reliable && (env_max / n_freqs as f64) < 0.015 {
            tempo_info.is_reliable = false;
            tempo_info.bpm = 0.0;
            tempo_info.bpm_confidence = 0.0;
        }
        let dt_bpm = t0.elapsed().as_secs_f64();

        // 7. Post-Pass2 features
        let t0 = Instant::now();
        let spectral_sum = SpectralSummaries {
            mean_centroid: p2.mean_centroid,
            mean_flatness: p2.mean_flatness,
            total_power: p2.total_power,
            hf_power: p2.hf_power,
        };
        let _ac = p1
            .acoustic_base_opt
            .map(|b| finalize_acousticness(b, p2.harmonic_energy, p2.percussive_energy))
            .unwrap_or(0.0);
        let _en =
            compute_energy_with_summaries(n_freqs, &p1.rms_frames, &p2.onset_env, &spectral_sum);
        let _da = compute_danceability_with_summaries(
            spectral_sum.total_power,
            p2.bass_perc_power,
            &tempo_info,
        );
        let (_va, _) = compute_valence_with_summaries(&p2.chroma, &tempo_info, &spectral_sum);
        let dt_post = t0.elapsed().as_secs_f64();

        // O(n_frames) persistent heap structures across Pass1->Post:
        // rms_frames (8B) + onset_env (8B) + chroma (12*8B) = 112B * n_frames
        let on_bytes = (p1.rms_frames.capacity() + p2.onset_env.capacity() + p2.chroma.len()) * 8;
        let on_mb = on_bytes as f64 / (1024.0 * 1024.0);

        let dt_tot = dt_probe + dt_p1 + dt_p2 + dt_bpm + dt_post;
        sum_dec2 += dt_decode * 2.0;
        sum_res2 += dt_resample * 2.0;
        sum_stft2 += dt_stft * 2.0;
        sum_p1stat += dt_p1_stat;
        sum_p2hpss += dt_p2_hpss;
        sum_bpm += dt_bpm;
        sum_post += dt_post;
        sum_tot += dt_tot;

        println!(
            "{:<30} | {:>5} | {:>6.2} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.3} | {:>6.4} | {:>6.3} | {:>7} | {:>6.2}",
            fname,
            src_sr,
            dur_s,
            dt_decode,
            dt_resample,
            dt_stft,
            dt_p1_stat,
            dt_p2_hpss,
            dt_bpm,
            dt_tot,
            p1.n_frames,
            on_mb
        );
    }

    println!(
        "\n[V052_STAGE_TOTALS] tot={:.3}s | 2xDecode={:.3}s ({:.1}%) | 2xResample={:.3}s ({:.1}%) | 2xSTFT={:.3}s ({:.1}%) | P1_Stats={:.3}s ({:.1}%) | P2_HPSS_Chroma_Onset={:.3}s ({:.1}%) | BPM={:.4}s ({:.2}%) | Post={:.4}s ({:.2}%)",
        sum_tot,
        sum_dec2, 100.0 * sum_dec2 / sum_tot,
        sum_res2, 100.0 * sum_res2 / sum_tot,
        sum_stft2, 100.0 * sum_stft2 / sum_tot,
        sum_p1stat, 100.0 * sum_p1stat / sum_tot,
        sum_p2hpss, 100.0 * sum_p2hpss / sum_tot,
        sum_bpm, 100.0 * sum_bpm / sum_tot,
        sum_post, 100.0 * sum_post / sum_tot,
    );
    println!(
        "[PROC_AFTER] Threads={} VmHWM={}",
        read_proc_status_field("Threads:"),
        read_proc_status_field("VmHWM:")
    );
}
