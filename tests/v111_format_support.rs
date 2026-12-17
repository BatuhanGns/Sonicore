use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use sonicore::{EngineError, MusicFeatureEngine, MusicFeatures};

fn ffmpeg_available() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Deterministik sentetik ritmik + harmonik sinyal (440 Hz + 554.37 Hz + 659.25 Hz
/// ve 120 BPM darbe zarfı) üretir; telif hakkı sorunu olmadan tüm formatların
/// aynı kaynaktan kodlanmasını sağlar.
fn generate_synthetic_wav(path: &Path, sr: u32, channels: u16, duration_secs: f32) {
    let n_frames = (sr as f32 * duration_secs).round() as usize;
    let bps: u16 = 16;
    let block_align = channels * (bps / 8);
    let byte_rate = sr * block_align as u32;
    let data_len = (n_frames * block_align as usize) as u32;
    let riff_len = 36 + data_len;

    let mut bytes = Vec::with_capacity((44 + data_len) as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&riff_len.to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sr.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&bps.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_len.to_le_bytes());

    let two_pi = std::f64::consts::TAU;
    for i in 0..n_frames {
        let t = i as f64 / sr as f64;
        // 120 BPM (2 Hz) percussive pulse envelope
        let beat_phase = (t * 2.0).fract();
        let env = 0.25 + 0.70 * (-beat_phase * 12.0).exp();
        let tone = 0.50 * (two_pi * 440.0 * t).sin()
            + 0.30 * (two_pi * 554.37 * t).sin()
            + 0.20 * (two_pi * 659.25 * t).sin();
        let click = if beat_phase < 0.015 {
            0.35 * (two_pi * 120.0 * t).sin()
        } else {
            0.0
        };
        let s = (env * tone + click).clamp(-0.95, 0.95);
        let q = (s * 32767.0).round() as i16;
        for ch in 0..channels {
            let sample = if ch == 1 {
                // Slight stereo difference for stereo test coverage
                ((s * 0.92) * 32767.0).round() as i16
            } else {
                q
            };
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
    }

    fs::write(path, bytes).expect("write synthetic wav");
}

fn transcode(input_wav: &Path, output: &Path, extra_args: &[&str]) {
    let status = Command::new("ffmpeg")
        .arg("-y")
        .arg("-loglevel")
        .arg("error")
        .arg("-i")
        .arg(input_wav)
        .args(extra_args)
        .arg(output)
        .status()
        .expect("spawn ffmpeg");
    assert!(
        status.success(),
        "ffmpeg failed encoding {} with args {:?}",
        output.display(),
        extra_args
    );
}

fn assert_valid_features(f: &MusicFeatures, label: &str) {
    assert!(
        f.acousticness.is_finite(),
        "{label}: acousticness not finite"
    );
    assert!(f.energy.is_finite(), "{label}: energy not finite");
    assert!(f.bpm.is_finite(), "{label}: bpm not finite");
    assert!(
        f.danceability.is_finite(),
        "{label}: danceability not finite"
    );
    assert!(f.valence.is_finite(), "{label}: valence not finite");

    assert!(
        (0.0..=1.0).contains(&f.acousticness),
        "{label}: acousticness out of range: {}",
        f.acousticness
    );
    assert!(
        (0.0..=1.0).contains(&f.energy),
        "{label}: energy out of range: {}",
        f.energy
    );
    assert!(
        f.bpm == 0.0 || (60.0..=200.0).contains(&f.bpm),
        "{label}: bpm out of range: {}",
        f.bpm
    );
    assert!(
        (0.0..=1.0).contains(&f.danceability),
        "{label}: danceability out of range: {}",
        f.danceability
    );
    assert!(
        (0.0..=1.0).contains(&f.valence),
        "{label}: valence out of range: {}",
        f.valence
    );
}

fn test_temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("sonicore_v111_{}_{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn v111_all_supported_formats_decode_and_match() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available to encode synthetic fixtures");
        return;
    }

    let dir = test_temp_dir("matrix");
    let src_wav = dir.join("source.wav");
    generate_synthetic_wav(&src_wav, 44100, 2, 6.0);

    let cases: &[(&str, &[&str])] = &[
        ("test.flac", &["-c:a", "flac"]),
        ("test.mp3", &["-c:a", "libmp3lame", "-b:a", "192k"]),
        ("test.m4a", &["-c:a", "aac", "-b:a", "192k"]),
        (
            "test.mp4",
            &["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"],
        ),
        ("test.aac", &["-c:a", "aac", "-b:a", "192k", "-f", "adts"]),
        ("test.ogg", &["-c:a", "libvorbis", "-q:a", "5"]),
        ("test.aiff", &["-c:a", "pcm_s16be"]),
    ];

    let engine = MusicFeatureEngine::new();
    let wav_res = engine
        .analyze_path_with_diagnostics(&src_wav)
        .expect("WAV analysis must succeed");
    assert_valid_features(&wav_res.features, "WAV");

    for (filename, args) in cases {
        let out_path = dir.join(filename);
        transcode(&src_wav, &out_path, args);

        let res1 = engine
            .analyze_path_with_diagnostics(&out_path)
            .unwrap_or_else(|e| panic!("failed to analyze {filename}: {e}"));
        let res2 = engine
            .analyze_path_with_diagnostics(&out_path)
            .unwrap_or_else(|e| panic!("failed second deterministic pass on {filename}: {e}"));

        assert_valid_features(&res1.features, filename);
        assert_eq!(
            res1.features, res2.features,
            "{filename}: non-deterministic output"
        );

        // Lossless containers must match WAV closely/identically
        if filename.ends_with(".flac") || filename.ends_with(".aiff") {
            assert_eq!(
                res1.features.bpm, wav_res.features.bpm,
                "{filename}: lossless BPM diverged from WAV"
            );
            assert!(
                (res1.features.energy - wav_res.features.energy).abs() < 1e-4,
                "{filename}: lossless energy diverged from WAV"
            );
            assert!(
                (res1.features.acousticness - wav_res.features.acousticness).abs() < 1e-4,
                "{filename}: lossless acousticness diverged from WAV"
            );
        } else {
            // Lossy codecs may introduce small codec differences
            assert!(
                (res1.features.energy - wav_res.features.energy).abs() < 0.08,
                "{filename}: lossy energy diverged excessively: {} vs {}",
                res1.features.energy,
                wav_res.features.energy
            );
            assert!(
                (res1.features.valence - wav_res.features.valence).abs() < 0.12,
                "{filename}: lossy valence diverged excessively: {} vs {}",
                res1.features.valence,
                wav_res.features.valence
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v111_extensionless_and_misleading_extensions() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }

    let dir = test_temp_dir("ext");
    let src_wav = dir.join("source.wav");
    generate_synthetic_wav(&src_wav, 44100, 1, 3.0);

    let files = [
        (
            "m4a_no_ext",
            &["-c:a", "aac", "-b:a", "128k"][..],
            "m4a_as_wav.wav",
        ),
        (
            "ogg_no_ext",
            &["-c:a", "libvorbis", "-q:a", "4"][..],
            "ogg_as_txt.txt",
        ),
        ("aiff_no_ext", &["-c:a", "pcm_s16be"][..], "aiff_as_mp3.mp3"),
        ("flac_no_ext", &["-c:a", "flac"][..], "flac_as_m4a.m4a"),
        (
            "aac_no_ext",
            &["-c:a", "aac", "-b:a", "128k", "-f", "adts"][..],
            "aac_as_ogg.ogg",
        ),
    ];

    let engine = MusicFeatureEngine::new();
    for (no_ext_name, args, misleading_name) in files {
        let p_no_ext = dir.join(no_ext_name);
        let p_mislead = dir.join(misleading_name);
        // Generate with a proper temp extension first so ffmpeg picks the right muxer
        let mux_ext = no_ext_name.split('_').next().unwrap();
        let canonical = dir.join(format!("canon.{mux_ext}"));
        transcode(&src_wav, &canonical, args);
        fs::copy(&canonical, &p_no_ext).expect("copy extensionless");
        fs::copy(&canonical, &p_mislead).expect("copy misleading");

        let r_canon = engine.analyze_path(&canonical).expect("canonical");
        let r_no_ext = engine
            .analyze_path(&p_no_ext)
            .unwrap_or_else(|e| panic!("extensionless {no_ext_name} failed: {e}"));
        let r_mislead = engine
            .analyze_path(&p_mislead)
            .unwrap_or_else(|e| panic!("misleading {misleading_name} failed: {e}"));

        assert_eq!(r_canon, r_no_ext, "{no_ext_name} mismatch");
        assert_eq!(r_canon, r_mislead, "{misleading_name} mismatch");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v111_short_long_mono_stereo_and_sample_rates() {
    if !ffmpeg_available() {
        eprintln!("SKIP: ffmpeg not available");
        return;
    }

    let dir = test_temp_dir("variants");
    let engine = MusicFeatureEngine::new();

    for &(sr, channels, dur) in &[
        (22050u32, 1u16, 0.5f32),
        (44100u32, 2u16, 0.5f32),
        (48000u32, 2u16, 4.0f32),
        (44100u32, 1u16, 15.0f32),
    ] {
        let wav = dir.join(format!("v_{sr}_{channels}_{}.wav", (dur * 10.0) as u32));
        generate_synthetic_wav(&wav, sr, channels, dur);
        let m4a = dir.join(format!("v_{sr}_{channels}_{}.m4a", (dur * 10.0) as u32));
        let ogg = dir.join(format!("v_{sr}_{channels}_{}.ogg", (dur * 10.0) as u32));
        let aiff = dir.join(format!("v_{sr}_{channels}_{}.aiff", (dur * 10.0) as u32));

        transcode(&wav, &m4a, &["-c:a", "aac", "-b:a", "128k"]);
        transcode(&wav, &ogg, &["-c:a", "libvorbis", "-q:a", "4"]);
        transcode(&wav, &aiff, &["-c:a", "pcm_s16be"]);

        for p in [&wav, &m4a, &ogg, &aiff] {
            let f = engine
                .analyze_path(p)
                .unwrap_or_else(|e| panic!("failed variant {}: {e}", p.display()));
            assert_valid_features(&f, &p.display().to_string());
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v111_empty_corrupted_and_unsupported_errors() {
    let dir = test_temp_dir("errors");
    let engine = MusicFeatureEngine::new();

    // Empty file
    let empty = dir.join("empty.m4a");
    fs::write(&empty, b"").expect("write empty");
    assert!(matches!(
        engine.analyze_path(&empty),
        Err(EngineError::EmptyAudio)
    ));

    // Unsupported container signatures (e.g., WebM/MKV, CAF, PNG)
    let unsupported_cases: &[(&str, &[u8])] = &[
        (
            "fake.webm",
            b"\x1a\x45\xdf\xa3\x01\x00\x00\x00\x00\x00\x00\x20",
        ),
        ("fake.caf", b"caff\x00\x01\x00\x00desc\x00\x00\x00\x00"),
        ("fake.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
        ("fake.txt", b"hello this is plain text not audio"),
    ];
    for (name, data) in unsupported_cases {
        let p = dir.join(name);
        fs::write(&p, data).expect("write unsupported");
        match engine.analyze_path(&p) {
            Err(EngineError::Decode(msg)) => {
                assert!(
                    msg.to_lowercase().contains("unsupported")
                        || msg.to_lowercase().contains("failed to detect"),
                    "unexpected error message for {name}: {msg}"
                );
            }
            other => panic!("expected Decode error for {name}, got {other:?}"),
        }
    }

    // Corrupted headers of supported formats
    let corrupt_cases: &[(&str, &[u8])] = &[
        ("bad.wav", b"RIFF\x24\x00\x00\x00WAVEfmt garbage"),
        ("bad.aiff", b"FORM\x00\x00\x00\x20AIFFCOMMgarbage"),
        ("bad.flac", b"fLaC\x00\x00\x00\x22\xff\xff\xff\xff"),
        ("bad.ogg", b"OggS\x00\x02\x00\x00\x00\x00\x00\x00garbage"),
        (
            "bad.m4a",
            b"\x00\x00\x00\x18ftypM4A \x00\x00\x00\x00truncated",
        ),
    ];
    for (name, data) in corrupt_cases {
        let p = dir.join(name);
        fs::write(&p, data).expect("write corrupt");
        match engine.analyze_path(&p) {
            Err(EngineError::Decode(msg)) => {
                assert!(
                    msg.contains("Corrupted or invalid"),
                    "expected corrupted classification for {name}, got: {msg}"
                );
            }
            other => panic!("expected Decode error for {name}, got {other:?}"),
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
