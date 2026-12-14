use criterion::{black_box, criterion_group, criterion_main, Criterion};
use sonicore::{dsp::stft::compute_stft_mag, MusicFeatureEngine};
use std::f64::consts::PI;

fn generate_3min_44k() -> Vec<f32> {
    let sr = 44100;
    let dur = 180;
    let n = sr * dur;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr as f64;
            (0.3 * (2.0 * PI * 440.0 * t).sin() + 0.2 * (2.0 * PI * 110.0 * t).sin()) as f32
        })
        .collect()
}

fn bench_stft_and_pipeline(c: &mut Criterion) {
    let samples_f32 = generate_3min_44k();
    let samples_f64: Vec<f64> = samples_f32
        .iter()
        .take(22050 * 30)
        .map(|&v| v as f64)
        .collect();
    let engine = MusicFeatureEngine::new();

    c.bench_function("stft_30s_22050hz", |b| {
        b.iter(|| compute_stft_mag(black_box(&samples_f64), 22050, 2048, 512))
    });

    c.bench_function("full_pipeline_3min_44100hz", |b| {
        b.iter(|| {
            engine
                .analyze_samples(black_box(&samples_f32), 44100)
                .unwrap()
        })
    });
}

criterion_group!(benches, bench_stft_and_pipeline);
criterion_main!(benches);
