# Sonicore

**Measure Sound. Understand Music.**

*Deterministic Audio Feature Engine — Rust, DSP-based, no machine learning.*

Sonicore is a 100% deterministic, ML-free Digital Signal Processing (DSP) library and CLI tool written in safe Rust (`#![forbid(unsafe_code)]`) for extracting five core musical features from audio files (`WAV`, `FLAC`, `MP3`):

- **Acousticness** (`0.0..=1.0`)
- **Energy** (`0.0..=1.0`)
- **BPM** (`0.0` or `60.0..=200.0`)
- **Danceability** (`0.0..=1.0`)
- **Valence** (`0.0..=1.0`)

Each feature is accompanied by an independent, non-probabilistic evidence indicator (`FeatureConfidences`).

---

## Deterministic DSP Architecture (No Machine Learning)

- **Zero Machine Learning:** Every score is derived from classical, interpretable DSP primitives—STFT (`rustfft`), Harmonic-Percussive Source Separation (HPSS), log-compressed spectral flux, unbiased autocorrelation, Krumhansl-Schmuckler chroma profiles, and harmonic consonance—with zero neural networks or trained weights.
- **Bit-Exact Determinism:** Given identical audio input and engine parameters (`sr = 22050 Hz`, `n_fft = 2048`, `hop_length = 512`, `f64` internal precision), repeated runs produce identical `f32` outputs.
- **Independent of External Platforms:** Sonicore does not mimic or calibrate against Spotify Audio Features or any proprietary third-party service. External platform values are not absolute ground truth.

---

## Supported Input Formats & Limitations

- **Audio Formats:** `WAV` (PCM & IEEE Float), `FLAC`, and `MP3` via `symphonia` (mono and stereo, arbitrary sample rates resampled to `22050 Hz` via `rubato`).
- **Streaming Memory Footprint:** Two-pass streaming architecture keeps Peak RSS around `~6.4 MB` even on long tracks.
- **Limitations:**
  - `BPM` returns `0.0` when rhythmic pulse is absent, too short (`< 1.5s`), or rhythmically ambiguous.
  - `Valence` is a structural music-theoretic indicator (mode, consonance, tonal brightness, tempo), not a direct measurement of human emotion.
  - Heavy reverb, distortion, or lo-fi effects on acoustic recordings can shift `Acousticness` toward electronic spectral profiles.
  - CLI `--help` and runtime error messages are currently localized in Turkish.

---

## Installation & Quick Usage

```bash
# Build from source
cargo build --release --locked

# Analyze an audio file
./target/release/sonicore --input track.mp3

# Pretty JSON with confidence indicators
./target/release/sonicore --input track.wav --pretty --confidence
```

Example JSON output (`sonicore --input track.wav --json --confidence`):

```json
{"features":{"acousticness":0.7185,"energy":0.4541,"bpm":0.0,"danceability":0.0522,"valence":0.5892},"confidences":{"acousticness":1.0,"energy":1.0,"bpm":0.0,"danceability":0.0,"valence":0.8112}}
```

---

## Benchmarks & Hardware Scope

On a 20-track real audio benchmark (`WAV` + `MP3`, `3334.85s` total audio) running on Linux `x86_64` (`Intel Xeon Platinum 8481C`, 2 vCPU, `7.8 GiB` RAM, `rustc 1.100.1`), `sonicore` processes the full suite at **~46.3× real-time** with **~6.4 MB Peak RSS**. Performance measurements reflect single-process CLI execution on this hardware; only Linux `x86_64` has been directly tested in this environment (see [INSTALL.md](INSTALL.md) and [BENCHMARKS.md](BENCHMARKS.md)).

---

## Documentation

- [INSTALL.md](INSTALL.md) — Prerequisites, building, clean installation, and tested platform matrix
- [CLI_USAGE.md](CLI_USAGE.md) — Command-line options, JSON formats, exit codes, and examples
- [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md) — DSP pipeline, feature formulas, confidence metrics, and limitations
- [BENCHMARKS.md](BENCHMARKS.md) — Performance progression, methodology, and hardware limitations
- [CHANGELOG.md](CHANGELOG.md) — Release history from `V4.6` through `1.0.0`

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for copyright attribution and third-party license notices (including `symphonia` under `MPL-2.0`).
