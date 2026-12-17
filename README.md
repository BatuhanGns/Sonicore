# Sonicore

**Measure Sound. Understand Music.**

*Deterministic Audio Feature Engine — Rust, DSP-based, no machine learning.*

Sonicore (**v1.1.1**) is a 100% deterministic, ML-free Digital Signal Processing (DSP) library and CLI tool written in safe Rust (`#![forbid(unsafe_code)]`) for extracting five core musical features from audio files (`WAV`, `FLAC`, `MP3`, `M4A`, `MP4`, `AAC`, `OGG Vorbis`, `AIFF`):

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

- **Audio Formats (pure Rust via `symphonia`, `default-features = false`):**

| Format | Type | Container | Codec | Symphonia Feature(s) | Status |
|---|---|---|---|---|---|
| `WAV` | Container + PCM | RIFF WAVE | PCM / IEEE Float | `wav`, `pcm` | Supported (existing) |
| `FLAC` | Container + Codec | FLAC | FLAC | `flac` | Supported (existing) |
| `MP3` | Stream + Codec | MPEG Audio | MP3 | `mp3` | Supported (existing) |
| `M4A` | Container | ISO BMFF / MP4 | AAC-LC | `isomp4`, `aac` | Supported (new in `v1.1.1`) |
| `MP4` (audio) | Container | ISO BMFF / MP4 | AAC-LC | `isomp4`, `aac` | Supported (new in `v1.1.1`) |
| `AAC` | Raw stream | ADTS | AAC-LC | `aac` | Supported (new in `v1.1.1`) |
| `OGG Vorbis` | Container + Codec | OGG | Vorbis | `ogg`, `vorbis` | Supported (new in `v1.1.1`) |
| `AIFF` | Container + PCM | FORM/AIFF | PCM | `aiff`, `pcm` | Supported (new in `v1.1.1`) |

All formats are detected from file contents (magic bytes) rather than relying solely on filename extensions, decoded into the same internal mono `f64` stream, and resampled to `22050 Hz` via `rubato` before entering the identical DSP pipeline.
- **Streaming Memory Footprint:** Two-pass streaming architecture keeps Peak RSS low (`~6.4 MB` on the 20-track local benchmark; `11,340 KB` median / `12,072 KB` max on the 473-track Deezer preview benchmark).
- **Limitations:**
  - `BPM` returns `0.0` when rhythmic pulse is absent, too short (`< 1.5s`), or rhythmically ambiguous.
  - `Valence` is a structural music-theoretic indicator (mode, consonance, tonal brightness, tempo), not a direct measurement of human emotion.
  - Heavy reverb, distortion, or lo-fi effects on acoustic recordings can shift `Acousticness` toward electronic spectral profiles.

---

## Installation & Quick Usage

```bash
# Build from source
cargo build --release --locked

# Analyze an audio file
./target/release/sonicore --input track.mp3

# Pretty JSON with confidence indicators
./target/release/sonicore --input track.wav --pretty --confidence

# JSON with optional tempo diagnostics
./target/release/sonicore --input track.wav --json --diagnostics
```

Example JSON output (`sonicore --input track.wav --json --confidence`):

```json
{"features":{"acousticness":0.3795,"energy":0.6835,"bpm":117.82,"danceability":0.6557,"valence":0.5681},"confidences":{"acousticness":1.0,"energy":1.0,"bpm":0.5354,"danceability":0.5644,"valence":0.462}}
```

---

## Benchmarks & Hardware Scope

- **Historical Development Benchmark (`v0.5.0`–`v1.0.0`, 20-track local suite):** On `3334.85s` of `WAV` + `MP3` audio on Linux `x86_64` (`Intel Xeon Platinum 8481C`, 2 vCPU, `7.8 GiB` RAM, `rustc 1.100.1`), `v1.0.0` runs at **~46.3× real-time** (`72.074s` median wall) with **~6.38 MB Peak RSS**.
- **Real-World `v1.1.0` Benchmark (`473` cached 30-second Deezer previews):** Comparing `v1.0.1` vs `v1.1.0` on identical decoded audio, the `bpm = 0` rate dropped from **34.25% to 13.74%**, median Peak RSS dropped from **19,896 KB to 11,340 KB** (max **20,508 KB → 12,072 KB**), and `Corr(BPM, Danceability)` dropped from `+0.8573` to `+0.5541`. This benchmark measures behavioral and resource-use changes, not independently verified musical accuracy (no independent ground-truth labels were available).

Only Linux `x86_64` has been directly tested in this environment (see [INSTALL.md](INSTALL.md) and [BENCHMARKS.md](BENCHMARKS.md)).

---

## Documentation

- [INSTALL.md](INSTALL.md) — Prerequisites, building, clean installation, and tested platform matrix
- [CLI_USAGE.md](CLI_USAGE.md) — Command-line options, JSON formats, exit codes, and examples
- [ALGORITHM_OVERVIEW.md](ALGORITHM_OVERVIEW.md) — DSP pipeline, feature formulas, confidence metrics, and limitations
- [BENCHMARKS.md](BENCHMARKS.md) — Historical and `v1.1.0` benchmarks, methodology, and hardware limitations
- [CHANGELOG.md](CHANGELOG.md) — Release history from `V4.6` through `1.1.1`

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for copyright attribution and third-party license notices (including `symphonia` under `MPL-2.0`).
