# Changelog

All notable changes to **Sonicore** (formerly `music-feature-engine`) are documented in this file.

## [1.1.1] - 2026-12-17

### Added
- Added M4A/MP4 audio container support (`symphonia` `isomp4`).
- Added AAC audio codec and raw ADTS stream support (`symphonia` `aac`).
- Added OGG Vorbis support (`symphonia` `ogg`, `vorbis`).
- Added AIFF audio file support (`symphonia` `aiff`, `pcm`).

### Improved
- Switched `symphonia` to explicit `default-features = false` with only required format and codec features (`wav`, `flac`, `mp3`, `pcm`, `aac`, `isomp4`, `ogg`, `vorbis`, `aiff`), removing unused `adpcm` and `mkv` defaults.
- Extended content-based audio format detection (`src/io.rs`) with extensionless/misleading-extension fallback re-probing and multi-stream MP4 audio track selection.
- Improved decoder error classification to distinguish empty input, unsupported media containers, and corrupted headers of supported formats.
- Shared `open_and_select_audio` between `src/io.rs` and `src/streaming.rs` to remove duplicated probe logic.
- Expanded audio format regression coverage in `tests/v111_format_support.rs`.
- Updated CLI help text and error hints in `src/main.rs` for all 8 supported formats.

## [1.1.0] - 2026-12-16

### Real-World Calibration, Tempo Reliability & Feature Distribution
- **BPM Reliability & Relaxed Window Consensus (`src/features/bpm.rs`, `src/engine.rs`):** Replaced unweighted `8s/2s` window percentile consensus and binary octave-conflict rejection (`octave_conflict_ratio >= 0.25`) with pulse-clarity-weighted `8s/1.5s` tempo-family clustering (`0.5x`, `1x`, `2x`). Added `second_family_ratio` to distinguish true two-tempo splits (e.g., `85 -> 135 BPM`) from quiet-section/transition disagreement, preserving well-supported candidates at calibrated reduced confidence (`0.35–0.45`) with original diagnostic `reliability_reason` retained.
- **Frequency-Selective Onset Weighting (`src/streaming.rs`, `src/features/bpm.rs`):** Extracted `p95`- and SNR-normalized `40–150 Hz` (low), `150–2000 Hz` (mid), and `2000–8000 Hz` (high) onset envelopes in Pass 2 without extra FFT passes. Used band-balanced onset fallback when `ambiguous_non_octave_peaks` or weak pulse occurs, avoiding loudness bias and preserving mid/high-only material.
- **Half-Time / Double-Time Disambiguation (`src/features/bpm.rs`):** Fixed asymmetric `>= 165 BPM` promotion (`min_strong_acf` raised from `0.28` to `0.65`, gated `ioi_promote` on multi-step salient IOI), added `158–200 BPM` local-mean-centered low/mid band accent asymmetry checks for half-time demotion, and added `40–150 Hz` kick periodicity checks for `< 72 BPM` half-time trap patterns.
- **Continuous Danceability (`src/features/danceability.rs`, `src/engine.rs`):** Removed the binary `0.35x` penalty cliff when `!is_reliable`; added `compute_danceability_with_flux` using `raw_bpm_candidate` scaled proportionally by `bpm_confidence`, `pulse_clarity`, and `flux_density` to eliminate score collapse on rhythmic `bpm = 0` tracks without inflating non-rhythmic signals.
- **Energy & Valence Calibration (`src/features/energy.rs`, `src/features/valence.rs`):** Reduced mastering-loudness (`rms_norm`) dominance in `energy` (`0.25 -> 0.15`), shifted sigmoid center (`0.40 -> 0.50`), tightened `valence` consonance range (`[-0.35, 0.65]`), gated mode weight by `key_corr_strength`, and added smooth contrast expansion (`k=4.8, x0=0.50`).
- **Acousticness Decoupling (`src/features/acousticness.rs`, `src/streaming.rs`):** Elevated HPSS `harmonic_ratio` weight (`0.05 -> 0.20`), reduced `warmth_score` overlap with `energy` (`0.20 -> 0.10`, `[-26, -3]` dB), and recalibrated sigmoid (`k=6.0, x0=0.55`).
- **Diagnostics & Tests (`src/lib.rs`, `src/engine.rs`, `src/main.rs`, `tests/v110_calibration.rs`, `tests/v111_rc1_calibration.rs`):** Added backward-compatible `analyze_*_with_diagnostics` API and `--diagnostics` CLI flag, plus deterministic calibration and regression test suites.

## [1.0.1] - 2026-12-15

### CLI & Documentation
- CLI output fully translated to English.
- Improved error messages.
- Standardized command-line feedback.
- Improved CLI documentation.
- No changes to DSP algorithms or feature calculations.

## [1.0.0] - 2026-12-14

### Rebranding & Release Preparation
- Renamed package and CLI binary from `music-feature-engine` to `sonicore` (`Sonicore — Measure Sound. Understand Music.`).
- Switched project license to **Apache-2.0** with official `LICENSE` and `NOTICE` (including third-party `MPL-2.0` attribution for `symphonia`).
- Set official `Cargo.toml` metadata (`repository = "https://github.com/BatuhanGns/Sonicore"`, `homepage = "https://github.com/BatuhanGns/Sonicore"`, `documentation = "https://docs.rs/sonicore"`).
- Preserved all DSP algorithms, feature formulas, weights, and `v0.5.1`–`v0.5.5` optimizations with `0` bitwise differences (`200/200` values identical vs `v0.6.1`).

## [0.6.1] - 2026-12-14

### Packaging Fix
- Added `exclude` rules in `Cargo.toml` to keep `test_audio/**`, internal stage reports, `scripts/**`, and dev linter configs out of the crate tarball.
- Verified clean `cargo package --locked --offline` and clean local `cargo install`.

## [0.6.0-rc1] - 2026-12-14

### Release Candidate Audit
- Completed full CLI audit, 18-case error/edge-case audit, dependency/license inventory, 20-track regression suite, and English documentation set.

## [0.5.5] - 2026-12-14

### Performance
- Eliminated redundant `p.ln()` calls in Pass 1 (`collect_pass1_from_chunks` in `src/streaming.rs`), reducing `spectral_flatness` `ln()` calls by `21.4%` (`-80.10M` across 20 tracks) with `0` bit difference.

## [0.5.3] - 2026-12-14

### Performance
- Replaced per-frame full `select_nth_unstable_by` calls in Pass 2 HPSS with a sliding sorted 17-element window (`slide_sorted_17`) and 17-element sorting network (`median17_sort_network`) with `0` bit difference.

## [0.5.1] - 2026-12-14

### Performance
- Replaced `Vec<f64>` allocations in `eval_hpss_frame()` with stack-allocated `[f64; 17]` arrays and `select_nth_unstable_by(8, f64::total_cmp)` with `0` bit difference.

## [V4.6] - 2026-12-13

### Algorithm Baseline
- Finalized deterministic DSP algorithms for `acousticness`, `energy`, `bpm`, `danceability`, and `valence`, along with independent `FeatureConfidences` and two-pass streaming architecture.
