# Changelog

All notable changes to **Sonicore** (formerly `music-feature-engine`) are documented in this file.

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
