# Installation Guide

## Prerequisites

- **Rust toolchain:** `rustc >= 1.75` (verified with `rustc 1.100.1`)
- **Cargo:** Bundled with Rust (`rustup`)
- No external C/C++ audio libraries (`ffmpeg`, `libsndfile`, `fftw`) are required; decoding (`symphonia`), resampling (`rubato`), and FFT (`rustfft`) are pure Rust.

## Build from Source

```bash
git clone https://github.com/BatuhanGns/Sonicore.git
cd Sonicore
cargo build --release --locked
```

The compiled binary is placed at:

```text
target/release/sonicore
```

## Clean Local Installation

```bash
# Install into Cargo's default bin directory (~/.cargo/bin)
cargo install --path . --locked

# Or install into an isolated prefix
cargo install --path . --root /tmp/sonicore-install --locked
/tmp/sonicore-install/bin/sonicore --version
```

## Running Verification Tests

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --release
```

Tests that depend on optional local `test_audio/` fixtures (`reference_tracks`, `v052_secondary_profile`, the real-audio section of `v054_flatness_research`, and `v46_stage5a_real_audio`) detect fixture availability and explicitly report a skip when `test_audio/` is absent from a packaged source archive.

## Platform Compatibility Status

| Platform | Architecture | Status | Notes |
|---|---|---|---|
| Linux | `x86_64-unknown-linux-gnu` | **PASS** | Verified `v1.1.1` (`rustc 1.100.1`, release build, full test suite incl. `v111_format_support`, `wasm32-unknown-unknown` `cargo check`, `clippy -D warnings`) |
| Android Termux | `aarch64-linux-android` | **NOT TESTED** | Not executed on device in this environment |
| Windows | `x86_64-pc-windows-msvc` | **NOT TESTED** | Not executed on device in this environment |
| macOS | `aarch64-apple-darwin` | **NOT TESTED** | Not executed on device in this environment |
