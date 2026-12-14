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
cargo fmt --check
cargo clippy -- -D warnings
cargo test --release --all-features --lib --bins --test golden --test integration --test reference_tracks --test synthetic --test v051_median_validation --test v053_sliding_median
```

## Platform Compatibility Status

| Platform | Architecture | Status | Notes |
|---|---|---|---|
| Linux | `x86_64-unknown-linux-gnu` | **PASS** | Verified (`rustc 1.100.1`, release build, test suite, 20-track regression, clean offline install) |
| Android Termux | `aarch64-linux-android` | **NOT TESTED** | Not executed on device in this environment |
| Windows | `x86_64-pc-windows-msvc` | **NOT TESTED** | Not executed in this environment |
| macOS | `aarch64-apple-darwin` | **NOT TESTED** | Not executed in this environment |
