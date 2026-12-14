# Benchmarks & Performance Regression

**Test Hardware:** `Intel(R) Xeon(R) Platinum 8481C` (2 vCPU), `7.8 GiB` RAM, Linux `x86_64`  
**Compiler:** `rustc 1.100.1`, `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`)  
**Dataset:** 20 real audio tracks (`WAV` + `MP3`, `3334.85s` total audio, `143,551` STFT frames)  
**Methodology:** `1 warm-up + 3 measured CLI runs` via `os.wait4(pid, 0)`

> **Hardware & Environment Limitations:** All measurements reflect single-process CLI execution on Linux `x86_64` (`2` vCPUs). Performance on Android Termux (`aarch64`), Windows (`x86_64`), and macOS (`Apple Silicon`) has not been measured in this environment.

---

## Version-over-Version Progression

| Version | Key Change | Median Wall (20 tracks) | Mean Wall | Peak RSS | Speedup vs `v0.5.0` |
|---|---|---|---|---|---|
| `v0.5.0` | Baseline (`V4.6` profiling) | `104.562s` | `104.936s` | `6.30 MB` | Baseline |
| `v0.5.1` | HPSS stack `[f64; 17]` + `select_nth_unstable_by` | `82.081s` | `82.120s` | `6.30 MB` | `+21.5%` |
| `v0.5.2` | Secondary bottleneck profiling | `81.454s` | `81.479s` | `6.27 MB` | `+22.1%` |
| `v0.5.3` | HPSS sliding sorted window + 17-sort network | `77.124s` | `77.107s` | `6.27 MB` | `+26.2%` |
| `v0.5.5` | Pass 1 `spectral_flatness` `p.ln()` reuse | `75.696s` | `75.901s` | `6.41 MB` | `+27.6%` |
| `v0.6.0-rc1` | Release Candidate 1 (audit) | `75.381s` | `75.394s` | `6.42 MB` | `+27.9%` |
| **`1.0.0` (`sonicore`)** | **Final rebranding & Apache-2.0 release prep** | **`72.074s`** | **`73.035s`** | **`6.38 MB (6528 kB)`** | **`+31.1%` (`46.3x` real-time)** |

---

## `sonicore v1.0.0` Regression Details

- **3 Measured CLI Runs:**
  - Run 1: `74.964s` (`user=74.759s`, `sys=0.124s`, `peak_rss=6528 kB`)
  - Run 2: `72.066s` (`user=71.910s`, `sys=0.109s`, `peak_rss=6396 kB`)
  - Run 3: `72.074s` (`user=71.933s`, `sys=0.108s`, `peak_rss=6420 kB`)
- **Time / Audio Duration Ratio:** `0.0216` (`72.074s / 3334.85s`), i.e., **46.3× real-time** on 2 vCPUs.
- **Key Individual Track Medians:**
  - `01-2670.wav`: `0.652s` (`5504 kB` RSS)
  - `BLOK3 - Sebebi yar.mp3`: `4.310s` (`5504 kB` RSS)
  - `Daft Punk - Get Lucky...mp3`: `5.101s` (`5504 kB` RSS)
  - `Bohemian Rhapsody.mp3`: `8.015s` (`5504 kB` RSS)
  - `Ludovico Einaudi Oltremare.mp3`: `14.433s` (`6528 kB` RSS)
- **Bitwise Parity:** `0` differences (`f32::to_bits()`) vs `v0.6.1` across all 20 tracks × 5 features + 5 confidences (`200/200` identical).
