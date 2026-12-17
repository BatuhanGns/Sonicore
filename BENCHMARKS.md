# Benchmarks & Performance

Sonicore benchmarks are separated into two distinct methodologies:

1. **Historical Development Benchmarks (`v0.5.0`–`v1.0.0`)** on a 20-track local audio suite.
2. **Real-World `v1.1.0` Benchmark** on 473 cached Deezer 30-second previews comparing `v1.0.1`, internal `v1.1.0-beta`, and final `v1.1.0` on identical decoded audio.

Results from these two methodologies use different datasets and measurement harnesses and are reported separately below.

---

## A. Historical Development Benchmarks (20-Track Suite, `v0.5.0`–`v1.0.0`)

**Test Hardware:** `Intel(R) Xeon(R) Platinum 8481C` (2 vCPU), `7.8 GiB` RAM, Linux `x86_64`
**Compiler:** `rustc 1.100.1`, `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`)
**Dataset:** 20 local audio tracks (`WAV` + `MP3`, `3334.85s` total audio, `143,551` STFT frames)
**Methodology:** `1 warm-up + 3 measured CLI runs` via `os.wait4(pid, 0)`

> **Hardware & Environment Limitations:** All measurements reflect single-process CLI execution on Linux `x86_64` (`2` vCPUs). Performance on Android Termux (`aarch64`), Windows (`x86_64`), and macOS (`Apple Silicon`) has not been measured in this environment.

### Version-over-Version Progression (`v0.5.0`–`v1.0.0`)

| Version | Key Change | Median Wall (20 tracks) | Mean Wall | Peak RSS | Speedup vs `v0.5.0` |
|---|---|---|---|---|---|
| `v0.5.0` | Baseline (`V4.6` profiling) | `104.562s` | `104.936s` | `6.30 MB` | Baseline |
| `v0.5.1` | HPSS stack `[f64; 17]` + `select_nth_unstable_by` | `82.081s` | `82.120s` | `6.30 MB` | `+21.5%` |
| `v0.5.2` | Secondary bottleneck profiling | `81.454s` | `81.479s` | `6.27 MB` | `+22.1%` |
| `v0.5.3` | HPSS sliding sorted window + 17-sort network | `77.124s` | `77.107s` | `6.27 MB` | `+26.2%` |
| `v0.5.5` | Pass 1 `spectral_flatness` `p.ln()` reuse | `75.696s` | `75.901s` | `6.41 MB` | `+27.6%` |
| `v0.6.0-rc1` | Release Candidate 1 (audit) | `75.381s` | `75.394s` | `6.42 MB` | `+27.9%` |
| **`1.0.0` (`sonicore`)** | **Final rebranding & Apache-2.0 release prep** | **`72.074s`** | **`73.035s`** | **`6.38 MB (6528 kB)`** | **`+31.1%` (`46.3×` real-time)** |

- **Bitwise Parity (`v1.0.0` vs `v0.6.1`):** `0` differences (`f32::to_bits()`) across all 20 tracks × 5 features + 5 confidences (`200/200` identical).

---

## B. Real-World `v1.1.0` Benchmark (473 Cached Deezer Previews)

**Dataset:** `473` cached 30-second Deezer previews from the `MusicPlus.csv` evaluation set (`530` total rows; `485` had `deezer_track_id`; `473` cached previews analyzed cleanly after decoding).
**Methodology:** Each preview was downloaded once, decoded identically to WAV (`ffmpeg`), and analyzed independently by `v1.0.1`, internal `v1.1.0-beta`, and final `v1.1.0` release binaries with per-process wall time and Peak RSS measured via `/usr/bin/time` / `os.wait4`. Production `MusicPlus` records were never modified.

> **Scope & Ground-Truth Notice:** This benchmark demonstrates **behavioral and resource-use changes** across versions on identical audio inputs, **not** independently verified musical accuracy. No independent ground-truth tempo or emotion labels were available for these 473 tracks.

### Summary Comparison (`n = 473`)

| Metric | `v1.0.1` | `v1.1.0-beta` (internal) | `v1.1.0` (final) |
|---|---|---|---|
| Successful / failed analyses | 473 / 0 | 473 / 0 | 473 / 0 |
| `bpm = 0` count (%) | `162 (34.25%)` | `120 (25.37%)` | **`65 (13.74%)`** |
| Nonzero BPM median `[Q25, Q75]` | `129.33 [112.51, 161.24]` | `123.56 [100.68, 142.79]` | `123.06 [99.92, 140.34]` |
| BPM confidence median `[Q25, Q75]` | `0.5376 [0.0000, 0.6543]` | `0.5766 [0.0000, 0.6685]` | `0.6027 [0.5073, 0.6771]` |
| Danceability median (std) | `0.5255 (0.2423)` | `0.5585 (0.1656)` | `0.5866 (0.1211)` |
| Danceability (`bpm = 0`) mean `[min, max]` | `0.1028 [0.0167, 0.2235]` | `0.2779 [0.0781, 0.4966]` | `0.3520 [0.1342, 0.5478]` |
| Danceability (`bpm > 0`) mean `[min, max]` | `0.5901 [0.4066, 0.9130]` | `0.6019 [0.4140, 0.9065]` | `0.6110 [0.4140, 0.9041]` |
| `Corr(BPM, Danceability)` | `+0.8573` | `+0.7258` | `+0.5541` |
| Energy median | `0.7416` | `0.6328` | `0.6328` |
| Acousticness median | `0.3472` | `0.4083` | `0.4083` |
| Valence median | `0.5318` | `0.5434` | `0.5535` |
| `Corr(Acousticness, Energy)` | `-0.7077` | `-0.6985` | `-0.6985` |
| Total wall time (`mean / track`) | `217.45s (0.4609s)` | `218.82s (0.4632s)` | `220.31s (0.4650s)` |
| Peak RSS median (`max`) | `19,896 KB (20,508 KB)` | `19,900 KB (20,508 KB)` | **`11,340 KB (12,072 KB)`** |

### Key Behavioral Observations (`v1.0.1` → `v1.1.0`)

- **Tempo Reliability:** `bpm = 0` rate dropped from **34.25% to 13.74%** via pulse-clarity-weighted `8s/1.5s` tempo-family clustering, `second_family_ratio` gating, frequency-selective onset weighting (`40–150 Hz`, `150–2000 Hz`, `2000–8000 Hz`), and half-time/double-time disambiguation.
- **Danceability Continuity:** Eliminated the binary `0.35×` penalty cliff on `bpm = 0` tracks using `raw_bpm_candidate` scaled by `bpm_confidence`, `pulse_clarity`, and `flux_density`, reducing `Corr(BPM, Danceability)` from `+0.8573` to `+0.5541`.
- **Memory Footprint:** Median Peak RSS dropped by **43.0%** (`19,896 KB → 11,340 KB`) and maximum Peak RSS dropped from `20,508 KB` to `12,072 KB`.
- **Track-Level Regression Review (`v1.1.0-beta` → `v1.1.0`):** `57` tracks were recovered from `bpm = 0`, `2` tracks shifted `nonzero → 0` due to weak pulse clarity (`4034101511` *KAVAK, BAKAN — EYVAH*: `pulse_clarity=0.2378`, `beat_regularity=0.0401`, `ioi_contradicts_acf`; `3999968221` *Lvbel C5, AKDO — DAVAI DAVAI*: `pulse_clarity=0.2233`, `ambiguous_non_octave_peaks`), `4` halved octaves, `2` doubled octaves, and `10` non-octave metrical-level shifts.

---

## C. Extended Format Support Benchmark (`v1.1.0` vs `v1.1.1`)

**Test Input:** Synthetic 30-second stereo `44.1 kHz` rhythmic/harmonic track (`120 BPM` pulse envelope) encoded with `ffmpeg` into all 8 supported formats.
**Methodology:** Single-process CLI execution (`sonicore -i <file> --json`) measured via `os.wait4(pid, 0)` (`ru_maxrss` and wall clock time).

**Release Binary Sizes:** `v1.1.0` = `3,796,888` bytes | `v1.1.1` = `4,006,368` bytes (`+209,480` bytes / `+5.5%`).

| Format | File Size | `v1.1.0` Peak RSS (Wall) | `v1.1.1` Peak RSS (Wall) | JSON Parity / Output |
|---|---:|---|---|---|
| `WAV` | `5,292,044 B` | `11,008 KB (447.7 ms)` | `11,008 KB (428.9 ms)` | Bit-exact (`v1.1.0 == v1.1.1`) |
| `FLAC` | `502,337 B` | `11,008 KB (428.9 ms)` | `11,008 KB (436.2 ms)` | Bit-exact (`v1.1.0 == v1.1.1`) |
| `MP3` | `721,650 B` | `11,008 KB (451.6 ms)` | `11,008 KB (449.2 ms)` | Bit-exact (`v1.1.0 == v1.1.1`) |
| `M4A` (AAC) | `723,751 B` | N/A | `11,008 KB (459.7 ms)` | `bpm=119.81, energy=0.1774, acoustic=0.7722` |
| `MP4` (AAC) | `723,771 B` | N/A | `11,008 KB (454.9 ms)` | `bpm=119.81, energy=0.1774, acoustic=0.7722` |
| `AAC` (ADTS) | `726,823 B` | N/A | `11,008 KB (464.9 ms)` | `bpm=119.81, energy=0.1774, acoustic=0.7722` |
| `OGG` (Vorbis) | `112,599 B` | N/A | `11,008 KB (425.9 ms)` | `bpm=119.81, energy=0.1776, acoustic=0.8456` |
| `AIFF` (PCM) | `5,292,054 B` | N/A | `11,008 KB (428.8 ms)` | `bpm=119.81, energy=0.1773, acoustic=0.7697` |

Peak RSS remained identical (`11,008 KB`) across all 8 formats, confirming zero memory regression from extended container/codec support.
