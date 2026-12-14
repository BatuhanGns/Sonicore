# Algorithm Overview

**Sonicore** extracts five musical features using **deterministic, ML-free Digital Signal Processing (DSP)** in two streaming passes (`sr = 22050 Hz`, `n_fft = 2048`, `hop_length = 512`, `f64` internal precision).

> **Note on External Platforms:** Scores are grounded in physical and music-theoretic signal properties. Third-party platform metrics (such as Spotify Audio Features) are **not** absolute ground truth, and no ML regression or platform calibration is used.

---

## Streaming Architecture (`src/streaming.rs`)

- **Pass 1 (`collect_pass1_from_chunks`):** Decodes (`symphonia`) and resamples (`rubato`) audio in bounded chunks, computes STFT (`rustfft`) magnitudes, and accumulates RMS, Crest Factor, frequency band energies, spectral centroid, spectral flatness (`full` and `2–8 kHz` upper band), and spectral flux without buffering the full spectrogram.
- **Pass 2 (`collect_pass2_from_chunks`):** Re-streams the audio to run 17-frame Harmonic-Percussive Source Separation (`eval_hpss_frame`), 12-bin chroma extraction, and percussive/full onset envelope generation.
- **Memory Footprint:** Streaming design keeps Peak RSS at **~6.4 MB** regardless of track length.

---

## Extracted Features

### 1. Acousticness (`0.0..=1.0`)
- **Signals:** Active-frame Crest Factor (`P99.5 / RMS_active`, `[5, 18]` dB), sub-bass ratio (`20–75 Hz / 20–4000 Hz`), high-to-mid warmth tilt (`3–10 kHz / 100–3000 Hz` dB), full-band & upper-band (`2–8 kHz`) spectral flatness (`tonal_purity`), active RMS dynamic CV (`dyn_score`), and HPSS harmonic energy ratio.
- **Combination:** `sigmoid(0.25*crest_score + 0.25*no_sub_score + 0.20*warmth_score + 0.15*tonal_purity + 0.10*dyn_score + 0.05*harmonic_ratio, k=5.5, x0=0.52)`.
- **Limitations:** Heavy reverb, distortion, or lo-fi processing on acoustic recordings can shift spectral flatness and crest factor toward electronic profiles.

### 2. Energy (`0.0..=1.0`)
- **Signals:** Perceptual RMS (`[-42, -6]` dBFS), gain-invariant mean spectral flux density, spectral centroid (`[300, 4500]` Hz), high-frequency energy ratio (`> 3000 Hz`), and P90 transient flux density. Independent of BPM.
- **Combination:** `sigmoid(0.25*rms_norm + 0.25*flux_norm + 0.20*centroid_norm + 0.15*hf_norm + 0.15*transient_norm, k=5.5, x0=0.40)`.
- **Limitations:** Mastering loudness changes affect the 25% RMS component.

### 3. BPM (`0.0` or `60.0..=200.0`)
- **Signals:** HPSS percussive (70%) + full-spectrum (30%) log-compressed spectral flux $\rightarrow$ 0.5s local mean subtraction $\rightarrow$ unbiased autocorrelation (`50–210` BPM) $\rightarrow$ even/odd accent balance (`compute_even_odd_balance`) for sub-harmonic suppression $\rightarrow$ multi-lag (`k=1..=3`) salient IOI histogram (`extract_salient_ioi_bpm`) $\rightarrow$ parabolic interpolation $\rightarrow$ `[60, 200]` octave folding.
- **Reliability Gate (`is_reliable`):** Requires duration `>= 1.5s`, sufficient flux density, pulse clarity `>= 0.15`, peak prominence `>= 0.10`, no unresolved ACF–IOI harmonic contradiction, and 8s windowed local ACF consensus. Returns `0.0` when rhythmic pulse is absent or unstable.

### 4. Danceability (`0.0..=1.0`)
- **Signals:** Pulse clarity (`0.30`), inter-beat timing regularity (`0.22`), `[75, 165]` BPM tempo suitability (`0.15`), `20–250 Hz` percussive bass groove (`0.13`), 2-beat meter consistency (`0.13`), and gated half-beat subdivision strength (`0.07`). Attenuated by `0.35x` when `!is_reliable`.
- **Limitations:** Does not track explicit downbeats or time signatures (e.g. 3/4 vs 4/4).

### 5. Valence (`0.0..=1.0`)
- **Signals:** Krumhansl-Schmuckler major/minor mode correlation (`mode_score`), frame-level pitch-class interval consonance, tonal-purity-modulated spectral brightness, nonlinear tempo curve peaking around 120 BPM, and rhythmic stability.
- **Combination:**
  - Rhythmic (`is_reliable`): `0.30*mode + 0.25*consonance + 0.20*tonal_brightness + 0.15*tempo_val + 0.10*rhythmic_stability`
  - Non-rhythmic/solo (`!is_reliable`): `0.38*mode + 0.37*consonance + 0.25*tonal_brightness`
- **Limitations:** DSP cannot directly measure human emotion; `valence` is a music-theoretic structural indicator.

---

## Feature Confidences (`--confidence`)

`FeatureConfidences` reports independent `[0.0, 1.0]` evidence strength per feature (not calibrated probabilities) based on signal duration, active-frame ratio, rhythmic pulse clarity, and chroma energy.
