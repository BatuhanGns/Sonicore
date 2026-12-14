use crate::dsp::{normalization::percentile, onset::pick_onset_peaks};

#[derive(Debug, Clone, Copy)]
pub struct TempoAnalysis {
    pub bpm: f64,
    pub pulse_clarity: f64,
    pub beat_regularity: f64,
    pub onset_strength: f64,
    pub bar_consistency: f64,
    /// Yarım-vuruş gecikmesindeki ritmik alt-bölüm gücü [0.0, 1.0] (doğrudan senkop değildir).
    pub subdivision_strength: f64,
    /// DP Beat Tracker vuruşlarının beklenen ızgara fazına dairesel tutarlılığı [0.0, 1.0].
    pub beat_phase_consistency: f64,
    /// Vuruş aralarındaki (off-beat / alt-bölüm / senkop) ritmik enerji oranı [0.0, 1.0].
    pub offbeat_energy_ratio: f64,
    /// Ardışık DP vuruş aralıklarının yerel kararlılığı [0.0, 1.0].
    pub tempo_stability: f64,
    /// Ölçümün gerçek ritmik veriden yapılıp yapılmadığını belirtir (`false` -> kısa/akısız/belirsiz ses).
    pub is_reliable: bool,
    /// [0.0, 1.0] aralığında ritmik kanıt tutarlılığı (olasılık değildir; güvenilmezse 0.0).
    pub bpm_confidence: f64,
}

fn unmeasurable_tempo() -> TempoAnalysis {
    TempoAnalysis {
        bpm: 0.0,
        pulse_clarity: 0.0,
        beat_regularity: 0.0,
        onset_strength: 0.0,
        bar_consistency: 0.0,
        subdivision_strength: 0.0,
        beat_phase_consistency: 0.0,
        offbeat_energy_ratio: 0.0,
        tempo_stability: 0.0,
        is_reliable: false,
        bpm_confidence: 0.0,
    }
}

struct AcfScratch {
    env_centered: Vec<f64>,
    rms_mod: Vec<f64>,
    acf_ext: Vec<f64>,
    scores: Vec<f64>,
}

impl AcfScratch {
    fn with_capacity(n: usize) -> Self {
        Self {
            env_centered: Vec::with_capacity(n),
            rms_mod: Vec::with_capacity(n),
            acf_ext: Vec::with_capacity(n),
            scores: Vec::with_capacity(n),
        }
    }
}

struct AcfCandidateResult {
    best_lag: usize,
    ext_max: usize,
    bpm: f64,
    pulse_clarity: f64,
    acf_prominence: f64,
    non_octave_ratio: f64,
    bar_consistency: f64,
    subdivision_strength: f64,
}

/// İki katlı periyot `2 * half_lag` üzerinde çift (0, 2, 4...) ve tek (1, 3, 5...)
/// vuruş konumlarındaki onset enerji dengesini [0.0, 1.0] aralığında ölçer.
/// - ~1.0: her iki konum da eşit güçlü (gerçek çift-tempo / metronom)
/// - <0.6: çift vuruşlar belirgin biçimde aksanlı (arpej, hi-hat veya yarı-tempo)
fn compute_even_odd_balance(onset_env: &[f64], half_period: f64) -> f64 {
    let n = onset_env.len();
    let full_period = 2.0 * half_period;
    let full_lag = full_period.round() as usize;
    if half_period < 2.0 || n < full_lag + 2 {
        return 0.0;
    }

    // En iyi fazı full_period içinde ondalıklı adım ile ara (faz kayması önlenir)
    let mut best_phase = 0usize;
    let mut best_energy = f64::NEG_INFINITY;
    for phase in 0..full_lag {
        let mut e = 0.0;
        let mut step = 0usize;
        loop {
            let idx = (phase as f64 + step as f64 * full_period).round() as usize;
            if idx >= n {
                break;
            }
            e += onset_env[idx];
            step += 1;
        }
        if e > best_energy {
            best_energy = e;
            best_phase = phase;
        }
    }

    let mut even_sum = 0.0;
    let mut even_cnt = 0usize;
    let mut odd_sum = 0.0;
    let mut odd_cnt = 0usize;

    let mut k = 0usize;
    loop {
        let center = (best_phase as f64 + k as f64 * half_period).round() as usize;
        if center >= n {
            break;
        }
        let lo = center.saturating_sub(1);
        let hi = (center + 1).min(n - 1);
        let lp = onset_env[lo..=hi]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(0.0);
        let local_peak = lp * lp;
        if k % 2 == 0 {
            even_sum += local_peak;
            even_cnt += 1;
        } else {
            odd_sum += local_peak;
            odd_cnt += 1;
        }
        k += 1;
    }

    if even_cnt == 0 || odd_cnt == 0 {
        return 0.0;
    }
    let e_even = even_sum / even_cnt as f64;
    let e_odd = odd_sum / odd_cnt as f64;
    let max_e = e_even.max(e_odd);
    if max_e <= 1e-12 {
        0.0
    } else {
        (e_even.min(e_odd) / max_e).clamp(0.0, 1.0)
    }
}

/// Doğrusal genlik (kare almadan) ve ±1 faz toleransı ile çift/tek vuruş dengesi [0.0, 1.0].
/// Taban gürültüsü/pad çıkarılmış `rms_mod` üzerinde kick-snare ile hafif hi-hat/arpej ayrımı yapar.
fn compute_even_odd_amp_balance(sig: &[f64], half_period: f64) -> f64 {
    let n = sig.len();
    let full_period = 2.0 * half_period;
    let full_lag = full_period.round() as usize;
    if half_period < 2.0 || n < full_lag + 2 {
        return 0.0;
    }

    let mut best_phase = 0usize;
    let mut best_energy = f64::NEG_INFINITY;
    for phase in 0..full_lag {
        let mut e = 0.0;
        let mut step = 0usize;
        loop {
            let idx = (phase as f64 + step as f64 * full_period).round() as usize;
            if idx >= n {
                break;
            }
            let lo = idx.saturating_sub(1);
            let hi = (idx + 1).min(n - 1);
            let pk = sig[lo..=hi].iter().copied().fold(0.0_f64, f64::max);
            e += pk;
            step += 1;
        }
        if e > best_energy {
            best_energy = e;
            best_phase = phase;
        }
    }

    let mut even_sum = 0.0;
    let mut even_cnt = 0usize;
    let mut odd_sum = 0.0;
    let mut odd_cnt = 0usize;

    let mut k = 0usize;
    loop {
        let center = (best_phase as f64 + k as f64 * half_period).round() as usize;
        if center >= n {
            break;
        }
        let lo = center.saturating_sub(1);
        let hi = (center + 1).min(n - 1);
        let lp = sig[lo..=hi]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
            .max(0.0);
        if k % 2 == 0 {
            even_sum += lp;
            even_cnt += 1;
        } else {
            odd_sum += lp;
            odd_cnt += 1;
        }
        k += 1;
    }

    if even_cnt == 0 || odd_cnt == 0 {
        return 0.0;
    }
    let e_even = even_sum / even_cnt as f64;
    let e_odd = odd_sum / odd_cnt as f64;
    let max_e = e_even.max(e_odd);
    if max_e <= 1e-12 {
        0.0
    } else {
        (e_even.min(e_odd) / max_e).clamp(0.0, 1.0)
    }
}

/// Belirgin aksan tepelerinden [50, 210] BPM aralığında çok-katlı IOI histogram modu çıkarır.
/// Arpej ve hızlı 16'lık pasajlarda tek tek nota aralıkları yerine 1..=3 adımlı aralıkları
/// toplayarak gerçek vuruş periyodunu yakalamaya çalışır.
fn extract_salient_ioi_bpm(
    onset_env: &[f64],
    sr: u32,
    hop_length: usize,
) -> (Option<f64>, Option<f64>, usize) {
    let (_, salient_times) = pick_onset_peaks(onset_env, sr, hop_length, 0.30, 0.50, 0.22);
    if salient_times.len() < 4 {
        return (None, None, salient_times.len());
    }

    // 50..210 BPM arası 2 BPM çözünürlüklü 81 kova
    const BINS: usize = 81;
    let mut hist = [0.0_f64; BINS];
    let mut total_w = 0.0;
    let mut hist_s1 = [0.0_f64; BINS];
    let mut total_s1 = 0.0;

    for i in 0..salient_times.len() {
        for step in 1..=3 {
            if i + step >= salient_times.len() {
                break;
            }
            let dt = salient_times[i + step] - salient_times[i];
            if (0.285..=1.20).contains(&dt) {
                let bpm = 60.0 / dt;
                if (50.0..=210.0).contains(&bpm) {
                    let bin = ((bpm - 50.0) / 2.0).round() as usize;
                    let w = 1.0 / step as f64;
                    if bin < BINS {
                        hist[bin] += w;
                        if bin > 0 {
                            hist[bin - 1] += 0.5 * w;
                        }
                        if bin + 1 < BINS {
                            hist[bin + 1] += 0.5 * w;
                        }
                        total_w += w;
                        if step == 1 {
                            hist_s1[bin] += 1.0;
                            if bin > 0 {
                                hist_s1[bin - 1] += 0.5;
                            }
                            if bin + 1 < BINS {
                                hist_s1[bin + 1] += 0.5;
                            }
                            total_s1 += 1.0;
                        }
                    }
                }
            }
        }
    }

    let multi_bpm = if total_w > 1e-9 {
        let (best_bin, &best_val) = hist
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        if best_val / total_w >= 0.18 {
            Some(50.0 + best_bin as f64 * 2.0)
        } else {
            None
        }
    } else {
        None
    };

    let step1_bpm = if total_s1 > 1e-9 {
        let (best_bin, &best_val) = hist_s1
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        if best_val / total_s1 >= 0.25 {
            Some(50.0 + best_bin as f64 * 2.0)
        } else {
            None
        }
    } else {
        None
    };

    (multi_bpm, step1_bpm, salient_times.len())
}

fn compute_acf_candidates_with_scratch(
    onset_env: &[f64],
    rms_env: Option<&[f64]>,
    fps: f64,
    bpm_min: f64,
    bpm_max: f64,
    ioi_bpm: Option<f64>,
    step1_ioi_bpm: Option<f64>,
    scratch: &mut AcfScratch,
) -> Option<AcfCandidateResult> {
    let n = onset_env.len();
    if n < 16 {
        return None;
    }
    let env_max = onset_env.iter().copied().fold(0.0_f64, f64::max);
    if env_max <= 1e-9 {
        return None;
    }

    // 1. Gerçek pencere uzunluğuyla yerel ortalama çıkarımı (sınır sahte tepelerini önler)
    let win = (0.5 * fps).round().max(3.0) as usize;
    let half = win / 2;
    scratch.env_centered.clear();
    scratch.env_centered.resize(n, 0.0);
    for i in 0..n {
        let start = i.saturating_sub(half);
        let end = (i + win - half).min(n);
        let actual_len = (end - start).max(1) as f64;
        let local_mean: f64 = onset_env[start..end].iter().sum::<f64>() / actual_len;
        scratch.env_centered[i] = (onset_env[i] - local_mean).max(0.0);
    }
    let mean_c: f64 = scratch.env_centered.iter().sum::<f64>() / n as f64;
    for v in &mut scratch.env_centered {
        *v -= mean_c;
    }

    // 2. Yansız otokorelasyon (unbiased ACF)
    let var0: f64 = scratch.env_centered.iter().map(|&v| v * v).sum::<f64>() / n as f64;
    if var0 <= 1e-12 {
        return None;
    }

    let lag_min = ((60.0 * fps / 210.0).floor() as usize).max(1);
    let lag_max = ((60.0 * fps / 50.0).ceil() as usize).min(n / 2);
    if lag_max <= lag_min {
        return None;
    }

    let ext_max = (2 * lag_max).min(n - 1);
    scratch.acf_ext.clear();
    scratch.acf_ext.resize(ext_max + 1, 0.0);
    for lag in 1..=ext_max {
        let count = n - lag;
        let mut dot = 0.0;
        for t in 0..count {
            dot += scratch.env_centered[t] * scratch.env_centered[t + lag];
        }
        scratch.acf_ext[lag] = (dot / count as f64) / var0;
    }

    let med_acf = percentile(&scratch.acf_ext[lag_min..=lag_max], 50.0);

    let has_rms_mod = if let Some(rms) = rms_env {
        let floor = percentile(rms, 10.0);
        scratch.rms_mod.clear();
        scratch
            .rms_mod
            .extend(rms.iter().map(|&r| (r - floor).max(0.0)));
        true
    } else {
        false
    };

    // 3. Aday skorlama (aksan dengesi + alt-harmonik bastırma + belirgin IOI ipucu)
    let n_cands = lag_max - lag_min + 1;
    scratch.scores.clear();
    scratch.scores.reserve(n_cands);

    for lag in lag_min..=lag_max {
        let bpm_c = 60.0 * fps / lag as f64;
        let prior = if bpm_c < 70.0 {
            (-0.5 * ((70.0 - bpm_c) / 20.0).powi(2)).exp()
        } else if bpm_c > 185.0 {
            (-0.5 * ((bpm_c - 185.0) / 25.0).powi(2)).exp()
        } else {
            1.0
        };

        let base = scratch.acf_ext[lag].max(0.0);
        let half_lag = lag / 2;
        let sub_penalty = if half_lag >= lag_min {
            let hl_lo = half_lag.saturating_sub(1).max(lag_min);
            let hl_hi = (lag.div_ceil(2) + 1).min(ext_max);
            let half_acf = scratch.acf_ext[hl_lo..=hl_hi]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            if half_acf > 0.80 * base {
                let (balance, bal_thresh) = if has_rms_mod {
                    (
                        compute_even_odd_amp_balance(&scratch.rms_mod, lag as f64 * 0.5),
                        0.40,
                    )
                } else {
                    (
                        compute_even_odd_balance(&scratch.env_centered, lag as f64 * 0.5),
                        0.78,
                    )
                };
                if balance >= bal_thresh {
                    0.65
                } else {
                    1.0
                }
            } else {
                1.0
            }
        } else {
            1.0
        };

        let ioi_bonus = match ioi_bpm {
            Some(target) if ((bpm_c / target) - 1.0).abs() < 0.08 => 1.15,
            _ => 1.0,
        };

        scratch.scores.push(base * prior * sub_penalty * ioi_bonus);
    }

    let mut best_idx = 0usize;
    let mut best_s = scratch.scores[0];
    for (idx, &s) in scratch.scores.iter().enumerate() {
        if s > best_s {
            best_s = s;
            best_idx = idx;
        }
    }
    let mut best_lag = lag_min + best_idx;

    // Çift-tempo / yarı-tempo çoklu kanıt kontrolü (karşılıklı dışlayıcı):
    // Doğrusal RMS enerjisi mevcutsa log-sıkıştırmanın gizlediği vuruş/alt-bölüm kontrastını ölçer.
    let demote_thresh = if has_rms_mod { 0.35 } else { 0.72 };
    let strong_bal_thresh = if has_rms_mod { 0.42 } else { 0.85 };

    let double_lag = 2 * best_lag;
    let mut demoted = false;
    if double_lag <= lag_max {
        let acf_fast = scratch.acf_ext[best_lag].max(0.0);
        let acf_slow = scratch.acf_ext[double_lag].max(0.0);
        let balance = if has_rms_mod {
            compute_even_odd_amp_balance(&scratch.rms_mod, best_lag as f64)
        } else {
            compute_even_odd_balance(&scratch.env_centered, best_lag as f64)
        };
        if acf_slow >= 0.80 * acf_fast && balance < demote_thresh {
            best_lag = double_lag;
            best_idx = best_lag - lag_min;
            best_s = scratch.scores[best_idx];
            demoted = true;
        }
    }

    // Ters durum: seçilen `best_lag` 2-vuruş (half-time) adayına takıldıysa ve yukarıda
    // aşağı çekilmediyse, `half_lag` hem güçlü ACF hem de dengeli çift/tek enerji taşıyorsa üst kata geç.
    if !demoted {
        let hl_a = best_lag / 2;
        let hl_b = best_lag.div_ceil(2);
        let half_lag = if hl_b <= lag_max
            && hl_a >= lag_min
            && scratch.acf_ext[hl_b] > scratch.acf_ext[hl_a]
        {
            hl_b
        } else {
            hl_a
        };
        if half_lag >= lag_min {
            let acf_slow = scratch.acf_ext[best_lag].max(0.0);
            let acf_fast = scratch.acf_ext[half_lag].max(0.0);
            let balance = if has_rms_mod {
                compute_even_odd_amp_balance(&scratch.rms_mod, best_lag as f64 * 0.5)
            } else {
                compute_even_odd_balance(&scratch.env_centered, best_lag as f64 * 0.5)
            };
            let fast_bpm = 60.0 * fps / half_lag as f64;
            let ioi_favors_fast = ioi_bpm
                .map(|t| (fast_bpm / t - 1.0).abs() < 0.08)
                .unwrap_or(false)
                || step1_ioi_bpm
                    .map(|t| (fast_bpm / t - 1.0).abs() < 0.08)
                    .unwrap_or(false);
            let min_strong_acf = if has_rms_mod { 0.28 } else { 0.72 };
            let strong_promote =
                acf_fast >= min_strong_acf * acf_slow && balance >= strong_bal_thresh;
            let ioi_promote = acf_fast >= 0.72 * acf_slow && ioi_favors_fast && balance >= 0.30;
            if strong_promote || ioi_promote {
                best_lag = half_lag;
                best_idx = best_lag - lag_min;
                best_s = scratch.scores[best_idx];
            }
        }
    }

    // Oktav-dışı en güçlü ikinci aday
    let mut second_non_octave = 0.0_f64;
    for (idx, &s) in scratch.scores.iter().enumerate() {
        let lag = lag_min + idx;
        let ratio = lag as f64 / best_lag as f64;
        let near_fundamental = (ratio - 1.0).abs() <= 0.15;
        let near_double = (ratio - 2.0).abs() <= 0.25;
        let near_half = (ratio - 0.5).abs() <= 0.10;
        if !near_fundamental && !near_double && !near_half && s > second_non_octave {
            second_non_octave = s;
        }
    }
    let non_octave_ratio = if best_s > 1e-12 {
        second_non_octave / best_s
    } else {
        1.0
    };

    // 4. Parabolik interpolasyon (skor eğrisi yerine gerçek ACF komşuluğunda)
    let refined_lag = if best_lag > lag_min && best_lag < lag_max {
        let y0 = scratch.acf_ext[best_lag - 1];
        let y1 = scratch.acf_ext[best_lag];
        let y2 = scratch.acf_ext[best_lag + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-12 {
            best_lag as f64 + (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
        } else {
            best_lag as f64
        }
    } else {
        best_lag as f64
    };

    // 5. Oktav düzeltmesi [bpm_min, bpm_max]
    let mut bpm = 60.0 * fps / refined_lag;
    while bpm < bpm_min {
        bpm *= 2.0;
    }
    while bpm > bpm_max {
        bpm *= 0.5;
    }

    let pulse_clarity = scratch.acf_ext[best_lag].clamp(0.0, 1.0);
    let acf_prominence = scratch.acf_ext[best_lag] - med_acf;
    let bar_lag = (2 * best_lag).min(ext_max);
    let bar_consistency = scratch.acf_ext[bar_lag].clamp(0.0, 1.0);

    let subdivision_strength = if best_lag / 2 >= 1 {
        let hl_lo = (best_lag / 2).saturating_sub(1).max(1);
        let hl_hi = (best_lag.div_ceil(2) + 1).min(ext_max);
        let half_acf = scratch.acf_ext[hl_lo..=hl_hi]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        (half_acf / 0.70).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Some(AcfCandidateResult {
        best_lag,
        ext_max,
        bpm,
        pulse_clarity,
        acf_prominence,
        non_octave_ratio,
        bar_consistency,
        subdivision_strength,
    })
}

struct WindowConsensus {
    med_bpm: f64,
    med_pulse: f64,
    exact_agree_ratio: f64,
    octave_conflict_ratio: f64,
    active_windows: usize,
}

/// 8.0s örtüşen pencerelerde (sessiz/akısız pencereleri dışlayarak) gerçek BPM uzlaşısını
/// oktav ailesi çatışmasından ayrı olarak ölçer.
fn windowed_acf_consensus(
    onset_env: &[f64],
    rms_env: Option<&[f64]>,
    fps: f64,
    bpm_min: f64,
    bpm_max: f64,
    global_env_max: f64,
    scratch: &mut AcfScratch,
) -> Option<WindowConsensus> {
    let n = onset_env.len();
    let win_frames = (8.0 * fps).round() as usize;
    // Uzun kayıtlarda gereksiz CPU yükünü önlemek için adımı 2.0s–3.0s arasında tut
    let step_sec = if n as f64 / fps > 90.0 { 3.0 } else { 2.0 };
    let step_frames = (step_sec * fps).round().max(1.0) as usize;
    if n < win_frames {
        return None;
    }

    let mut local_bpms = Vec::new();
    let mut local_pulses = Vec::new();
    let mut start = 0usize;
    while start + win_frames <= n {
        let slice = &onset_env[start..start + win_frames];
        let win_max = slice.iter().copied().fold(0.0_f64, f64::max);
        // Sessiz veya düşük akılı pencereleri dışla
        if win_max >= 0.15 * global_env_max {
            let rms_slice = rms_env.and_then(|r| r.get(start..start + win_frames));
            if let Some(res) = compute_acf_candidates_with_scratch(
                slice, rms_slice, fps, bpm_min, bpm_max, None, None, scratch,
            ) {
                local_bpms.push(res.bpm);
                local_pulses.push(res.pulse_clarity);
            }
        }
        start += step_frames;
    }

    let active_windows = local_pulses.len();
    if active_windows < 2 {
        return None;
    }

    let med_pulse = percentile(&local_pulses, 50.0);
    let med_bpm = percentile(&local_bpms, 50.0);

    let mut exact_agree = 0usize;
    let mut octave_conflict = 0usize;
    for &b in &local_bpms {
        if ((b / med_bpm) - 1.0).abs() <= 0.06 {
            exact_agree += 1;
        } else if ((b / (med_bpm * 2.0)) - 1.0).abs() <= 0.06
            || ((b / (med_bpm * 0.5)) - 1.0).abs() <= 0.06
        {
            octave_conflict += 1;
        }
    }

    Some(WindowConsensus {
        med_bpm,
        med_pulse,
        exact_agree_ratio: exact_agree as f64 / active_windows as f64,
        octave_conflict_ratio: octave_conflict as f64 / active_windows as f64,
        active_windows,
    })
}

struct DpBeatMetrics {
    beat_regularity: f64,
    beat_phase_consistency: f64,
    offbeat_energy_ratio: f64,
    tempo_stability: f64,
}

/// Global BPM tahmininin beklenen periyodu `tau*` etrafında tek-geçişli hafif
/// Dinamik Programlama vuruş takibi (`O(n_frames)` bellek, ek decode yok).
/// Alt-bölüm kilitlenmesini önlemek için geçiş penceresi `[0.65 * tau*, 1.35 * tau*]` ile sınırlıdır.
fn track_beats_dp(onset_env: &[f64], bpm: f64, fps: f64) -> Option<DpBeatMetrics> {
    if !bpm.is_finite() || bpm <= 0.0 || !fps.is_finite() || fps <= 0.0 {
        return None;
    }
    let period = 60.0 * fps / bpm;
    let n = onset_env.len();
    if period < 3.0 || n < (2.5 * period).ceil() as usize {
        return None;
    }

    // Yerel ortalama çıkarılmış ve p95 ile ölçeklenmiş onset puanı
    let win = (0.5 * fps).round().max(3.0) as usize;
    let half = win / 2;
    let mut onset_norm = vec![0.0_f64; n];
    for (i, dst) in onset_norm.iter_mut().enumerate().take(n) {
        let start = i.saturating_sub(half);
        let end = (i + win - half).min(n);
        let actual_len = (end - start).max(1) as f64;
        let local_mean: f64 = onset_env[start..end].iter().sum::<f64>() / actual_len;
        *dst = (onset_env[i] - local_mean).max(0.0);
    }
    let scale = percentile(&onset_norm, 95.0);
    if scale <= 1e-9 {
        return None;
    }
    for v in &mut onset_norm {
        *v /= scale;
    }

    let d_min = ((0.65 * period).floor() as usize).max(2);
    let d_max = ((1.35 * period).ceil() as usize).min(n - 1);
    if d_max <= d_min {
        return None;
    }

    let lambda = 1.5_f64;
    let penalties: Vec<f64> = (d_min..=d_max)
        .map(|d| lambda * ((d as f64) / period).ln().powi(2))
        .collect();

    let mut cum_score = vec![0.0_f64; n];
    let mut backlink = vec![-1_i32; n];

    for t in 0..n {
        let mut best_prev_score = 0.0_f64;
        let mut best_prev_idx = -1_i32;
        if t >= d_min {
            let max_d = d_max.min(t);
            for d in d_min..=max_d {
                let prev = t - d;
                let cand = cum_score[prev] - penalties[d - d_min];
                if cand > best_prev_score {
                    best_prev_score = cand;
                    best_prev_idx = prev as i32;
                }
            }
        }
        cum_score[t] = onset_norm[t] + best_prev_score;
        backlink[t] = best_prev_idx;
    }

    let tail_start = n.saturating_sub((1.5 * period).ceil() as usize);
    let mut best_end = tail_start;
    let mut best_end_score = f64::NEG_INFINITY;
    for (t, &sc) in cum_score.iter().enumerate().skip(tail_start) {
        if sc > best_end_score {
            best_end_score = sc;
            best_end = t;
        }
    }

    let mut beats = Vec::with_capacity((n as f64 / period).ceil() as usize + 2);
    let mut cur = best_end as i32;
    while cur >= 0 {
        let idx = cur as usize;
        beats.push(idx);
        cur = backlink[idx];
    }
    beats.reverse();

    if beats.len() < 3 {
        return None;
    }

    // Zayıf ritmik sinyalde sahte kilitlenmeyi önle
    let mean_beat_onset = beats.iter().map(|&b| onset_norm[b]).sum::<f64>() / beats.len() as f64;
    let mean_all_onset = onset_norm.iter().sum::<f64>() / n as f64;
    if mean_beat_onset <= 1.15 * mean_all_onset {
        return None;
    }

    let dp_ibis: Vec<f64> = beats.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
    let mean_ibi = dp_ibis.iter().sum::<f64>() / dp_ibis.len() as f64;
    let var_ibi =
        dp_ibis.iter().map(|&x| (x - mean_ibi).powi(2)).sum::<f64>() / dp_ibis.len() as f64;
    let beat_regularity = (1.0 - var_ibi.sqrt() / (mean_ibi + 1e-9)).clamp(0.0, 1.0);

    // Dairesel faz tutarlılığı (period modunda R vektörü)
    let mut cos_sum = 0.0_f64;
    let mut sin_sum = 0.0_f64;
    for &b in &beats {
        let theta = 2.0 * std::f64::consts::PI * (b as f64) / period;
        cos_sum += theta.cos();
        sin_sum += theta.sin();
    }
    let m = beats.len() as f64;
    let beat_phase_consistency =
        ((cos_sum * cos_sum + sin_sum * sin_sum).sqrt() / m).clamp(0.0, 1.0);

    // Vuruş vs vuruş-arası (off-beat) enerji oranı
    let mut beat_e = 0.0_f64;
    for &b in &beats {
        let lo = b.saturating_sub(1);
        let hi = (b + 1).min(n - 1);
        let pk = onset_norm[lo..=hi].iter().copied().fold(0.0_f64, f64::max);
        beat_e += pk;
    }
    let mut offbeat_e = 0.0_f64;
    for w in beats.windows(2) {
        let len = (w[1] - w[0]) as f64;
        let o_lo = w[0] + (0.20 * len).round() as usize;
        let o_hi = w[0] + (0.80 * len).round() as usize;
        if o_hi > o_lo && o_hi < n {
            let pk = onset_norm[o_lo..=o_hi]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            offbeat_e += pk;
        }
    }
    let offbeat_energy_ratio = (offbeat_e / (beat_e + offbeat_e + 1e-12)).clamp(0.0, 1.0);

    // Ardışık vuruş aralıklarının yerel kararlılığı
    let tempo_stability = if dp_ibis.len() >= 2 {
        let step_diff: f64 = dp_ibis
            .windows(2)
            .map(|w| (w[1] - w[0]).abs() / period)
            .sum::<f64>()
            / (dp_ibis.len() - 1) as f64;
        (1.0 - step_diff).clamp(0.0, 1.0)
    } else {
        beat_regularity
    };

    Some(DpBeatMetrics {
        beat_regularity,
        beat_phase_consistency,
        offbeat_energy_ratio,
        tempo_stability,
    })
}

/// Yansız otokorelasyon + aksan-duyarlı oktav ayrımı + belirgin çok-katlı IOI ipucu
/// + parabolik interpolasyon + pencereli tempo uzlaşısı ve çatışma reddi.
pub fn analyze_tempo(
    onset_env: &[f64],
    sr: u32,
    hop_length: usize,
    bpm_min: f64,
    bpm_max: f64,
) -> TempoAnalysis {
    analyze_tempo_with_rms(onset_env, None, sr, hop_length, bpm_min, bpm_max)
}

/// Doğrusal RMS enerji zarfı desteğiyle tempo analizi (mevcutsa log-sıkıştırılmış
/// onset zarfının gizlediği vuruş/alt-bölüm aksan kontrastını korur).
pub fn analyze_tempo_with_rms(
    onset_env: &[f64],
    rms_env: Option<&[f64]>,
    sr: u32,
    hop_length: usize,
    bpm_min: f64,
    bpm_max: f64,
) -> TempoAnalysis {
    if sr == 0 || hop_length == 0 {
        return unmeasurable_tempo();
    }
    let fps = sr as f64 / hop_length as f64;
    let n = onset_env.len();
    let dur_sec = n as f64 / fps;
    let env_max = onset_env.iter().copied().fold(0.0_f64, f64::max);

    if n < 16 || dur_sec < 1.5 || env_max <= 1e-9 {
        return unmeasurable_tempo();
    }

    let rms_aligned = rms_env.filter(|r| r.len() == n);
    let (_, peak_times) = pick_onset_peaks(onset_env, sr, hop_length, 0.25, 0.35, 0.08);
    let (salient_ioi_bpm, step1_ioi_bpm, salient_count) =
        extract_salient_ioi_bpm(onset_env, sr, hop_length);

    let mut scratch = AcfScratch::with_capacity(n);
    let Some(global) = compute_acf_candidates_with_scratch(
        onset_env,
        rms_aligned,
        fps,
        bpm_min,
        bpm_max,
        salient_ioi_bpm,
        step1_ioi_bpm,
        &mut scratch,
    ) else {
        return unmeasurable_tempo();
    };

    let mut bpm = global.bpm;
    let mut pulse_clarity = global.pulse_clarity;
    let acf_prominence = global.acf_prominence;
    let non_octave_ratio = global.non_octave_ratio;
    let bar_consistency = global.bar_consistency;
    let subdivision_strength = global.subdivision_strength;
    let _ = (global.best_lag, global.ext_max);

    let beat_regularity = if peak_times.len() >= 3 {
        let ibis: Vec<f64> = peak_times.windows(2).map(|w| w[1] - w[0]).collect();
        let mean_ibi = ibis.iter().sum::<f64>() / ibis.len() as f64;
        let var_ibi = ibis.iter().map(|&x| (x - mean_ibi).powi(2)).sum::<f64>() / ibis.len() as f64;
        let cv = var_ibi.sqrt() / (mean_ibi + 1e-9);
        (1.0 - cv).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let p90_env = percentile(onset_env, 90.0);
    let med_env = percentile(onset_env, 50.0);
    let onset_strength = if p90_env > 1e-9 {
        ((p90_env - med_env) / p90_env).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // ACF ile belirgin IOI çelişkisi kontrolü (ikisi oktav ilişkili bile değilse ve ACF sınırda ise reddet)
    let ioi_contradicts = match salient_ioi_bpm {
        Some(ioi) if salient_count >= 5 => {
            let harmonic_match = ((bpm / ioi) - 1.0).abs() <= 0.12
                || ((bpm / (ioi * 2.0)) - 1.0).abs() <= 0.12
                || ((bpm / (ioi * 0.5)) - 1.0).abs() <= 0.12;
            !harmonic_match && pulse_clarity < 0.25
        }
        _ => false,
    };

    let has_clear_peak = pulse_clarity >= 0.15 && acf_prominence >= 0.10;
    let has_rhythmic_support = pulse_clarity >= 0.25
        || (peak_times.len() >= 3 && beat_regularity >= 0.30)
        || (acf_prominence >= 0.18 && non_octave_ratio < 0.50);
    let not_ambiguous = pulse_clarity >= 0.30 || non_octave_ratio < 0.95;

    let mut is_reliable =
        has_clear_peak && has_rhythmic_support && not_ambiguous && !ioi_contradicts;
    let mut win_agree_opt: Option<f64> = None;

    // Pencereli ACF doğrulaması:
    // 1) Küresel nabız güçlüyse ama uzun parçada pencereler arası oktav/tempo çatışması varsa yakala
    // 2) Küresel nabız sınırda (0.10..0.15) kaldıysa aktif pencerelerde gerçek aynı-seviye uzlaşısı ara
    if dur_sec >= 14.0 {
        if let Some(win) = windowed_acf_consensus(
            onset_env,
            rms_aligned,
            fps,
            bpm_min,
            bpm_max,
            env_max,
            &mut scratch,
        ) {
            if win.active_windows >= 2 {
                win_agree_opt = Some(win.exact_agree_ratio);
            }
            if is_reliable {
                if win.active_windows >= 3
                    && (win.octave_conflict_ratio >= 0.25
                        || win.exact_agree_ratio < 0.50
                        || (win.exact_agree_ratio < 0.55 && pulse_clarity < 0.35))
                {
                    is_reliable = false;
                }
            } else if !ioi_contradicts
                && pulse_clarity >= 0.10
                && acf_prominence >= 0.10
                && non_octave_ratio < 0.70
                && win.active_windows >= 3
                && win.med_pulse >= 0.16
                && win.exact_agree_ratio >= 0.70
                && win.octave_conflict_ratio < 0.20
            {
                is_reliable = true;
                pulse_clarity = pulse_clarity.max(win.med_pulse);
                if ((bpm / win.med_bpm) - 1.0).abs() > 0.08 {
                    bpm = win.med_bpm;
                }
            }
        }
    }

    if !is_reliable {
        return TempoAnalysis {
            bpm: 0.0,
            pulse_clarity,
            beat_regularity,
            onset_strength,
            bar_consistency,
            subdivision_strength,
            beat_phase_consistency: 0.0,
            offbeat_energy_ratio: 0.0,
            tempo_stability: 0.0,
            is_reliable: false,
            bpm_confidence: 0.0,
        };
    }

    let (dp_reg, beat_phase_consistency, offbeat_energy_ratio, tempo_stability) =
        match track_beats_dp(onset_env, bpm, fps) {
            Some(dp) => (
                dp.beat_regularity,
                dp.beat_phase_consistency,
                dp.offbeat_energy_ratio,
                dp.tempo_stability,
            ),
            None => (beat_regularity, 0.0, 0.0, 0.0),
        };
    let beat_regularity = dp_reg;

    let win_agree = win_agree_opt.unwrap_or_else(|| (1.0 - 0.5 * non_octave_ratio).clamp(0.0, 1.0));
    let bpm_confidence =
        ((pulse_clarity + beat_regularity + (1.0 - non_octave_ratio).clamp(0.0, 1.0) + win_agree)
            / 4.0)
            .clamp(0.0, 1.0);

    TempoAnalysis {
        bpm: (bpm * 100.0).round() / 100.0,
        pulse_clarity,
        beat_regularity,
        onset_strength,
        bar_consistency,
        subdivision_strength,
        beat_phase_consistency,
        offbeat_energy_ratio,
        tempo_stability,
        is_reliable: true,
        bpm_confidence,
    }
}
