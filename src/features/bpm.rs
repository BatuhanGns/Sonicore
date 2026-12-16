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
    /// [0.0, 1.0] aralığında ritmik kanıt tutarlılığı (olasılık değildir).
    pub bpm_confidence: f64,
    /// Global kabul politikası sağlanmasa bile korunan içsel tempo adayı (yoksa 0.0).
    pub raw_bpm_candidate: f64,
    /// Aktif analiz penceresi sayısı.
    pub window_active_count: usize,
    /// Pencereler arası tempo-ailesi (`0.5x`, `1x`, `2x`) ağırlıklı uzlaşı oranı [0.0, 1.0].
    pub window_family_agree_ratio: f64,
    /// Baskın oktav ile ağırlıklı tam uzlaşı oranı [0.0, 1.0].
    pub window_exact_agree_ratio: f64,
    /// Aynı tempo ailesi içindeki oktav bölünme oranı [0.0, 1.0].
    pub window_octave_conflict_ratio: f64,
    /// Güvenilirlik reddi veya düşürme nedeni (tanısal).
    pub rejection_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Copy)]
pub struct BandOnsets<'a> {
    pub low: &'a [f64],
    pub mid: &'a [f64],
    pub high: &'a [f64],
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
        raw_bpm_candidate: 0.0,
        window_active_count: 0,
        window_family_agree_ratio: 0.0,
        window_exact_agree_ratio: 0.0,
        window_octave_conflict_ratio: 0.0,
        rejection_reason: Some("unmeasurable_or_too_short"),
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
fn compute_centered_band_balance(band: &[f64], fps: f64, half_period: f64) -> f64 {
    let n = band.len();
    if n < 16 {
        return 0.0;
    }
    let win = (0.5 * fps).round().max(3.0) as usize;
    let half = win / 2;
    let mut centered = vec![0.0_f64; n];
    for i in 0..n {
        let start = i.saturating_sub(half);
        let end = (i + win - half).min(n);
        let actual_len = (end - start).max(1) as f64;
        let local_mean: f64 = band[start..end].iter().sum::<f64>() / actual_len;
        centered[i] = (band[i] - local_mean).max(0.0);
    }
    compute_even_odd_balance(&centered, half_period)
}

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

#[allow(clippy::too_many_arguments)]
fn compute_acf_candidates_with_scratch(
    onset_env: &[f64],
    rms_env: Option<&[f64]>,
    band_ctx: Option<(&[f64], &[f64])>,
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
            let half_bpm = 60.0 * fps / (lag as f64 * 0.5);
            let acf_ratio_req = if half_bpm >= 165.0 { 0.85 } else { 0.80 };
            if half_acf > acf_ratio_req * base {
                let onset_bal = compute_even_odd_balance(&scratch.env_centered, lag as f64 * 0.5);
                let apply_pen = if has_rms_mod {
                    let rms_bal = compute_even_odd_amp_balance(&scratch.rms_mod, lag as f64 * 0.5);
                    if half_bpm >= 165.0 {
                        rms_bal >= 0.46 && onset_bal >= 0.65
                    } else {
                        rms_bal >= 0.40
                    }
                } else {
                    onset_bal >= 0.78
                };
                if apply_pen {
                    if half_bpm >= 165.0 {
                        0.72
                    } else {
                        0.65
                    }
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
        let onset_bal = compute_even_odd_balance(&scratch.env_centered, best_lag as f64);
        let balance = if has_rms_mod {
            compute_even_odd_amp_balance(&scratch.rms_mod, best_lag as f64)
        } else {
            onset_bal
        };
        let fast_bpm = 60.0 * fps / best_lag as f64;
        let ioi_multi_favors_fast = ioi_bpm
            .map(|t| (fast_bpm / t - 1.0).abs() < 0.08)
            .unwrap_or(false);
        let (low_asym, mid_asym) = match band_ctx {
            Some((low_b, mid_b)) if low_b.len() == n && mid_b.len() == n => {
                let lb = compute_centered_band_balance(low_b, fps, best_lag as f64);
                let mb = compute_centered_band_balance(mid_b, fps, best_lag as f64);
                (lb > 0.0 && lb < 0.58, mb > 0.0 && mb < 0.58)
            }
            _ => (false, false),
        };
        let high_tempo_halftime = (fast_bpm >= 165.0
            && ((acf_slow >= 0.78 * acf_fast && (onset_bal < 0.65 || balance < 0.45))
                || (acf_slow >= 0.90 * acf_fast && !ioi_multi_favors_fast)))
            || (fast_bpm >= 158.0
                && acf_slow >= 0.72 * acf_fast
                && !ioi_multi_favors_fast
                && (low_asym || mid_asym));

        if (acf_slow >= 0.80 * acf_fast && balance < demote_thresh) || high_tempo_halftime {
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
            let onset_bal = compute_even_odd_balance(&scratch.env_centered, best_lag as f64 * 0.5);
            let balance = if has_rms_mod {
                compute_even_odd_amp_balance(&scratch.rms_mod, best_lag as f64 * 0.5)
            } else {
                onset_bal
            };
            let fast_bpm = 60.0 * fps / half_lag as f64;
            let ioi_favors_fast = ioi_bpm
                .map(|t| (fast_bpm / t - 1.0).abs() < 0.08)
                .unwrap_or(false)
                || step1_ioi_bpm
                    .map(|t| (fast_bpm / t - 1.0).abs() < 0.08)
                    .unwrap_or(false);
            let (min_strong_acf, bal_req, onset_ok) = if fast_bpm >= 165.0 {
                let b_req = if has_rms_mod { 0.50 } else { 0.85 };
                let o_ok = if has_rms_mod { onset_bal >= 0.60 } else { true };
                (if has_rms_mod { 0.65 } else { 0.78 }, b_req, o_ok)
            } else {
                (
                    if has_rms_mod { 0.28 } else { 0.72 },
                    strong_bal_thresh,
                    true,
                )
            };
            let slow_bpm = 60.0 * fps / best_lag as f64;
            let band_trap_promote = if slow_bpm < 72.0 && (120.0..=144.0).contains(&fast_bpm) {
                match band_ctx {
                    Some((low_b, _)) if low_b.len() == n => {
                        let low_bal =
                            compute_centered_band_balance(low_b, fps, best_lag as f64 * 0.5);
                        acf_fast >= 0.42 * acf_slow && low_bal >= 0.42 && onset_bal >= 0.48
                    }
                    _ => false,
                }
            } else {
                false
            };
            let strong_promote =
                acf_fast >= min_strong_acf * acf_slow && balance >= bal_req && onset_ok;
            let ioi_promote = if fast_bpm >= 165.0 {
                let multi_favors_fast = ioi_bpm
                    .map(|t| (fast_bpm / t - 1.0).abs() < 0.08)
                    .unwrap_or(false);
                acf_fast >= 0.85 * acf_slow
                    && multi_favors_fast
                    && balance >= 0.52
                    && onset_bal >= 0.65
            } else {
                acf_fast >= 0.72 * acf_slow && ioi_favors_fast && balance >= 0.30
            };
            if strong_promote || ioi_promote || band_trap_promote {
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
    family_agree_ratio: f64,
    second_family_ratio: f64,
    exact_agree_ratio: f64,
    octave_conflict_ratio: f64,
    active_windows: usize,
    contiguous_octave_split: bool,
}

fn weighted_median(pairs: &[(f64, f64)]) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = sorted.iter().map(|p| p.1).sum();
    if total_w <= 1e-12 {
        return sorted[sorted.len() / 2].0;
    }
    let half_w = 0.5 * total_w;
    let mut acc = 0.0;
    for &(v, w) in &sorted {
        acc += w;
        if acc >= half_w {
            return v;
        }
    }
    sorted.last().unwrap().0
}

/// 6.0s örtüşen pencerelerde (sessiz/akısız pencereleri dışlayarak) nabız-ağırlıklı
/// tempo-ailesi (`0.5x`, `1x`, `2x`) uzlaşısını ve oktav bölünmesini ölçer.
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
    let step_sec = if n as f64 / fps > 90.0 { 2.5 } else { 1.5 };
    let step_frames = (step_sec * fps).round().max(1.0) as usize;
    if n < win_frames {
        return None;
    }

    let mut local_bpms = Vec::new();
    let mut local_pulses = Vec::new();
    let mut local_weights = Vec::new();
    let mut start = 0usize;
    while start + win_frames <= n {
        let slice = &onset_env[start..start + win_frames];
        let win_max = slice.iter().copied().fold(0.0_f64, f64::max);
        if win_max >= 0.12 * global_env_max {
            let rms_slice = rms_env.and_then(|r| r.get(start..start + win_frames));
            if let Some(res) = compute_acf_candidates_with_scratch(
                slice, rms_slice, None, fps, bpm_min, bpm_max, None, None, scratch,
            ) {
                let w = res.pulse_clarity.max(0.05) * (0.5 + res.acf_prominence.clamp(0.0, 0.5));
                local_bpms.push(res.bpm);
                local_pulses.push(res.pulse_clarity);
                local_weights.push(w);
            }
        }
        start += step_frames;
    }

    let active_windows = local_pulses.len();
    if active_windows < 2 {
        return None;
    }

    let total_w: f64 = local_weights.iter().sum::<f64>().max(1e-12);
    let med_pulse = percentile(&local_pulses, 50.0);

    // En yüksek ağırlıklı tempo ailesini bul (T, 2T, T/2 içinde ±%7)
    let mut best_anchor = local_bpms[0];
    let mut best_fam_w = -1.0_f64;
    for &anchor in &local_bpms {
        let mut fw = 0.0;
        for (&b, &w) in local_bpms.iter().zip(local_weights.iter()) {
            if ((b / anchor) - 1.0).abs() <= 0.07
                || ((b / (anchor * 2.0)) - 1.0).abs() <= 0.07
                || ((b / (anchor * 0.5)) - 1.0).abs() <= 0.07
            {
                fw += w;
            }
        }
        if fw > best_fam_w {
            best_fam_w = fw;
            best_anchor = anchor;
        }
    }

    // Kazanan aile içinde baskın oktavı ayır
    let mut half_items = Vec::new();
    let mut base_items = Vec::new();
    let mut dbl_items = Vec::new();
    let mut w_half = 0.0;
    let mut w_base = 0.0;
    let mut w_dbl = 0.0;
    for (&b, &w) in local_bpms.iter().zip(local_weights.iter()) {
        if ((b / best_anchor) - 1.0).abs() <= 0.07 {
            base_items.push((b, w));
            w_base += w;
        } else if ((b / (best_anchor * 2.0)) - 1.0).abs() <= 0.07 {
            dbl_items.push((b, w));
            w_dbl += w;
        } else if ((b / (best_anchor * 0.5)) - 1.0).abs() <= 0.07 {
            half_items.push((b, w));
            w_half += w;
        }
    }

    let (dom_items, dom_w) = if w_base >= w_half && w_base >= w_dbl {
        (&base_items, w_base)
    } else if w_dbl >= w_half {
        (&dbl_items, w_dbl)
    } else {
        (&half_items, w_half)
    };

    let med_bpm = weighted_median(dom_items);
    let family_agree_ratio = (best_fam_w / total_w).clamp(0.0, 1.0);

    // Baskın aile dışındaki en güçlü ikinci (oktav-dışı) tempo ailesi ağırlığı
    let mut second_fam_w = 0.0_f64;
    for &anchor in &local_bpms {
        let in_best_fam = ((anchor / best_anchor) - 1.0).abs() <= 0.07
            || ((anchor / (best_anchor * 2.0)) - 1.0).abs() <= 0.07
            || ((anchor / (best_anchor * 0.5)) - 1.0).abs() <= 0.07;
        if in_best_fam {
            continue;
        }
        let mut fw = 0.0;
        for (&b, &w) in local_bpms.iter().zip(local_weights.iter()) {
            if ((b / anchor) - 1.0).abs() <= 0.07
                || ((b / (anchor * 2.0)) - 1.0).abs() <= 0.07
                || ((b / (anchor * 0.5)) - 1.0).abs() <= 0.07
            {
                fw += w;
            }
        }
        if fw > second_fam_w {
            second_fam_w = fw;
        }
    }
    let second_family_ratio = (second_fam_w / total_w).clamp(0.0, 1.0);
    let exact_agree_ratio = (dom_w / total_w).clamp(0.0, 1.0);
    let octave_conflict_ratio = ((best_fam_w - dom_w) / total_w).clamp(0.0, 1.0);

    // İki bitişik yarıya bölünmüş gerçek oktav değişimi (ör. ilk yarı 70, ikinci yarı 140)
    let mut oct_labels = Vec::with_capacity(local_bpms.len());
    for &b in &local_bpms {
        if ((b / med_bpm) - 1.0).abs() <= 0.07 {
            oct_labels.push(1_i8);
        } else if ((b / (med_bpm * 2.0)) - 1.0).abs() <= 0.07
            || ((b / (med_bpm * 0.5)) - 1.0).abs() <= 0.07
        {
            oct_labels.push(2_i8);
        }
    }
    let runs = oct_labels.windows(2).filter(|w| w[0] != w[1]).count()
        + usize::from(!oct_labels.is_empty());
    let contiguous_octave_split = runs == 2 && octave_conflict_ratio >= 0.35;

    Some(WindowConsensus {
        med_bpm,
        med_pulse,
        family_agree_ratio,
        second_family_ratio,
        exact_agree_ratio,
        octave_conflict_ratio,
        active_windows,
        contiguous_octave_split,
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
    analyze_tempo_with_bands(onset_env, rms_env, None, sr, hop_length, bpm_min, bpm_max)
}

fn normalize_band_if_active(band: &[f64]) -> (Vec<f64>, f64) {
    if band.is_empty() {
        return (Vec::new(), 0.0);
    }
    let p95 = percentile(band, 95.0);
    if p95 <= 1e-6 {
        return (vec![0.0; band.len()], 0.0);
    }
    let p50 = percentile(band, 50.0);
    let snr = ((p95 - p50) / (p95 + 1e-9)).clamp(0.0, 1.0);
    if snr < 0.20 {
        return (vec![0.0; band.len()], 0.0);
    }
    let norm = band.iter().map(|&v| (v / p95).clamp(0.0, 2.5)).collect();
    (norm, snr)
}

/// Doğrusal RMS enerji zarfı ve frekans-seçici ritmik bantlarla (40-150 Hz, 150-2000 Hz,
/// 2000-8000 Hz) tempo analizi.
pub fn analyze_tempo_with_bands(
    onset_env: &[f64],
    rms_env: Option<&[f64]>,
    bands: Option<BandOnsets<'_>>,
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

    let aligned_bands = bands.filter(|b| b.low.len() == n && b.mid.len() == n && b.high.len() == n);
    let (low_norm, low_snr, mid_norm, mid_snr, high_norm, high_snr) = match aligned_bands {
        Some(b) => {
            let (ln, ls) = normalize_band_if_active(b.low);
            let (mn, ms) = normalize_band_if_active(b.mid);
            let (hn, hs) = normalize_band_if_active(b.high);
            (ln, ls, mn, ms, hn, hs)
        }
        None => (Vec::new(), 0.0, Vec::new(), 0.0, Vec::new(), 0.0),
    };
    let band_ctx = if !low_norm.is_empty() && !mid_norm.is_empty() {
        Some((low_norm.as_slice(), mid_norm.as_slice()))
    } else {
        None
    };

    let mut scratch = AcfScratch::with_capacity(n);
    let Some(mut global) = compute_acf_candidates_with_scratch(
        onset_env,
        rms_aligned,
        band_ctx,
        fps,
        bpm_min,
        bpm_max,
        salient_ioi_bpm,
        step1_ioi_bpm,
        &mut scratch,
    ) else {
        return unmeasurable_tempo();
    };

    let mut balanced_env_storage: Option<Vec<f64>> = None;
    if aligned_bands.is_some() && (global.pulse_clarity < 0.30 || global.non_octave_ratio >= 0.92) {
        let broad_p95 = percentile(onset_env, 95.0).max(1e-6);
        let w_sum = 0.40 + 0.35 * low_snr + 0.15 * mid_snr + 0.10 * high_snr;
        if w_sum > 0.45 {
            let mut bal_env = Vec::with_capacity(n);
            for i in 0..n {
                let b_n = (onset_env[i] / broad_p95).clamp(0.0, 2.5);
                let val = (0.40 * b_n
                    + 0.35 * low_snr * low_norm[i]
                    + 0.15 * mid_snr * mid_norm[i]
                    + 0.10 * high_snr * high_norm[i])
                    / w_sum;
                bal_env.push(val * broad_p95);
            }
            let (bal_ioi, bal_step1, _) = extract_salient_ioi_bpm(&bal_env, sr, hop_length);
            if let Some(bal_res) = compute_acf_candidates_with_scratch(
                &bal_env,
                rms_aligned,
                band_ctx,
                fps,
                bpm_min,
                bpm_max,
                bal_ioi.or(salient_ioi_bpm),
                bal_step1.or(step1_ioi_bpm),
                &mut scratch,
            ) {
                let improves_clarity = bal_res.pulse_clarity >= global.pulse_clarity + 0.03;
                let reduces_ambiguity = bal_res.non_octave_ratio <= global.non_octave_ratio - 0.10
                    && bal_res.pulse_clarity >= 0.22
                    && bal_res.acf_prominence >= 0.12;
                if improves_clarity || reduces_ambiguity {
                    global = bal_res;
                    balanced_env_storage = Some(bal_env);
                }
            }
        }
    }
    let active_onset_env: &[f64] = balanced_env_storage.as_deref().unwrap_or(onset_env);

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
    let mut rejection_reason: Option<&'static str> = if is_reliable {
        None
    } else if ioi_contradicts {
        Some("ioi_contradicts_acf")
    } else if !has_clear_peak {
        Some("weak_acf_peak")
    } else if !has_rhythmic_support {
        Some("insufficient_rhythmic_support")
    } else {
        Some("ambiguous_non_octave_peaks")
    };

    let mut win_agree_opt: Option<f64> = None;
    let mut win_active_count = 0usize;
    let mut win_family_agree = 0.0_f64;
    let mut win_exact_agree = 0.0_f64;
    let mut win_oct_conflict = 0.0_f64;
    let mut reduced_conf_override: Option<f64> = None;

    if dur_sec >= 14.0 {
        if let Some(win) = windowed_acf_consensus(
            active_onset_env,
            rms_aligned,
            fps,
            bpm_min,
            bpm_max,
            env_max,
            &mut scratch,
        ) {
            win_active_count = win.active_windows;
            win_family_agree = win.family_agree_ratio;
            win_exact_agree = win.exact_agree_ratio;
            win_oct_conflict = win.octave_conflict_ratio;

            if win.active_windows >= 2 {
                win_agree_opt = Some(
                    (0.70 * win.exact_agree_ratio + 0.30 * win.family_agree_ratio).clamp(0.0, 1.0),
                );
            }
            if is_reliable {
                if win.active_windows >= 3 {
                    let fam_thresh = if (pulse_clarity >= 0.50 && win.exact_agree_ratio >= 0.50)
                        || pulse_clarity >= 0.65
                    {
                        0.55
                    } else {
                        0.62
                    };
                    if win.family_agree_ratio < fam_thresh {
                        let competing_second_family = win.second_family_ratio >= 0.32
                            && win.second_family_ratio >= 0.65 * win.family_agree_ratio;
                        let can_preserve_family = !competing_second_family
                            && pulse_clarity >= 0.28
                            && acf_prominence >= 0.14
                            && onset_strength >= 0.15
                            && (beat_regularity >= 0.40 || win.med_pulse >= 0.25)
                            && win.family_agree_ratio >= 0.33
                            && non_octave_ratio < 0.85;
                        if can_preserve_family {
                            let same_or_oct = ((bpm / win.med_bpm) - 1.0).abs() <= 0.08
                                || ((bpm / (win.med_bpm * 2.0)) - 1.0).abs() <= 0.08
                                || ((bpm / (win.med_bpm * 0.5)) - 1.0).abs() <= 0.08;
                            if !same_or_oct
                                && win.family_agree_ratio >= 0.45
                                && win.med_pulse >= 0.30
                            {
                                bpm = win.med_bpm;
                            }
                            let ev = (0.35 * pulse_clarity
                                + 0.25 * beat_regularity
                                + 0.20 * win.family_agree_ratio
                                + 0.20 * (1.0 - non_octave_ratio).clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                            reduced_conf_override = Some((0.35 + 0.10 * ev).clamp(0.35, 0.45));
                            rejection_reason = Some("window_tempo_family_disagreement");
                        } else {
                            is_reliable = false;
                            rejection_reason = Some("window_tempo_family_disagreement");
                        }
                    } else if win.contiguous_octave_split {
                        is_reliable = false;
                        rejection_reason = Some("window_contiguous_octave_split");
                    } else if win.exact_agree_ratio < 0.50 && pulse_clarity < 0.35 {
                        let can_preserve_low_exact = pulse_clarity >= 0.28
                            && acf_prominence >= 0.14
                            && win.family_agree_ratio >= 0.60
                            && beat_regularity >= 0.45
                            && non_octave_ratio < 0.85;
                        if can_preserve_low_exact {
                            let ev = (0.35 * pulse_clarity
                                + 0.25 * beat_regularity
                                + 0.20 * win.family_agree_ratio
                                + 0.20 * (1.0 - non_octave_ratio).clamp(0.0, 1.0))
                            .clamp(0.0, 1.0);
                            reduced_conf_override = Some((0.35 + 0.10 * ev).clamp(0.35, 0.45));
                            rejection_reason = Some("window_low_exact_agreement");
                        } else {
                            is_reliable = false;
                            rejection_reason = Some("window_low_exact_agreement");
                        }
                    } else {
                        // Aile uzlaşısı sağlanmışsa, global ve pencere oktavını tutarlı hale getir
                        let same_octave = ((bpm / win.med_bpm) - 1.0).abs() <= 0.08;
                        let octave_related = ((bpm / (win.med_bpm * 2.0)) - 1.0).abs() <= 0.08
                            || ((bpm / (win.med_bpm * 0.5)) - 1.0).abs() <= 0.08;
                        if !same_octave
                            && !octave_related
                            && win.family_agree_ratio >= 0.72
                            && win.exact_agree_ratio >= 0.55
                        {
                            bpm = win.med_bpm;
                            pulse_clarity = pulse_clarity.max(win.med_pulse);
                        }
                    }
                }
            } else if !ioi_contradicts
                && pulse_clarity >= 0.10
                && acf_prominence >= 0.09
                && non_octave_ratio < 0.75
                && onset_strength >= 0.15
                && win.active_windows >= 3
                && win.med_pulse >= 0.18
                && win.family_agree_ratio >= 0.70
                && win.exact_agree_ratio >= 0.60
            {
                is_reliable = true;
                rejection_reason = None;
                pulse_clarity = pulse_clarity.max(win.med_pulse);
                if ((bpm / win.med_bpm) - 1.0).abs() > 0.08 {
                    bpm = win.med_bpm;
                }
            }
        }
    }

    let win_agree = win_agree_opt.unwrap_or_else(|| (1.0 - 0.5 * non_octave_ratio).clamp(0.0, 1.0));

    if !is_reliable {
        let uncertain_conf = (((pulse_clarity
            + beat_regularity
            + (1.0 - non_octave_ratio).clamp(0.0, 1.0)
            + win_agree)
            / 4.0)
            * 0.45)
            .clamp(0.0, 0.40);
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
            bpm_confidence: uncertain_conf,
            raw_bpm_candidate: (bpm * 100.0).round() / 100.0,
            window_active_count: win_active_count,
            window_family_agree_ratio: win_family_agree,
            window_exact_agree_ratio: win_exact_agree,
            window_octave_conflict_ratio: win_oct_conflict,
            rejection_reason,
        };
    }

    let (dp_reg, beat_phase_consistency, offbeat_energy_ratio, tempo_stability) =
        match track_beats_dp(active_onset_env, bpm, fps) {
            Some(dp) => (
                dp.beat_regularity,
                dp.beat_phase_consistency,
                dp.offbeat_energy_ratio,
                dp.tempo_stability,
            ),
            None => (beat_regularity, 0.0, 0.0, 0.0),
        };
    let beat_regularity = dp_reg;

    let raw_conf =
        ((pulse_clarity + beat_regularity + (1.0 - non_octave_ratio).clamp(0.0, 1.0) + win_agree)
            / 4.0)
            .clamp(0.0, 1.0);
    let bpm_confidence = match reduced_conf_override {
        Some(rc) => rc.min(raw_conf.max(0.35)),
        None => raw_conf,
    };

    let rounded_bpm = (bpm * 100.0).round() / 100.0;
    TempoAnalysis {
        bpm: rounded_bpm,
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
        raw_bpm_candidate: rounded_bpm,
        window_active_count: win_active_count,
        window_family_agree_ratio: win_family_agree,
        window_exact_agree_ratio: win_exact_agree,
        window_octave_conflict_ratio: win_oct_conflict,
        rejection_reason,
    }
}
