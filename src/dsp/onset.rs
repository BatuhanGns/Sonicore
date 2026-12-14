use ndarray::Array2;

/// Log-sıkıştırılmış yarı-doğrultulmuş Spektral Akı (Spectral Flux):
/// O[t] = sum_k max(0, ln(1 + gamma * |S[k,t]|) - ln(1 + gamma * |S[k,t-1]|))
pub fn compute_onset_envelope(s_mag: &Array2<f64>, gamma: f64) -> Vec<f64> {
    let (n_freqs, n_frames) = s_mag.dim();
    let mut flux = vec![0.0; n_frames];
    if n_frames <= 1 {
        return flux;
    }

    for t in 1..n_frames {
        let mut sum = 0.0;
        for k in 0..n_freqs {
            let curr = (gamma * s_mag[[k, t]]).ln_1p();
            let prev = (gamma * s_mag[[k, t - 1]]).ln_1p();
            let diff = curr - prev;
            if diff > 0.0 {
                sum += diff;
            }
        }
        flux[t] = sum;
    }
    flux
}

/// Adaptif eşikleme ile onset tepelerini bulur.
pub fn pick_onset_peaks(
    onset_env: &[f64],
    sr: u32,
    hop_length: usize,
    window_sec: f64,
    delta_ratio: f64,
    min_wait_sec: f64,
) -> (Vec<usize>, Vec<f64>) {
    let n_frames = onset_env.len();
    if n_frames < 3 || sr == 0 || hop_length == 0 {
        return (Vec::new(), Vec::new());
    }

    let env_max = onset_env.iter().copied().fold(0.0_f64, f64::max);
    if env_max <= 1e-9 {
        return (Vec::new(), Vec::new());
    }

    let env: Vec<f64> = onset_env.iter().map(|&v| v / env_max).collect();
    let fps = sr as f64 / hop_length as f64;
    let win_frames = (window_sec * fps).round().max(3.0) as usize;
    let wait_frames = (min_wait_sec * fps).round().max(1.0) as isize;

    // Gerçek pencere uzunluğuna bölünmüş kayan ortalama (sınır bölgelerinde sahte tepe üretmez)
    let half = win_frames / 2;
    let mut local_mean = vec![0.0; n_frames];
    for (i, dst) in local_mean.iter_mut().enumerate().take(n_frames) {
        let start = i.saturating_sub(half);
        let end = (i + win_frames - half).min(n_frames);
        let actual_len = (end - start).max(1) as f64;
        let sum: f64 = env[start..end].iter().sum();
        *dst = sum / actual_len;
    }

    let mean_env: f64 = env.iter().sum::<f64>() / n_frames as f64;
    let var_env: f64 = env.iter().map(|&x| (x - mean_env).powi(2)).sum::<f64>() / n_frames as f64;
    let std_env = var_env.sqrt();

    let mut peak_frames = Vec::new();
    let mut peak_times = Vec::new();
    let mut last_peak: isize = -wait_frames;

    for i in 1..(n_frames - 1) {
        let threshold = local_mean[i] + delta_ratio * std_env;
        if env[i] > env[i - 1]
            && env[i] >= env[i + 1]
            && env[i] > threshold
            && (i as isize - last_peak) >= wait_frames
        {
            peak_frames.push(i);
            peak_times.push(i as f64 / fps);
            last_peak = i as isize;
        }
    }

    (peak_frames, peak_times)
}
