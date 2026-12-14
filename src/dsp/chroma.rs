use ndarray::Array2;

/// Genlik spektrogramından 12 boyutlu L2-normalize Kroma matrisi (12, n_frames) hesaplar.
/// 220 Hz altında STFT kutu aralığı (>10.7 Hz) bir yarım tondan geniş olduğu için
/// komşu MIDI notaları arasında doğrusal ağırlıklandırma yaparak perde sınıfı atlamasını önler;
/// 220 Hz üzerinde ise Hann penceresi yan loblarının yapay yarım-ton sızıntısını önlemek için
/// en yakın MIDI notasına eşler.
pub fn compute_chroma(s_mag: &Array2<f64>, freqs: &[f64], fmin: f64, fmax: f64) -> Array2<f64> {
    let (n_freqs, n_frames) = s_mag.dim();
    let mut chroma = Array2::<f64>::zeros((12, n_frames));

    for k in 0..n_freqs {
        let f = freqs[k];
        if f >= fmin && f <= fmax {
            let midi = 69.0 + 12.0 * (f / 440.0).log2();
            if f < 220.0 {
                let lo = midi.floor();
                let frac = midi - lo;
                let pc_lo = (lo as isize).rem_euclid(12) as usize;
                let pc_hi = (pc_lo + 1) % 12;
                let w_lo = 1.0 - frac;
                let w_hi = frac;

                for t in 0..n_frames {
                    let m = s_mag[[k, t]];
                    let e = m * m;
                    chroma[[pc_lo, t]] += w_lo * e;
                    chroma[[pc_hi, t]] += w_hi * e;
                }
            } else {
                let pitch_class = (midi.round() as isize).rem_euclid(12) as usize;
                for t in 0..n_frames {
                    let m = s_mag[[k, t]];
                    chroma[[pitch_class, t]] += m * m;
                }
            }
        }
    }

    for t in 0..n_frames {
        let mut norm_sq = 0.0;
        for c in 0..12 {
            norm_sq += chroma[[c, t]] * chroma[[c, t]];
        }
        let norm = norm_sq.sqrt() + 1e-12;
        for c in 0..12 {
            chroma[[c, t]] /= norm;
        }
    }

    chroma
}
