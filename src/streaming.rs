use std::{collections::VecDeque, fs::File, path::Path};

use ndarray::Array2;
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymphoniaError,
    formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

use crate::{
    dsp::{normalization::minmax_norm, stft::hann_window},
    error::{EngineError, Result},
};

/// Ses dosyasının örnekleme hızını tam decode yapmadan başlık üzerinden okur.
pub fn probe_sample_rate<P: AsRef<Path>>(path: P) -> Result<u32> {
    let path_ref = path.as_ref();
    let file = File::open(path_ref)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path_ref.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| EngineError::Decode(e.to_string()))?;

    let track = probed
        .format
        .default_track()
        .ok_or_else(|| EngineError::Decode("No default audio track found".to_string()))?;

    track
        .codec_params
        .sample_rate
        .ok_or_else(|| EngineError::Decode("Unable to determine sample rate".to_string()))
}

/// `symphonia` ile ses dosyasını paket bazlı çözer; tam dosya PCM vektörü oluşturmadan
/// her çözülen mono `f64` paketini `on_chunk` geri çağrısına iletir.
pub fn stream_decode_mono<P, F>(path: P, mut on_chunk: F) -> Result<u32>
where
    P: AsRef<Path>,
    F: FnMut(&[f64]) -> Result<()>,
{
    let path_ref = path.as_ref();
    let file = File::open(path_ref)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path_ref.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| EngineError::Decode(e.to_string()))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| EngineError::Decode("No default audio track found".to_string()))?;

    let track_id = track.id;
    let sr = track
        .codec_params
        .sample_rate
        .ok_or_else(|| EngineError::Decode("Unable to determine sample rate".to_string()))?;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| EngineError::Decode(e.to_string()))?;

    let mut sample_buf: Option<SampleBuffer<f32>> = None;
    let mut mono_pkt: Vec<f64> = Vec::with_capacity(4096);
    let mut total_frames = 0usize;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(EngineError::Decode(e.to_string())),
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(e) => return Err(EngineError::Decode(e.to_string())),
        };

        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let capacity = decoded.capacity() as u64;

        let buf = sample_buf.get_or_insert_with(|| SampleBuffer::<f32>::new(capacity, spec));
        if buf.capacity() < decoded.frames() * channels {
            *buf = SampleBuffer::<f32>::new(capacity, spec);
        }
        buf.copy_interleaved_ref(decoded);

        mono_pkt.clear();
        for frame in buf.samples().chunks_exact(channels) {
            let sum: f64 = frame.iter().map(|&s| s as f64).sum();
            let v = sum / channels as f64;
            mono_pkt.push(if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            });
        }
        if !mono_pkt.is_empty() {
            total_frames += mono_pkt.len();
            on_chunk(&mono_pkt)?;
        }
    }

    if total_frames == 0 {
        return Err(EngineError::EmptyAudio);
    }
    Ok(sr)
}

/// V4.4 `rubato::SincFixedIn` parametrelerini birebir koruyan akışlı yeniden örnekleyici.
pub struct StreamingResampler {
    src_sr: u32,
    target_sr: u32,
    ratio: f64,
    chunk_size: usize,
    resampler: Option<SincFixedIn<f64>>,
    in_ring: VecDeque<f64>,
    chunk_buf: Vec<f64>,
    total_in: usize,
    total_emitted: usize,
}

impl StreamingResampler {
    pub fn new(src_sr: u32, target_sr: u32) -> Result<Self> {
        if src_sr == 0 || target_sr == 0 {
            return Err(EngineError::EmptyAudio);
        }
        let ratio = target_sr as f64 / src_sr as f64;
        let chunk_size = 1024usize;
        let resampler = if src_sr == target_sr {
            None
        } else {
            let params = SincInterpolationParameters {
                sinc_len: 128,
                f_cutoff: 0.95,
                interpolation: SincInterpolationType::Linear,
                oversampling_factor: 128,
                window: WindowFunction::BlackmanHarris2,
            };
            Some(
                SincFixedIn::<f64>::new(ratio, 2.0, params, chunk_size, 1)
                    .map_err(|e| EngineError::Resample(e.to_string()))?,
            )
        };

        Ok(Self {
            src_sr,
            target_sr,
            ratio,
            chunk_size,
            resampler,
            in_ring: VecDeque::with_capacity(chunk_size * 2),
            chunk_buf: vec![0.0_f64; chunk_size],
            total_in: 0,
            total_emitted: 0,
        })
    }

    pub fn push<F>(&mut self, samples: &[f64], mut on_out: F) -> Result<()>
    where
        F: FnMut(&[f64]) -> Result<()>,
    {
        if samples.is_empty() {
            return Ok(());
        }
        self.total_in += samples.len();
        let Some(resampler) = self.resampler.as_mut() else {
            self.total_emitted += samples.len();
            return on_out(samples);
        };

        self.in_ring.extend(samples.iter().copied());
        while self.in_ring.len() >= self.chunk_size {
            for dst in &mut self.chunk_buf {
                *dst = self.in_ring.pop_front().unwrap_or(0.0);
            }
            let res = resampler
                .process(&[self.chunk_buf.as_slice()], None)
                .map_err(|e| EngineError::Resample(e.to_string()))?;
            self.total_emitted += res[0].len();
            on_out(&res[0])?;
        }
        Ok(())
    }

    pub fn finish<F>(&mut self, mut on_out: F) -> Result<()>
    where
        F: FnMut(&[f64]) -> Result<()>,
    {
        if self.total_in == 0 {
            return Err(EngineError::EmptyAudio);
        }
        let Some(resampler) = self.resampler.as_mut() else {
            return Ok(());
        };

        let expected_len = (self.total_in as f64 * self.ratio).round().max(1.0) as usize;
        if !self.in_ring.is_empty() {
            let tail: Vec<f64> = self.in_ring.drain(..).collect();
            let res = resampler
                .process_partial(Some(&[tail.as_slice()]), None)
                .map_err(|e| EngineError::Resample(e.to_string()))?;
            let allowed = expected_len.saturating_sub(self.total_emitted);
            let take = res[0].len().min(allowed);
            if take > 0 {
                self.total_emitted += take;
                on_out(&res[0][..take])?;
            }
        }

        let delay = resampler.output_delay();
        let flush_in = ((delay as f64 / self.ratio).ceil() as usize).max(64);
        let flush_zeros = vec![0.0_f64; flush_in];
        for ch in flush_zeros.chunks(self.chunk_size) {
            if self.total_emitted >= expected_len {
                break;
            }
            let res = if ch.len() == self.chunk_size {
                resampler.process(&[ch], None)
            } else {
                resampler.process_partial(Some(&[ch]), None)
            }
            .map_err(|e| EngineError::Resample(e.to_string()))?;

            let allowed = expected_len.saturating_sub(self.total_emitted);
            let take = res[0].len().min(allowed);
            if take > 0 {
                self.total_emitted += take;
                on_out(&res[0][..take])?;
            }
        }

        if self.total_emitted < expected_len {
            let pad = vec![0.0_f64; expected_len - self.total_emitted];
            self.total_emitted = expected_len;
            on_out(&pad)?;
        }

        let _ = (self.src_sr, self.target_sr);
        Ok(())
    }
}

/// Akışlı STFT çerçeveleyici (`n_fft=2048`, `hop=512`, Hann penceresi).
/// Tam sinyal veya tam spektrogram tutmadan çerçeve bazlı `(&[f64], rms_t)` üretir.
pub struct StreamingStftFramer {
    n_fft: usize,
    hop_length: usize,
    n_freqs: usize,
    window: Vec<f64>,
    fft: std::sync::Arc<dyn Fft<f64>>,
    ring: Vec<f64>,
    fft_buf: Vec<Complex<f64>>,
    fft_scratch: Vec<Complex<f64>>,
    mag_buf: Vec<f64>,
    total_y: usize,
    frames_emitted: usize,
}

impl StreamingStftFramer {
    pub fn new(n_fft: usize, hop_length: usize) -> Self {
        let mut planner = FftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let scratch_len = fft.get_inplace_scratch_len();
        let n_freqs = n_fft / 2 + 1;
        Self {
            n_fft,
            hop_length,
            n_freqs,
            window: hann_window(n_fft),
            fft,
            ring: Vec::with_capacity(n_fft * 2),
            fft_buf: vec![Complex::new(0.0, 0.0); n_fft],
            fft_scratch: vec![Complex::new(0.0, 0.0); scratch_len],
            mag_buf: vec![0.0_f64; n_freqs],
            total_y: 0,
            frames_emitted: 0,
        }
    }

    pub fn push<F>(&mut self, samples: &[f64], mut on_frame: F) -> Result<()>
    where
        F: FnMut(&[f64], f64) -> Result<()>,
    {
        if samples.is_empty() {
            return Ok(());
        }
        self.total_y += samples.len();
        self.ring.extend_from_slice(samples);

        while self.ring.len() >= self.n_fft {
            let mut sum_sq = 0.0_f64;
            for i in 0..self.n_fft {
                let s = self.ring[i];
                sum_sq += s * s;
                self.fft_buf[i] = Complex::new(s * self.window[i], 0.0);
            }
            let rms_t = (sum_sq / self.n_fft as f64 + 1e-12).sqrt();

            self.fft
                .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);
            for k in 0..self.n_freqs {
                self.mag_buf[k] = self.fft_buf[k].norm();
            }

            self.frames_emitted += 1;
            on_frame(&self.mag_buf, rms_t)?;
            let drain_n = self.hop_length.min(self.ring.len());
            self.ring.drain(..drain_n);
        }

        Ok(())
    }

    /// Kısa girişler (`total_y < n_fft`) için V4.4 sıfır-dolgusu davranışını birebir uygular.
    pub fn finish<F>(&mut self, mut on_frame: F) -> Result<()>
    where
        F: FnMut(&[f64], f64) -> Result<()>,
    {
        if self.frames_emitted == 0 && self.total_y > 0 {
            let actual_len = self.ring.len().max(1);
            let sum_sq: f64 = self.ring.iter().map(|&v| v * v).sum();
            let rms_t = (sum_sq / actual_len as f64 + 1e-12).sqrt();

            for i in 0..self.n_fft {
                let s = if i < self.ring.len() {
                    self.ring[i]
                } else {
                    0.0
                };
                self.fft_buf[i] = Complex::new(s * self.window[i], 0.0);
            }
            self.fft
                .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);
            for k in 0..self.n_freqs {
                self.mag_buf[k] = self.fft_buf[k].norm();
            }
            self.frames_emitted += 1;
            on_frame(&self.mag_buf, rms_t)?;
        }
        Ok(())
    }
}

/// P99.5 Crest Factor için 2048 kutulu sabit bellekli (32 KB) log-dB histogramı.
/// Aralık: `[-120.0, +6.0]` dBFS (`~0.0615 dB` çözünürlük).
/// Aralık dışı: `<= 1e-6` (`-120 dB`) aktif eşik dışında sayılır; `> +6 dB` en üst kutuya kırpılır.
pub struct CrestHistogram {
    counts: [u64; 2048],
    sum_sq: [f64; 2048],
}

impl Default for CrestHistogram {
    fn default() -> Self {
        Self::new()
    }
}

impl CrestHistogram {
    const BINS: usize = 2048;
    const MIN_DB: f64 = -120.0;
    const MAX_DB: f64 = 6.0;

    pub fn new() -> Self {
        Self {
            counts: [0; Self::BINS],
            sum_sq: [0.0; Self::BINS],
        }
    }

    #[inline]
    fn db_to_bin(db: f64) -> usize {
        let clamped = db.clamp(Self::MIN_DB, Self::MAX_DB);
        let norm = (clamped - Self::MIN_DB) / (Self::MAX_DB - Self::MIN_DB);
        ((norm * (Self::BINS - 1) as f64).round() as usize).min(Self::BINS - 1)
    }

    #[inline]
    fn bin_to_amp(bin: usize) -> f64 {
        let db =
            Self::MIN_DB + (bin as f64 / (Self::BINS - 1) as f64) * (Self::MAX_DB - Self::MIN_DB);
        10.0_f64.powf(db / 20.0)
    }

    pub fn push(&mut self, sample: f64) {
        let av = sample.abs();
        if sample.is_finite() && av > 1e-6 {
            let db = 20.0 * av.log10();
            let b = Self::db_to_bin(db);
            self.counts[b] += 1;
            self.sum_sq[b] += av * av;
        }
    }

    /// `active_sample_thresh = (0.01 * max_rms).max(1e-6)` eşiğinin üzerindeki örneklerden
    /// yaklaşık `P99.5` Crest Factor skorunu `[0.0, 1.0]` aralığında hesaplar.
    pub fn crest_score(&self, max_rms: f64) -> Option<f64> {
        let thresh = (0.01 * max_rms).max(1e-6);
        let start_bin = Self::db_to_bin(20.0 * thresh.log10());

        let mut total_cnt = 0u64;
        let mut total_sq = 0.0_f64;
        for b in start_bin..Self::BINS {
            total_cnt += self.counts[b];
            total_sq += self.sum_sq[b];
        }
        if total_cnt == 0 {
            return None;
        }

        let rms_active = (total_sq / total_cnt as f64).sqrt() + 1e-12;
        let target_rank = (0.995 * (total_cnt.saturating_sub(1)) as f64).round() as u64;
        let mut acc = 0u64;
        let mut est_bin = Self::BINS - 1;
        for (b, &cnt) in self.counts.iter().enumerate().skip(start_bin) {
            acc += cnt;
            if acc > target_rank {
                est_bin = b;
                break;
            }
        }
        let peak = Self::bin_to_amp(est_bin) + 1e-9;
        let crest_db = 20.0 * (peak / rms_active).log10();
        Some(minmax_norm(crest_db, 5.0, 18.0))
    }
}

/// Geçiş 1 sonunda biriken tüm akış özetleri (spektrogram tutmaz).
pub struct Pass1Summary {
    pub rms_frames: Vec<f64>,
    pub rms_global: f64,
    pub max_rms: f64,
    pub clipping_ratio: f64,
    pub mean_mag: f64,
    pub crest_opt: Option<f64>,
    pub acoustic_base_opt: Option<f64>,
    pub active_frame_ratio: f64,
    pub n_frames: usize,
    pub n_freqs: usize,
    pub freqs: Vec<f64>,
}

/// Geçiş 1: `s_mag` matrisi ayırmadan `rms`, `mean_mag`, `crest_histogram` ve normalize
/// edilmemiş `acousticness` bant/düzlük istatistiklerini toplar.
pub fn collect_pass1_from_chunks<S>(
    mut stream_fn: S,
    src_sr: u32,
    target_sr: u32,
    n_fft: usize,
    hop_length: usize,
) -> Result<Pass1Summary>
where
    S: FnMut(&mut dyn FnMut(&[f64]) -> Result<()>) -> Result<()>,
{
    let n_freqs = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..n_freqs)
        .map(|k| k as f64 * target_sr as f64 / n_fft as f64)
        .collect();

    let is_sub: Vec<bool> = freqs.iter().map(|&f| (20.0..=75.0).contains(&f)).collect();
    let is_base: Vec<bool> = freqs
        .iter()
        .map(|&f| (20.0..=4000.0).contains(&f))
        .collect();
    let is_hi: Vec<bool> = freqs
        .iter()
        .map(|&f| (3000.0..=10000.0).contains(&f))
        .collect();
    let is_mid: Vec<bool> = freqs
        .iter()
        .map(|&f| (100.0..3000.0).contains(&f))
        .collect();
    let is_up: Vec<bool> = freqs
        .iter()
        .map(|&f| (2000.0..=8000.0).contains(&f))
        .collect();
    let up_count = is_up.iter().filter(|&&b| b).count();
    let has_up = up_count > 0;

    let mut resampler = StreamingResampler::new(src_sr, target_sr)?;
    let mut framer = StreamingStftFramer::new(n_fft, hop_length);
    let mut crest_hist = CrestHistogram::new();

    let mut y_len = 0usize;
    let mut sum_sq_y = 0.0_f64;
    let mut clip_cnt = 0usize;

    let mut rms_frames: Vec<f64> = Vec::new();
    let mut full_flatness: Vec<f64> = Vec::new();
    let mut up_flatness: Vec<f64> = Vec::new();
    let mut sum_mag = 0.0_f64;
    let mut sub_power = 0.0_f64;
    let mut base_power = 0.0_f64;
    let mut hi_power = 1e-12_f64;
    let mut mid_power = 1e-12_f64;

    let inv_n = 1.0 / n_freqs as f64;
    let inv_up = if has_up { 1.0 / up_count as f64 } else { 0.0 };

    let mut process_y_chunk = |y_chunk: &[f64]| -> Result<()> {
        for &v in y_chunk {
            y_len += 1;
            sum_sq_y += v * v;
            if v.abs() >= 0.999 {
                clip_cnt += 1;
            }
            crest_hist.push(v);
        }
        framer.push(y_chunk, |mag_col, rms_t| {
            rms_frames.push(rms_t);

            let mut log_full = 0.0_f64;
            let mut pow_full = 0.0_f64;
            let mut log_u = 0.0_f64;
            let mut pow_u = 0.0_f64;
            for k in 0..n_freqs {
                let m = mag_col[k];
                sum_mag += m;
                let m2 = m * m;
                if is_sub[k] {
                    sub_power += m2;
                }
                if is_base[k] {
                    base_power += m2;
                }
                if is_hi[k] {
                    hi_power += m2;
                }
                if is_mid[k] {
                    mid_power += m2;
                }
                let p = m2 + 1e-12;
                let lp = p.ln();
                log_full += lp;
                pow_full += p;
                if is_up[k] {
                    log_u += lp;
                    pow_u += p;
                }
            }
            let ff = if pow_full < 1e-9 {
                0.0
            } else {
                let geo = (log_full * inv_n).exp();
                let arith = pow_full * inv_n + 1e-12;
                (geo / arith).clamp(0.0, 1.0)
            };
            full_flatness.push(ff);

            if has_up {
                let uf = if pow_u >= 1e-9 {
                    let geo = (log_u * inv_up).exp();
                    let arith = pow_u * inv_up + 1e-12;
                    (geo / arith).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                up_flatness.push(uf);
            }
            Ok(())
        })
    };

    stream_fn(&mut |in_chunk| resampler.push(in_chunk, &mut process_y_chunk))?;
    resampler.finish(&mut process_y_chunk)?;
    framer.finish(|mag_col, rms_t| {
        rms_frames.push(rms_t);
        let mut log_full = 0.0_f64;
        let mut pow_full = 0.0_f64;
        let mut log_u = 0.0_f64;
        let mut pow_u = 0.0_f64;
        for k in 0..n_freqs {
            let m = mag_col[k];
            sum_mag += m;
            let m2 = m * m;
            if is_sub[k] {
                sub_power += m2;
            }
            if is_base[k] {
                base_power += m2;
            }
            if is_hi[k] {
                hi_power += m2;
            }
            if is_mid[k] {
                mid_power += m2;
            }
            let p = m2 + 1e-12;
            let lp = p.ln();
            log_full += lp;
            pow_full += p;
            if is_up[k] {
                log_u += lp;
                pow_u += p;
            }
        }
        let ff = if pow_full < 1e-9 {
            0.0
        } else {
            let geo = (log_full * inv_n).exp();
            let arith = pow_full * inv_n + 1e-12;
            (geo / arith).clamp(0.0, 1.0)
        };
        full_flatness.push(ff);

        if has_up {
            let uf = if pow_u >= 1e-9 {
                let geo = (log_u * inv_up).exp();
                let arith = pow_u * inv_up + 1e-12;
                (geo / arith).clamp(0.0, 1.0)
            } else {
                0.0
            };
            up_flatness.push(uf);
        }
        Ok(())
    })?;

    let rms_global = (sum_sq_y / y_len.max(1) as f64).sqrt();
    let clipping_ratio = clip_cnt as f64 / y_len.max(1) as f64;
    let max_rms = rms_frames.iter().copied().fold(0.0_f64, f64::max);
    let n_frames = rms_frames.len();
    let mean_mag = (sum_mag / (n_freqs * n_frames).max(1) as f64) + 1e-12;

    if rms_global < 1e-7 {
        return Ok(Pass1Summary {
            rms_frames,
            rms_global,
            max_rms,
            clipping_ratio,
            mean_mag,
            crest_opt: None,
            acoustic_base_opt: None,
            active_frame_ratio: 0.0,
            n_frames,
            n_freqs,
            freqs,
        });
    }

    let crest_opt = crest_hist.crest_score(max_rms);
    let active_thresh = 0.05 * max_rms;
    let active_frames: Vec<usize> = (0..n_frames)
        .filter(|&t| rms_frames[t] > active_thresh)
        .collect();
    let active_frame_ratio = if n_frames > 0 {
        (active_frames.len() as f64 / n_frames as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let acoustic_base_opt = crest_opt.map(|crest_score| {
        let sub_ratio = sub_power / (base_power + 1e-12);
        let no_sub_score = 1.0 - minmax_norm(sub_ratio, 0.05, 0.45);
        let hi_mid_db = 10.0 * (hi_power / mid_power).log10();
        let warmth_score = 1.0 - minmax_norm(hi_mid_db, -26.0, -3.0);

        let mean_full_flat = if !active_frames.is_empty() {
            active_frames.iter().map(|&t| full_flatness[t]).sum::<f64>()
                / active_frames.len() as f64
        } else {
            full_flatness.iter().sum::<f64>() / full_flatness.len().max(1) as f64
        };
        let mean_up_flat = if has_up {
            if !active_frames.is_empty() {
                active_frames.iter().map(|&t| up_flatness[t]).sum::<f64>()
                    / active_frames.len() as f64
            } else {
                up_flatness.iter().sum::<f64>() / up_flatness.len().max(1) as f64
            }
        } else {
            mean_full_flat
        };
        let combined_flat = 0.5 * mean_up_flat + 0.5 * mean_full_flat;
        let tonal_purity = 1.0 - minmax_norm(combined_flat, 0.02, 0.45);

        let (mean_rms, count_rms) = if !active_frames.is_empty() {
            (
                active_frames.iter().map(|&t| rms_frames[t]).sum::<f64>()
                    / active_frames.len() as f64,
                active_frames.len(),
            )
        } else {
            (
                rms_frames.iter().sum::<f64>() / rms_frames.len().max(1) as f64,
                rms_frames.len().max(1),
            )
        };
        let var_rms = if !active_frames.is_empty() {
            active_frames
                .iter()
                .map(|&t| (rms_frames[t] - mean_rms).powi(2))
                .sum::<f64>()
                / count_rms as f64
        } else {
            rms_frames
                .iter()
                .map(|&r| (r - mean_rms).powi(2))
                .sum::<f64>()
                / count_rms as f64
        };
        let rms_cv = var_rms.sqrt() / (mean_rms + 1e-9);
        let dyn_score = minmax_norm(rms_cv, 0.10, 0.75);

        0.15 * crest_score
            + 0.25 * no_sub_score
            + 0.10 * warmth_score
            + 0.20 * tonal_purity
            + 0.10 * dyn_score
    });

    Ok(Pass1Summary {
        rms_frames,
        rms_global,
        max_rms,
        clipping_ratio,
        mean_mag,
        crest_opt,
        acoustic_base_opt,
        active_frame_ratio,
        n_frames,
        n_freqs,
        freqs,
    })
}

/// Geçiş 2 çıktıları: 17 sütunluk kayan HPSS + `onset_env` + `SpectralSummaries` + `chroma`.
#[inline(always)]
fn cmp_swap_17(a: &mut [f64; 17], i: usize, j: usize) {
    if a[i].total_cmp(&a[j]) == std::cmp::Ordering::Greater {
        a.swap(i, j);
    }
}

#[inline]
fn median17_sort_network(v: &mut [f64; 17]) -> f64 {
    cmp_swap_17(v, 0, 1);
    cmp_swap_17(v, 2, 3);
    cmp_swap_17(v, 4, 5);
    cmp_swap_17(v, 6, 7);
    cmp_swap_17(v, 8, 9);
    cmp_swap_17(v, 10, 11);
    cmp_swap_17(v, 12, 13);
    cmp_swap_17(v, 14, 15);

    cmp_swap_17(v, 0, 2);
    cmp_swap_17(v, 4, 6);
    cmp_swap_17(v, 8, 10);
    cmp_swap_17(v, 12, 14);
    cmp_swap_17(v, 1, 3);
    cmp_swap_17(v, 5, 7);
    cmp_swap_17(v, 9, 11);
    cmp_swap_17(v, 13, 15);

    cmp_swap_17(v, 0, 4);
    cmp_swap_17(v, 8, 12);
    cmp_swap_17(v, 1, 5);
    cmp_swap_17(v, 9, 13);
    cmp_swap_17(v, 2, 6);
    cmp_swap_17(v, 10, 14);
    cmp_swap_17(v, 3, 7);
    cmp_swap_17(v, 11, 15);

    cmp_swap_17(v, 0, 8);
    cmp_swap_17(v, 1, 9);
    cmp_swap_17(v, 2, 10);
    cmp_swap_17(v, 3, 11);
    cmp_swap_17(v, 4, 12);
    cmp_swap_17(v, 5, 13);
    cmp_swap_17(v, 6, 14);
    cmp_swap_17(v, 7, 15);

    cmp_swap_17(v, 5, 10);
    cmp_swap_17(v, 6, 9);
    cmp_swap_17(v, 3, 12);
    cmp_swap_17(v, 13, 14);
    cmp_swap_17(v, 7, 11);
    cmp_swap_17(v, 1, 2);
    cmp_swap_17(v, 4, 8);

    cmp_swap_17(v, 1, 4);
    cmp_swap_17(v, 7, 13);
    cmp_swap_17(v, 2, 8);
    cmp_swap_17(v, 11, 14);

    cmp_swap_17(v, 2, 4);
    cmp_swap_17(v, 5, 6);
    cmp_swap_17(v, 9, 10);
    cmp_swap_17(v, 11, 13);
    cmp_swap_17(v, 3, 8);
    cmp_swap_17(v, 7, 12);

    cmp_swap_17(v, 6, 8);
    cmp_swap_17(v, 10, 12);
    cmp_swap_17(v, 3, 5);
    cmp_swap_17(v, 7, 9);

    cmp_swap_17(v, 3, 4);
    cmp_swap_17(v, 5, 6);
    cmp_swap_17(v, 7, 8);
    cmp_swap_17(v, 9, 10);
    cmp_swap_17(v, 11, 12);

    cmp_swap_17(v, 6, 7);
    cmp_swap_17(v, 8, 9);

    let x = v[16];
    if x.total_cmp(&v[7]) != std::cmp::Ordering::Greater {
        v[7]
    } else if x.total_cmp(&v[8]) != std::cmp::Ordering::Less {
        v[8]
    } else {
        x
    }
}

#[inline]
fn slide_sorted_17(sorted: &mut [f64; 17], out_val: f64, in_val: f64) -> f64 {
    if out_val.total_cmp(&in_val) == std::cmp::Ordering::Equal {
        return sorted[8];
    }
    let out_idx = sorted
        .binary_search_by(|x| x.total_cmp(&out_val))
        .unwrap_or(0);
    let in_idx = match sorted.binary_search_by(|x| x.total_cmp(&in_val)) {
        Ok(i) | Err(i) => i,
    };
    if out_idx < in_idx {
        let dst = in_idx - 1;
        sorted.copy_within((out_idx + 1)..=dst, out_idx);
        sorted[dst] = in_val;
    } else if out_idx > in_idx {
        sorted.copy_within(in_idx..out_idx, in_idx + 1);
        sorted[in_idx] = in_val;
    } else {
        sorted[out_idx] = in_val;
    }
    sorted[8]
}

pub struct Pass2Summary {
    pub onset_env: Vec<f64>,
    pub low_onset_env: Vec<f64>,
    pub mid_onset_env: Vec<f64>,
    pub high_onset_env: Vec<f64>,
    pub harmonic_energy: f64,
    pub percussive_energy: f64,
    pub bass_perc_power: f64,
    pub mean_centroid: f64,
    pub mean_flatness: f64,
    pub total_power: f64,
    pub hf_power: f64,
    pub chroma: Array2<f64>,
}

/// Geçiş 2: `mean_mag` bilindikten sonra 17 sütunluk kayan pencere (`half_h=8`, `136 KB`) ile
/// tam spektrogram matrisi olmadan HPSS, onset, spektral özetler ve kroma hesaplar.
pub fn collect_pass2_from_chunks<S>(
    mut stream_fn: S,
    src_sr: u32,
    target_sr: u32,
    n_fft: usize,
    hop_length: usize,
    p1: &Pass1Summary,
) -> Result<Pass2Summary>
where
    S: FnMut(&mut dyn FnMut(&[f64]) -> Result<()>) -> Result<()>,
{
    let n_freqs = p1.n_freqs;
    let n_frames = p1.n_frames;
    if n_frames == 0 || n_freqs == 0 {
        return Ok(Pass2Summary {
            onset_env: Vec::new(),
            low_onset_env: Vec::new(),
            mid_onset_env: Vec::new(),
            high_onset_env: Vec::new(),
            harmonic_energy: 0.0,
            percussive_energy: 0.0,
            bass_perc_power: 0.0,
            mean_centroid: 0.0,
            mean_flatness: 0.0,
            total_power: 0.0,
            hf_power: 0.0,
            chroma: Array2::<f64>::zeros((12, 0)),
        });
    }
    let inv_mean = 1.0 / p1.mean_mag;
    let inv_n = 1.0 / n_freqs.max(1) as f64;

    let is_bass: Vec<bool> = p1
        .freqs
        .iter()
        .map(|&f| (20.0..=250.0).contains(&f))
        .collect();
    let is_hf: Vec<bool> = p1.freqs.iter().map(|&f| f > 3000.0).collect();
    // Frekans-seçici ritmik bantlar: 40-150 Hz (kick/bas), 150-2000 Hz (trampet/orta), 2000-8000 Hz (hi-hat/tiz)
    let band_id: Vec<u8> = p1
        .freqs
        .iter()
        .map(|&f| {
            if (40.0..=150.0).contains(&f) {
                1
            } else if f > 150.0 && f <= 2000.0 {
                2
            } else if f > 2000.0 && f <= 8000.0 {
                3
            } else {
                0
            }
        })
        .collect();

    // Kroma eşleme tablosu (bir kez hazırlanır)
    enum ChromaMap {
        None,
        Interp(usize, usize, f64, f64),
        Single(usize),
    }
    let chroma_map: Vec<ChromaMap> = p1
        .freqs
        .iter()
        .map(|&f| {
            if !(65.41..=2093.0).contains(&f) {
                ChromaMap::None
            } else {
                let midi = 69.0 + 12.0 * (f / 440.0).log2();
                if f < 220.0 {
                    let lo = midi.floor();
                    let frac = midi - lo;
                    let pc_lo = (lo as isize).rem_euclid(12) as usize;
                    let pc_hi = (pc_lo + 1) % 12;
                    ChromaMap::Interp(pc_lo, pc_hi, 1.0 - frac, frac)
                } else {
                    ChromaMap::Single((midi.round() as isize).rem_euclid(12) as usize)
                }
            }
        })
        .collect();

    const WIN_H: usize = 17;
    const HALF_H: usize = 8;
    const HALF_P: usize = 8;

    let mut ring = vec![vec![0.0_f64; n_freqs]; WIN_H];
    let mut prev_perc_ln = vec![0.0_f64; n_freqs];
    let mut prev_all_ln = vec![0.0_f64; n_freqs];
    let mut h_win = [0.0_f64; WIN_H];
    let mut p_win = [0.0_f64; WIN_H];

    let mut onset_env = vec![0.0_f64; n_frames];
    let mut low_onset_env = vec![0.0_f64; n_frames];
    let mut mid_onset_env = vec![0.0_f64; n_frames];
    let mut high_onset_env = vec![0.0_f64; n_frames];
    let mut chroma = Array2::<f64>::zeros((12, n_frames));
    let mut harmonic_energy = 0.0_f64;
    let mut percussive_energy = 0.0_f64;
    let mut bass_perc_power = 0.0_f64;
    let mut centroid_sum = 0.0_f64;
    let mut flatness_sum = 0.0_f64;
    let mut total_power = 0.0_f64;
    let mut hf_power = 0.0_f64;

    let mut in_frame = 0usize;

    let mut eval_hpss_frame =
        |out_t: usize, ring: &[Vec<f64>], prev_perc_ln: &mut [f64]| -> (f64, f64, f64, f64) {
            let center_slot = out_t % WIN_H;
            let mut flux_p = 0.0_f64;
            let mut flux_p_low = 0.0_f64;
            let mut flux_p_mid = 0.0_f64;
            let mut flux_p_high = 0.0_f64;

            let center_row = &ring[center_slot];
            for (off, slot) in p_win.iter_mut().enumerate() {
                let ck = (off as isize - HALF_P as isize).clamp(0, (n_freqs - 1) as isize) as usize;
                *slot = center_row[ck];
            }
            p_win.sort_by(f64::total_cmp);

            for k in 0..n_freqs {
                for (off, slot) in h_win.iter_mut().enumerate() {
                    let raw_t = out_t as isize + off as isize - HALF_H as isize;
                    let ct = raw_t.clamp(0, (n_frames - 1) as isize) as usize;
                    *slot = ring[ct % WIN_H][k];
                }
                let h_val = median17_sort_network(&mut h_win);

                let p_val = if k == 0 {
                    p_win[HALF_P]
                } else {
                    let ck_out = ((k as isize - 1) - HALF_P as isize)
                        .clamp(0, (n_freqs - 1) as isize) as usize;
                    let ck_in =
                        (k as isize + HALF_P as isize).clamp(0, (n_freqs - 1) as isize) as usize;
                    slide_sorted_17(&mut p_win, center_row[ck_out], center_row[ck_in])
                };

                let h_p = h_val * h_val;
                let p_p = p_val * p_val;
                let denom = h_p + p_p + 1e-12;
                let mag = ring[center_slot][k];
                let s_h = mag * (h_p / denom);
                let s_p = mag * (p_p / denom);

                harmonic_energy += s_h * s_h;
                let sp2 = s_p * s_p;
                percussive_energy += sp2;
                if is_bass[k] {
                    bass_perc_power += sp2;
                }

                let ln_p = (10.0 * s_p).ln_1p();
                if out_t > 0 {
                    let d = ln_p - prev_perc_ln[k];
                    if d > 0.0 {
                        flux_p += d;
                        match band_id[k] {
                            1 => flux_p_low += d,
                            2 => flux_p_mid += d,
                            3 => flux_p_high += d,
                            _ => {}
                        }
                    }
                }
                prev_perc_ln[k] = ln_p;
            }
            (flux_p, flux_p_low, flux_p_mid, flux_p_high)
        };

    let mut on_frame = |mag_col: &[f64], _rms_t: f64| -> Result<()> {
        if in_frame >= n_frames {
            return Ok(());
        }
        let slot = in_frame % WIN_H;
        let mut weighted_sum = 0.0_f64;
        let mut mag_sum = 1e-12_f64;
        let mut log_sum = 0.0_f64;
        let mut power_sum_flat = 0.0_f64;
        let mut flux_all = 0.0_f64;
        let mut flux_all_low = 0.0_f64;
        let mut flux_all_mid = 0.0_f64;
        let mut flux_all_high = 0.0_f64;

        for k in 0..n_freqs {
            let m = mag_col[k] * inv_mean;
            ring[slot][k] = m;

            weighted_sum += p1.freqs[k] * m;
            mag_sum += m;
            let m2 = m * m;
            total_power += m2;
            if is_hf[k] {
                hf_power += m2;
            }
            let p = m2 + 1e-12;
            log_sum += p.ln();
            power_sum_flat += p;

            let ln_a = (10.0 * m).ln_1p();
            if in_frame > 0 {
                let d = ln_a - prev_all_ln[k];
                if d > 0.0 {
                    flux_all += d;
                    match band_id[k] {
                        1 => flux_all_low += d,
                        2 => flux_all_mid += d,
                        3 => flux_all_high += d,
                        _ => {}
                    }
                }
            }
            prev_all_ln[k] = ln_a;

            match chroma_map[k] {
                ChromaMap::None => {}
                ChromaMap::Interp(lo, hi, wlo, whi) => {
                    chroma[[lo, in_frame]] += wlo * m2;
                    chroma[[hi, in_frame]] += whi * m2;
                }
                ChromaMap::Single(pc) => {
                    chroma[[pc, in_frame]] += m2;
                }
            }
        }

        let mut norm_sq = 0.0_f64;
        for c in 0..12 {
            norm_sq += chroma[[c, in_frame]] * chroma[[c, in_frame]];
        }
        let norm = norm_sq.sqrt() + 1e-12;
        for c in 0..12 {
            chroma[[c, in_frame]] /= norm;
        }

        centroid_sum += weighted_sum / mag_sum;
        if power_sum_flat >= 1e-9 {
            let geo_mean = (log_sum * inv_n).exp();
            let arith_mean = power_sum_flat * inv_n + 1e-12;
            flatness_sum += (geo_mean / arith_mean).clamp(0.0, 1.0);
        }
        if in_frame > 0 {
            onset_env[in_frame] += 0.3 * flux_all;
            low_onset_env[in_frame] += 0.3 * flux_all_low;
            mid_onset_env[in_frame] += 0.3 * flux_all_mid;
            high_onset_env[in_frame] += 0.3 * flux_all_high;
        }

        if in_frame >= HALF_H {
            let out_t = in_frame - HALF_H;
            let (flux_p, fl_low, fl_mid, fl_high) =
                eval_hpss_frame(out_t, &ring, &mut prev_perc_ln);
            if out_t > 0 {
                onset_env[out_t] += 0.7 * flux_p;
                low_onset_env[out_t] += 0.7 * fl_low;
                mid_onset_env[out_t] += 0.7 * fl_mid;
                high_onset_env[out_t] += 0.7 * fl_high;
            }
        }

        in_frame += 1;
        Ok(())
    };

    let mut resampler = StreamingResampler::new(src_sr, target_sr)?;
    let mut framer = StreamingStftFramer::new(n_fft, hop_length);
    stream_fn(&mut |in_chunk| resampler.push(in_chunk, |yc| framer.push(yc, &mut on_frame)))?;
    resampler.finish(|yc| framer.push(yc, &mut on_frame))?;
    framer.finish(&mut on_frame)?;

    // Kuyruktaki son `HALF_H` çerçeve (veya `n_frames <= HALF_H` ise tüm çerçeveler)
    let tail_start = n_frames.saturating_sub(HALF_H);
    for out_t in tail_start..n_frames {
        let (flux_p, fl_low, fl_mid, fl_high) = eval_hpss_frame(out_t, &ring, &mut prev_perc_ln);
        if out_t > 0 {
            onset_env[out_t] += 0.7 * flux_p;
            low_onset_env[out_t] += 0.7 * fl_low;
            mid_onset_env[out_t] += 0.7 * fl_mid;
            high_onset_env[out_t] += 0.7 * fl_high;
        }
    }

    Ok(Pass2Summary {
        onset_env,
        low_onset_env,
        mid_onset_env,
        high_onset_env,
        harmonic_energy,
        percussive_energy,
        bass_perc_power,
        mean_centroid: centroid_sum / n_frames.max(1) as f64,
        mean_flatness: flatness_sum / n_frames.max(1) as f64,
        total_power,
        hf_power,
        chroma,
    })
}
