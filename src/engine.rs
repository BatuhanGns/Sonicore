use std::path::Path;

use crate::{
    dsp::stft::SpectralSummaries,
    error::{EngineError, Result},
    features::{
        acousticness::finalize_acousticness, bpm::analyze_tempo_with_rms,
        danceability::compute_danceability_with_summaries, energy::compute_energy_with_summaries,
        valence::compute_valence_with_summaries,
    },
    streaming::{
        collect_pass1_from_chunks, collect_pass2_from_chunks, probe_sample_rate, stream_decode_mono,
    },
    FeatureConfidences, MusicAnalysis, MusicFeatures,
};

/// Tamamen deterministik DSP tabanlı müzik özellik çıkarma motoru.
#[derive(Debug, Clone)]
pub struct MusicFeatureEngine {
    pub sr: u32,
    pub n_fft: usize,
    pub hop_length: usize,
}

impl Default for MusicFeatureEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl MusicFeatureEngine {
    /// Varsayılan yapılandırma: `sr=22050`, `n_fft=2048`, `hop_length=512`.
    pub fn new() -> Self {
        Self {
            sr: 22050,
            n_fft: 2048,
            hop_length: 512,
        }
    }

    /// Özel örnekleme hızı, FFT penceresi ve atlama adımı ile motor oluşturur.
    pub fn with_config(sr: u32, n_fft: usize, hop_length: usize) -> Self {
        Self {
            sr,
            n_fft,
            hop_length,
        }
    }

    /// Diskten WAV/FLAC/MP3 dosyasını okuyup 5 müzik özelliğini hesaplar.
    pub fn analyze_path<P: AsRef<Path>>(&self, path: P) -> Result<MusicFeatures> {
        Ok(self.analyze_path_with_confidence(path)?.features)
    }

    /// Diskten WAV/FLAC/MP3 dosyasını akışlı (2 geçişli) okuyup özellikleri ve
    /// bağımsız güvenilirlik göstergelerini döndürür.
    pub fn analyze_path_with_confidence<P: AsRef<Path>>(&self, path: P) -> Result<MusicAnalysis> {
        let path_ref = path.as_ref();
        let src_sr = probe_sample_rate(path_ref)?;
        self.analyze_stream_with_confidence(src_sr, |on_chunk| {
            stream_decode_mono(path_ref, on_chunk).map(|_| ())
        })
    }

    /// Bellekteki mono `f32` örnek dilimini analiz eder.
    pub fn analyze_samples(&self, samples: &[f32], sr: u32) -> Result<MusicFeatures> {
        Ok(self.analyze_samples_with_confidence(samples, sr)?.features)
    }

    /// Bellekteki mono `f32` örnek dilimini tam kopya/spektrogram tahsisi olmadan akışlı analiz eder.
    pub fn analyze_samples_with_confidence(
        &self,
        samples: &[f32],
        sr: u32,
    ) -> Result<MusicAnalysis> {
        if samples.is_empty() || sr == 0 {
            return Err(EngineError::EmptyAudio);
        }
        let mut chunk_buf = Vec::with_capacity(4096);
        self.analyze_stream_with_confidence(sr, |on_chunk| {
            for ch in samples.chunks(4096) {
                chunk_buf.clear();
                for &s in ch {
                    let v = s as f64;
                    chunk_buf.push(if v.is_finite() {
                        v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    });
                }
                on_chunk(&chunk_buf)?;
            }
            Ok(())
        })
    }

    /// İç `f64` analiz boru hattı (dilim alan geriye dönük uyumlu sarmalayıcı).
    pub fn analyze_f64(&self, samples: &[f64], sr: u32) -> Result<MusicFeatures> {
        Ok(self.analyze_f64_with_confidence(samples, sr)?.features)
    }

    /// İç `f64` analiz boru hattı (tam kopya/spektrogram tahsisi olmadan akışlı).
    pub fn analyze_f64_with_confidence(&self, samples: &[f64], sr: u32) -> Result<MusicAnalysis> {
        if samples.is_empty() || sr == 0 {
            return Err(EngineError::EmptyAudio);
        }
        let mut chunk_buf = Vec::with_capacity(4096);
        self.analyze_stream_with_confidence(sr, |on_chunk| {
            for ch in samples.chunks(4096) {
                chunk_buf.clear();
                for &v in ch {
                    chunk_buf.push(if v.is_finite() {
                        v.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    });
                }
                on_chunk(&chunk_buf)?;
            }
            Ok(())
        })
    }

    /// 2 geçişli akışlı analiz boru hattı:
    /// - Geçiş 1: Decode -> Resample -> STFT -> RMS / CrestHistogram / MeanMag / Akustik taban
    /// - Geçiş 2: Decode -> Resample -> STFT -> 17 sütunluk kayan HPSS + Onset + Spektral Özet + Kroma
    fn analyze_stream_with_confidence<F>(
        &self,
        src_sr: u32,
        mut stream_source: F,
    ) -> Result<MusicAnalysis>
    where
        F: FnMut(&mut dyn FnMut(&[f64]) -> Result<()>) -> Result<()>,
    {
        if self.sr == 0 || self.n_fft == 0 || self.hop_length == 0 {
            return Err(EngineError::InvalidConfig(
                "sr, n_fft, and hop_length must be greater than zero".to_string(),
            ));
        }
        if src_sr == 0 {
            return Err(EngineError::EmptyAudio);
        }

        let p1 = collect_pass1_from_chunks(
            &mut stream_source,
            src_sr,
            self.sr,
            self.n_fft,
            self.hop_length,
        )?;

        // Sessizlik kontrolü (RMS < -140 dBFS)
        if p1.rms_global < 1e-7 {
            return Ok(MusicAnalysis {
                features: MusicFeatures {
                    acousticness: 0.0,
                    energy: 0.0,
                    bpm: 0.0,
                    danceability: 0.0,
                    valence: 0.5,
                },
                confidences: FeatureConfidences {
                    acousticness: 0.0,
                    energy: 0.0,
                    bpm: 0.0,
                    danceability: 0.0,
                    valence: 0.0,
                },
            });
        }

        let p2 = collect_pass2_from_chunks(
            &mut stream_source,
            src_sr,
            self.sr,
            self.n_fft,
            self.hop_length,
            &p1,
        )?;

        let spectral_sum = SpectralSummaries {
            mean_centroid: p2.mean_centroid,
            mean_flatness: p2.mean_flatness,
            total_power: p2.total_power,
            hf_power: p2.hf_power,
        };

        let mut tempo_info = analyze_tempo_with_rms(
            &p2.onset_env,
            Some(&p1.rms_frames),
            self.sr,
            self.hop_length,
            60.0,
            200.0,
        );
        let n_freqs = p1.n_freqs.max(1);
        let env_max = p2.onset_env.iter().copied().fold(0.0_f64, f64::max);
        if tempo_info.is_reliable && (env_max / n_freqs as f64) < 0.015 {
            tempo_info.is_reliable = false;
            tempo_info.bpm = 0.0;
            tempo_info.bpm_confidence = 0.0;
        }

        let acousticness = match p1.acoustic_base_opt {
            Some(base_raw) => {
                finalize_acousticness(base_raw, p2.harmonic_energy, p2.percussive_energy)
            }
            None => 0.0,
        };
        let active_frame_ratio = p1.active_frame_ratio;

        let energy =
            compute_energy_with_summaries(n_freqs, &p1.rms_frames, &p2.onset_env, &spectral_sum);
        let danceability = compute_danceability_with_summaries(
            spectral_sum.total_power,
            p2.bass_perc_power,
            &tempo_info,
        );
        let (valence, key_corr_strength) =
            compute_valence_with_summaries(&p2.chroma, &tempo_info, &spectral_sum);

        let non_clip = (1.0 - p1.clipping_ratio).clamp(0.0, 1.0);
        let conf_acoustic = active_frame_ratio * non_clip;
        let conf_energy = active_frame_ratio * non_clip;
        let conf_bpm = if tempo_info.is_reliable {
            tempo_info.bpm_confidence
        } else {
            0.0
        };
        let conf_dance = if active_frame_ratio > 0.0 {
            conf_bpm
        } else {
            0.0
        };
        let conf_valence = key_corr_strength * active_frame_ratio;

        Ok(MusicAnalysis {
            features: MusicFeatures {
                acousticness: sanitize_unit(acousticness),
                energy: sanitize_unit(energy),
                bpm: if tempo_info.is_reliable && tempo_info.bpm.is_finite() {
                    tempo_info.bpm.clamp(60.0, 200.0) as f32
                } else {
                    0.0
                },
                danceability: sanitize_unit(danceability),
                valence: sanitize_unit(valence),
            },
            confidences: FeatureConfidences {
                acousticness: sanitize_unit(conf_acoustic),
                energy: sanitize_unit(conf_energy),
                bpm: sanitize_unit(conf_bpm),
                danceability: sanitize_unit(conf_dance),
                valence: sanitize_unit(conf_valence),
            },
        })
    }
}

fn sanitize_unit(v: f64) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    let clamped = v.clamp(0.0, 1.0);
    ((clamped * 10_000.0).round() / 10_000.0) as f32
}
