use std::path::Path;

use crate::{
    dsp::stft::SpectralSummaries,
    error::{EngineError, Result},
    features::{
        acousticness::finalize_acousticness,
        bpm::{analyze_tempo_with_bands, BandOnsets},
        danceability::compute_danceability_with_flux,
        energy::compute_energy_with_summaries,
        valence::compute_valence_with_summaries,
    },
    streaming::{
        collect_pass1_from_chunks, collect_pass2_from_chunks, probe_sample_rate, stream_decode_mono,
    },
    AnalysisDiagnostics, FeatureConfidences, MusicAnalysis, MusicAnalysisWithDiagnostics,
    MusicFeatures, TempoDiagnostics,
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

    /// Diskten desteklenen bir ses dosyasını (WAV, FLAC, MP3, M4A, MP4, AAC, OGG Vorbis, AIFF) okuyup 5 müzik özelliğini hesaplar.
    pub fn analyze_path<P: AsRef<Path>>(&self, path: P) -> Result<MusicFeatures> {
        Ok(self.analyze_path_with_confidence(path)?.features)
    }

    /// Diskten desteklenen bir ses dosyasını (WAV, FLAC, MP3, M4A, MP4, AAC, OGG Vorbis, AIFF) akışlı (2 geçişli) okuyup özellikleri ve
    /// bağımsız güvenilirlik göstergelerini döndürür.
    pub fn analyze_path_with_confidence<P: AsRef<Path>>(&self, path: P) -> Result<MusicAnalysis> {
        let full = self.analyze_path_with_diagnostics(path)?;
        Ok(MusicAnalysis {
            features: full.features,
            confidences: full.confidences,
        })
    }

    /// Diskten desteklenen bir ses dosyasını (WAV, FLAC, MP3, M4A, MP4, AAC, OGG Vorbis, AIFF) akışlı okuyup özellikler, güvenilirlikler ve tanısal bilgileri döndürür.
    pub fn analyze_path_with_diagnostics<P: AsRef<Path>>(
        &self,
        path: P,
    ) -> Result<MusicAnalysisWithDiagnostics> {
        let path_ref = path.as_ref();
        let src_sr = probe_sample_rate(path_ref)?;
        self.analyze_stream_with_diagnostics(src_sr, |on_chunk| {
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
        let full = self.analyze_samples_with_diagnostics(samples, sr)?;
        Ok(MusicAnalysis {
            features: full.features,
            confidences: full.confidences,
        })
    }

    /// Bellekteki mono `f32` örnek dilimini özellikler, güvenilirlikler ve tanısal bilgilerle analiz eder.
    pub fn analyze_samples_with_diagnostics(
        &self,
        samples: &[f32],
        sr: u32,
    ) -> Result<MusicAnalysisWithDiagnostics> {
        if samples.is_empty() || sr == 0 {
            return Err(EngineError::EmptyAudio);
        }
        let mut chunk_buf = Vec::with_capacity(4096);
        self.analyze_stream_with_diagnostics(sr, |on_chunk| {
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
        let full = self.analyze_f64_with_diagnostics(samples, sr)?;
        Ok(MusicAnalysis {
            features: full.features,
            confidences: full.confidences,
        })
    }

    /// İç `f64` analiz boru hattı (tanısal bilgilerle).
    pub fn analyze_f64_with_diagnostics(
        &self,
        samples: &[f64],
        sr: u32,
    ) -> Result<MusicAnalysisWithDiagnostics> {
        if samples.is_empty() || sr == 0 {
            return Err(EngineError::EmptyAudio);
        }
        let mut chunk_buf = Vec::with_capacity(4096);
        self.analyze_stream_with_diagnostics(sr, |on_chunk| {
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
    fn analyze_stream_with_diagnostics<F>(
        &self,
        src_sr: u32,
        mut stream_source: F,
    ) -> Result<MusicAnalysisWithDiagnostics>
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
            return Ok(MusicAnalysisWithDiagnostics {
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
                diagnostics: AnalysisDiagnostics {
                    tempo: TempoDiagnostics {
                        raw_bpm_candidate: 0.0,
                        continuous_confidence: 0.0,
                        pulse_clarity: 0.0,
                        beat_regularity: 0.0,
                        window_active_count: 0,
                        window_family_agree_ratio: 0.0,
                        window_exact_agree_ratio: 0.0,
                        window_octave_conflict_ratio: 0.0,
                        reliability_reason: "silence_below_floor".to_string(),
                    },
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

        let bands = BandOnsets {
            low: &p2.low_onset_env,
            mid: &p2.mid_onset_env,
            high: &p2.high_onset_env,
        };
        let mut tempo_info = analyze_tempo_with_bands(
            &p2.onset_env,
            Some(&p1.rms_frames),
            Some(bands),
            self.sr,
            self.hop_length,
            60.0,
            200.0,
        );
        let n_freqs = p1.n_freqs.max(1);
        let env_max = p2.onset_env.iter().copied().fold(0.0_f64, f64::max);
        let env_p95 = crate::dsp::normalization::percentile(&p2.onset_env, 95.0);
        let flux_density = env_max / n_freqs as f64;
        let sustained_flux_density = env_p95 / n_freqs as f64;
        if flux_density < 0.015 || sustained_flux_density < 0.010 {
            tempo_info.is_reliable = false;
            tempo_info.bpm = 0.0;
            tempo_info.bpm_confidence = 0.0;
            tempo_info.raw_bpm_candidate = 0.0;
            tempo_info.rejection_reason = Some("low_onset_flux_density");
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
        let perc_activity = crate::dsp::normalization::minmax_norm(flux_density, 0.005, 0.035);
        let danceability = compute_danceability_with_flux(
            spectral_sum.total_power,
            p2.bass_perc_power,
            flux_density,
            &tempo_info,
        ) * (0.25 + 0.75 * perc_activity);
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
        let conf_dance = if active_frame_ratio > 0.0 && tempo_info.is_reliable {
            0.50 * tempo_info.bpm_confidence + 0.50 * tempo_info.pulse_clarity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let conf_valence = key_corr_strength * active_frame_ratio;

        let reliability_reason = tempo_info
            .rejection_reason
            .unwrap_or(if tempo_info.is_reliable {
                "reliable"
            } else {
                "unreliable"
            })
            .to_string();

        Ok(MusicAnalysisWithDiagnostics {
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
            diagnostics: AnalysisDiagnostics {
                tempo: TempoDiagnostics {
                    raw_bpm_candidate: if tempo_info.raw_bpm_candidate.is_finite()
                        && tempo_info.raw_bpm_candidate > 0.0
                    {
                        tempo_info.raw_bpm_candidate.clamp(50.0, 210.0) as f32
                    } else {
                        0.0
                    },
                    continuous_confidence: sanitize_unit(tempo_info.bpm_confidence),
                    pulse_clarity: sanitize_unit(tempo_info.pulse_clarity),
                    beat_regularity: sanitize_unit(tempo_info.beat_regularity),
                    window_active_count: tempo_info.window_active_count as u32,
                    window_family_agree_ratio: sanitize_unit(tempo_info.window_family_agree_ratio),
                    window_exact_agree_ratio: sanitize_unit(tempo_info.window_exact_agree_ratio),
                    window_octave_conflict_ratio: sanitize_unit(
                        tempo_info.window_octave_conflict_ratio,
                    ),
                    reliability_reason,
                },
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
