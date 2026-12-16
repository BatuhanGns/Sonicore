#![forbid(unsafe_code)]

pub mod dsp;
pub mod engine;
pub mod error;
pub mod features;
pub mod io;
pub mod streaming;

use serde::{Deserialize, Serialize};

pub use engine::MusicFeatureEngine;
pub use error::{EngineError, Result};

/// Çıkarılan 5 temel müzik özelliği.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MusicFeatures {
    /// Akustiklik skoru [0.0, 1.0]
    pub acousticness: f32,
    /// Algısal enerji skoru [0.0, 1.0]
    pub energy: f32,
    /// Tempo (dakikadaki vuruş sayısı) [60.0, 200.0]
    pub bpm: f32,
    /// Dans edilebilirlik skoru [0.0, 1.0]
    pub danceability: f32,
    /// Duygusal pozitiflik / valans skoru [0.0, 1.0]
    pub valence: f32,
}

/// Beş özellik için [0.0, 1.0] aralığında bağımsız sinyal kanıtı / ölçüm kalitesi göstergeleri.
/// Kalibre edilmiş olasılık değildir; ana özellik skorlarını değiştirmez.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FeatureConfidences {
    pub acousticness: f32,
    pub energy: f32,
    pub bpm: f32,
    pub danceability: f32,
    pub valence: f32,
}

/// Özellik skorları ve bağımsız güvenilirlik göstergelerini bir arada tutan analiz çıktısı.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MusicAnalysis {
    pub features: MusicFeatures,
    pub confidences: FeatureConfidences,
}

/// Tempo güvenilirliği ve pencere uzlaşısı için isteğe bağlı tanısal çıktı.
/// `continuous_confidence` bir olasılık değil, [0.0, 1.0] aralığında sinyal kanıtı ölçeğidir.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TempoDiagnostics {
    pub raw_bpm_candidate: f32,
    pub continuous_confidence: f32,
    pub pulse_clarity: f32,
    pub beat_regularity: f32,
    pub window_active_count: u32,
    pub window_family_agree_ratio: f32,
    pub window_exact_agree_ratio: f32,
    pub window_octave_conflict_ratio: f32,
    pub reliability_reason: String,
}

/// İsteğe bağlı içsel analiz tanılama bilgileri.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalysisDiagnostics {
    pub tempo: TempoDiagnostics,
}

/// Özellik skorları, güvenilirlik göstergeleri ve isteğe bağlı tanılama bilgilerini içeren tam çıktı.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MusicAnalysisWithDiagnostics {
    pub features: MusicFeatures,
    pub confidences: FeatureConfidences,
    pub diagnostics: AnalysisDiagnostics,
}
