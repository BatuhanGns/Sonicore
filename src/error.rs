use thiserror::Error;

/// Error types returned by the Sonicore audio feature extraction engine.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Failed to decode audio file: {0}")]
    Decode(String),

    #[error("Resampling error: {0}")]
    Resample(String),

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Audio data is empty or has an invalid sample rate")]
    EmptyAudio,
}

pub type Result<T> = std::result::Result<T, EngineError>;
