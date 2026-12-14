use thiserror::Error;

/// Müzik özellik çıkarma motoru hata türleri.
#[derive(Debug, Error)]
pub enum EngineError {
    #[error("Giriş/çıkış hatası: {0}")]
    Io(#[from] std::io::Error),

    #[error("Ses dosyası çözülemedi: {0}")]
    Decode(String),

    #[error("Yeniden örnekleme (resampling) hatası: {0}")]
    Resample(String),

    #[error("Geçersiz yapılandırma: {0}")]
    InvalidConfig(String),

    #[error("Ses verisi boş veya geçersiz örnekleme hızı")]
    EmptyAudio,
}

pub type Result<T> = std::result::Result<T, EngineError>;
