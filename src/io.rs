use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::{
    audio::SampleBuffer,
    codecs::{CodecParameters, DecoderOptions, CODEC_TYPE_NULL},
    errors::Error as SymphoniaError,
    formats::{FormatOptions, FormatReader},
    io::MediaSourceStream,
    meta::MetadataOptions,
    probe::Hint,
};

use crate::error::{EngineError, Result};

/// Desteklenen kapsayıcı/akış sihirli baytları ile içerik tabanlı ön sınıflandırma.
/// Yalnızca hata mesajlarını (bozuk vs desteklenmeyen medya) netleştirmek için kullanılır;
/// gerçek çözümleme kararı Symphonia probe tarafından verilir.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ContainerHint {
    Supported(&'static str),
    Unsupported(&'static str),
    Unknown,
}

fn sniff_container_header(header: &[u8]) -> ContainerHint {
    if header.len() >= 12 && &header[0..4] == b"RIFF" {
        return match &header[8..12] {
            b"WAVE" => ContainerHint::Supported("WAV"),
            b"AVI " => ContainerHint::Unsupported("AVI"),
            b"WEBP" => ContainerHint::Unsupported("WebP"),
            _ => ContainerHint::Unsupported("RIFF"),
        };
    }
    if header.len() >= 12 && &header[0..4] == b"FORM" {
        return match &header[8..12] {
            b"AIFF" | b"AIFC" => ContainerHint::Supported("AIFF"),
            _ => ContainerHint::Unsupported("IFF"),
        };
    }
    if header.len() >= 4 && &header[0..4] == b"fLaC" {
        return ContainerHint::Supported("FLAC");
    }
    if header.len() >= 4 && &header[0..4] == b"OggS" {
        return ContainerHint::Supported("OGG");
    }
    if header.len() >= 8 && &header[4..8] == b"ftyp" {
        return ContainerHint::Supported("MP4/M4A");
    }
    if header.len() >= 4 && &header[0..4] == b"caff" {
        return ContainerHint::Unsupported("CAF");
    }
    if header.len() >= 4 && &header[0..4] == b"\x1a\x45\xdf\xa3" {
        return ContainerHint::Unsupported("Matroska/WebM");
    }
    if header.len() >= 4 && &header[0..4] == b"\x30\x26\xb2\x75" {
        return ContainerHint::Unsupported("ASF/WMA");
    }
    if header.len() >= 4 && &header[0..4] == b"PK\x03\x04" {
        return ContainerHint::Unsupported("ZIP archive");
    }
    if header.len() >= 4 && &header[0..4] == b"%PDF" {
        return ContainerHint::Unsupported("PDF");
    }
    if header.len() >= 8 && &header[0..8] == b"\x89PNG\r\n\x1a\n" {
        return ContainerHint::Unsupported("PNG image");
    }
    if header.len() >= 3 && &header[0..3] == b"\xff\xd8\xff" {
        return ContainerHint::Unsupported("JPEG image");
    }
    if header.len() >= 3 && &header[0..3] == b"ID3" {
        return ContainerHint::Supported("MP3/ID3");
    }
    if header.len() >= 2 && header[0] == 0xFF {
        // ADTS AAC syncword: 12 bits set (0xFFF), layer bits (bits 1..2 of byte 1) == 0b00
        if (header[1] & 0xF6) == 0xF0 {
            return ContainerHint::Supported("AAC (ADTS)");
        }
        // MPEG Audio frame syncword: 11 bits set (0xFFE), layer != 0b00
        if (header[1] & 0xE0) == 0xE0 && (header[1] & 0x06) != 0x00 {
            return ContainerHint::Supported("MP3");
        }
    }
    ContainerHint::Unknown
}

fn read_header_bytes(file: &mut File) -> Result<(u64, [u8; 16], usize)> {
    let len = file.metadata()?.len();
    if len == 0 {
        return Err(EngineError::EmptyAudio);
    }
    let mut header = [0u8; 16];
    let n = file.read(&mut header)?;
    file.seek(SeekFrom::Start(0))?;
    Ok((len, header, n))
}

fn probe_with_hint(
    file: File,
    hint: &Hint,
) -> std::result::Result<Box<dyn FormatReader>, SymphoniaError> {
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    symphonia::default::get_probe()
        .format(
            hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map(|probed| probed.format)
}

fn format_probe_error(err: SymphoniaError, header: &[u8]) -> EngineError {
    match sniff_container_header(header) {
        ContainerHint::Supported(fmt) => {
            EngineError::Decode(format!("Corrupted or invalid {fmt} audio data: {err}"))
        }
        ContainerHint::Unsupported(fmt) => {
            EngineError::Decode(format!("Unsupported audio format ({fmt}): {err}"))
        }
        ContainerHint::Unknown => match err {
            SymphoniaError::Unsupported(_) => {
                EngineError::Decode(format!("Unsupported audio format: {err}"))
            }
            _ => EngineError::Decode(format!("Failed to detect audio format: {err}")),
        },
    }
}

/// Dosya içeriğini (sihirli baytları) esas alarak ses kapsayıcısını açar ve ilk geçerli
/// ses parçasını seçer. Uzantı yalnızca ilk ipucu olarak kullanılır; başarısız olursa
/// uzantısız içerik tabanlı yeniden tarama yapılır.
pub(crate) fn open_and_select_audio(
    path: &Path,
) -> Result<(Box<dyn FormatReader>, u32, u32, CodecParameters)> {
    let mut file = File::open(path)?;
    let (_len, header, header_len) = read_header_bytes(&mut file)?;
    let header_slice = &header[..header_len];

    let mut hint = Hint::new();
    let has_ext = if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if !ext.is_empty() {
            hint.with_extension(ext);
            true
        } else {
            false
        }
    } else {
        false
    };

    let format = match probe_with_hint(file, &hint) {
        Ok(fmt) => fmt,
        Err(first_err) => {
            if has_ext {
                // Uzantı yanıltıcı olabilir (ör. `.txt` veya `.mp3` uzantılı FLAC/M4A);
                // uzantısız içerik tabanlı probe ile tekrar dene.
                let mut retry_file = File::open(path)?;
                retry_file.seek(SeekFrom::Start(0))?;
                match probe_with_hint(retry_file, &Hint::new()) {
                    Ok(fmt) => fmt,
                    Err(second_err) => {
                        return Err(format_probe_error(second_err, header_slice));
                    }
                }
            } else {
                return Err(format_probe_error(first_err, header_slice));
            }
        }
    };

    // MP4 gibi çoklu akış içeren kapsayıcılarda ses parçasını güvenle seç.
    let track = format
        .default_track()
        .filter(|t| t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some())
        .or_else(|| {
            format.tracks().iter().find(|t| {
                t.codec_params.codec != CODEC_TYPE_NULL && t.codec_params.sample_rate.is_some()
            })
        })
        .ok_or_else(|| {
            EngineError::Decode(
                "Unsupported audio format: no supported audio track found".to_string(),
            )
        })?;

    let track_id = track.id;
    let sr = track
        .codec_params
        .sample_rate
        .ok_or_else(|| EngineError::Decode("Unable to determine sample rate".to_string()))?;
    let codec_params = track.codec_params.clone();

    Ok((format, track_id, sr, codec_params))
}

/// Desteklenen bir ses dosyasını (WAV, FLAC, MP3, M4A, MP4, AAC, OGG Vorbis, AIFF)
/// `symphonia` ile çözer ve mono `f64` vektörü + örnekleme hızı döndürür.
pub fn decode_audio_file<P: AsRef<Path>>(path: P) -> Result<(Vec<f64>, u32)> {
    let (mut format, track_id, sr, codec_params) = open_and_select_audio(path.as_ref())?;

    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|e| EngineError::Decode(e.to_string()))?;

    let mut mono_samples: Vec<f64> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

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

        let samples = buf.samples();
        for frame in samples.chunks_exact(channels) {
            let sum: f64 = frame.iter().map(|&s| s as f64).sum();
            mono_samples.push(sum / channels as f64);
        }
    }

    if mono_samples.is_empty() {
        return Err(EngineError::EmptyAudio);
    }

    Ok((mono_samples, sr))
}

/// Mono `f64` sinyalini `rubato` Sinc interpolasyonu ile `target_sr` hızına yeniden örnekler.
/// `SincFixedIn` başlangıçta sıfır-faz hizalaması yaptığı için ek `output_delay` kırpması
/// uygulanmaz; kısmi son bloklarda `process_partial` + sıfır flush ile çıkış uzunluğu
/// tam olarak `round(samples.len() * target_sr / src_sr)` olarak döndürülür.
pub fn resample_mono(samples: &[f64], src_sr: u32, target_sr: u32) -> Result<Vec<f64>> {
    if samples.is_empty() || src_sr == 0 || target_sr == 0 {
        return Err(EngineError::EmptyAudio);
    }
    if src_sr == target_sr {
        return Ok(samples.to_vec());
    }

    let ratio = target_sr as f64 / src_sr as f64;
    let params = SincInterpolationParameters {
        sinc_len: 128,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 128,
        window: WindowFunction::BlackmanHarris2,
    };

    let chunk_size = 1024usize;
    let mut resampler = SincFixedIn::<f64>::new(ratio, 2.0, params, chunk_size, 1)
        .map_err(|e| EngineError::Resample(e.to_string()))?;

    let delay = resampler.output_delay();
    let expected_len = (samples.len() as f64 * ratio).round().max(1.0) as usize;
    let mut raw_out = Vec::with_capacity(expected_len + delay + chunk_size);
    let mut chunk_buf = vec![0.0_f64; chunk_size];
    let mut pos = 0usize;

    // Tam chunk_size blokları
    while pos + chunk_size <= samples.len() {
        chunk_buf.copy_from_slice(&samples[pos..pos + chunk_size]);
        let res = resampler
            .process(&[chunk_buf.as_slice()], None)
            .map_err(|e| EngineError::Resample(e.to_string()))?;
        raw_out.extend_from_slice(&res[0]);
        pos += chunk_size;
    }

    // Kısmi son blok (1024 örnekten kısa girişler dahil)
    if pos < samples.len() {
        let tail = &samples[pos..];
        let res = resampler
            .process_partial(Some(&[tail]), None)
            .map_err(|e| EngineError::Resample(e.to_string()))?;
        raw_out.extend_from_slice(&res[0]);
    }

    // Filtre kuyruğunu boşaltmak için en az sinc_len / 2 = 64 giriş örneği kadar sıfırla flush et
    let flush_in = ((delay as f64 / ratio).ceil() as usize).max(64);
    let flush_zeros = vec![0.0_f64; flush_in];
    for chunk in flush_zeros.chunks(chunk_size) {
        let res = if chunk.len() == chunk_size {
            resampler.process(&[chunk], None)
        } else {
            resampler.process_partial(Some(&[chunk]), None)
        }
        .map_err(|e| EngineError::Resample(e.to_string()))?;
        raw_out.extend_from_slice(&res[0]);
    }

    let end = expected_len.min(raw_out.len());
    raw_out.truncate(end);
    if raw_out.len() < expected_len {
        raw_out.resize(expected_len, 0.0);
    }

    Ok(raw_out)
}

/// Sahipli `Vec<f64>` üzerinde yeniden örnekleme yapar; `src_sr == target_sr` iken
/// kopyasız taşır, farklıysa yeniden örnekleme sonrası kaynak vektörü hemen serbest bırakır.
pub fn resample_mono_owned(samples: Vec<f64>, src_sr: u32, target_sr: u32) -> Result<Vec<f64>> {
    if samples.is_empty() || src_sr == 0 || target_sr == 0 {
        return Err(EngineError::EmptyAudio);
    }
    if src_sr == target_sr {
        return Ok(samples);
    }
    let out = resample_mono(&samples, src_sr, target_sr)?;
    drop(samples);
    Ok(out)
}
