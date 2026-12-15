use std::{fs::File, path::Path};

use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymphoniaError,
    formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

use crate::error::{EngineError, Result};

/// WAV, FLAC veya MP3 dosyasını `symphonia` ile çözer ve mono `f64` vektörü + örnekleme hızı döndürür.
pub fn decode_audio_file<P: AsRef<Path>>(path: P) -> Result<(Vec<f64>, u32)> {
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
