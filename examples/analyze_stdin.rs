use sonicore::MusicFeatureEngine;
use std::io::{self, Read};

/// Standart girdiden (stdin) ham 32-bit float mono 22050 Hz PCM örnekleri okuyup analiz eder.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut buf = Vec::new();
    io::stdin().read_to_end(&mut buf)?;

    let samples: Vec<f32> = buf
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let engine = MusicFeatureEngine::new();
    let features = engine.analyze_samples(&samples, 22050)?;
    println!("{}", serde_json::to_string_pretty(&features)?);
    Ok(())
}
