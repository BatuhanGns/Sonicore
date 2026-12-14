use sonicore::MusicFeatureEngine;
use std::env;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args()
        .nth(1)
        .expect("Kullanım: cargo run --example analyze_file -- <ses_dosyasi>");
    let engine = MusicFeatureEngine::new();
    let features = engine.analyze_path(&path)?;
    println!("{}", serde_json::to_string_pretty(&features)?);
    Ok(())
}
