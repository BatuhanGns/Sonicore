use std::path::PathBuf;

use anyhow::Context;
use clap::Parser;
use sonicore::MusicFeatureEngine;

#[derive(Debug, Parser)]
#[command(
    name = "sonicore",
    version,
    about = "Deterministik DSP tabanlı müzik özellik çıkarma motoru (ML yok)"
)]
struct Cli {
    /// Analiz edilecek ses dosyası yolu (WAV, FLAC, MP3)
    #[arg(short, long, value_name = "PATH")]
    input: PathBuf,

    /// JSON formatında çıktı üret
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Okunabilir (pretty-printed) JSON çıktısı üret
    #[arg(long, default_value_t = false)]
    pretty: bool,

    /// Çıktıya bağımsız FeatureConfidences göstergelerini dahil et
    #[arg(long, default_value_t = false)]
    confidence: bool,
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let engine = MusicFeatureEngine::new();
    let analysis = engine
        .analyze_path_with_confidence(&cli.input)
        .with_context(|| format!("Ses dosyası analiz edilemedi: {}", cli.input.display()))?;

    if cli.json || cli.pretty {
        let out = if cli.confidence {
            if cli.pretty {
                serde_json::to_string_pretty(&analysis)?
            } else {
                serde_json::to_string(&analysis)?
            }
        } else if cli.pretty {
            serde_json::to_string_pretty(&analysis.features)?
        } else {
            serde_json::to_string(&analysis.features)?
        };
        println!("{out}");
    } else {
        let f = &analysis.features;
        println!("acousticness : {:.4}", f.acousticness);
        println!("energy       : {:.4}", f.energy);
        println!("bpm          : {:.2}", f.bpm);
        println!("danceability : {:.4}", f.danceability);
        println!("valence      : {:.4}", f.valence);
        if cli.confidence {
            let c = &analysis.confidences;
            println!("--- confidences (evidence, not calibrated probability) ---");
            println!("conf.acousticness : {:.4}", c.acousticness);
            println!("conf.energy       : {:.4}", c.energy);
            println!("conf.bpm          : {:.4}", c.bpm);
            println!("conf.danceability : {:.4}", c.danceability);
            println!("conf.valence      : {:.4}", c.valence);
        }
    }

    Ok(())
}
