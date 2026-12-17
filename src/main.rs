use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use sonicore::{EngineError, MusicFeatureEngine};

#[derive(Debug, Parser)]
#[command(
    name = "sonicore",
    version,
    about = "Deterministic DSP-based audio feature extraction engine (no machine learning)"
)]
struct Cli {
    /// Path to the audio file to analyze (WAV, FLAC, MP3, M4A, MP4, AAC, OGG Vorbis, AIFF)
    #[arg(short, long, value_name = "PATH")]
    input: PathBuf,

    /// Emit compact JSON output
    #[arg(long, default_value_t = false)]
    json: bool,

    /// Emit pretty-printed JSON output
    #[arg(long, default_value_t = false)]
    pretty: bool,

    /// Include independent FeatureConfidences indicators in the output
    #[arg(long, default_value_t = false)]
    confidence: bool,

    /// Include internal tempo and reliability diagnostics in the output
    #[arg(long, default_value_t = false)]
    diagnostics: bool,
}

fn print_error(path: &std::path::Path, err: &EngineError) {
    let p = path.display();
    match err {
        EngineError::Io(io_err) => match io_err.kind() {
            ErrorKind::NotFound => {
                eprintln!("error: Input file not found: {p}");
                eprintln!("detail: {io_err}");
                eprintln!("hint: Check the file path and try again.");
            }
            ErrorKind::PermissionDenied => {
                eprintln!("error: Failed to read input file (permission denied): {p}");
                eprintln!("detail: {io_err}");
                eprintln!("hint: Check file permissions and try again.");
            }
            _ => {
                eprintln!("error: Failed to read input file: {p}");
                eprintln!("detail: {io_err}");
            }
        },
        EngineError::Decode(msg) => {
            if msg.contains("Unsupported audio format")
                || msg.contains("unsupported feature")
                || msg.contains("no suitable")
            {
                eprintln!("error: Unsupported or invalid audio format: {p}");
                eprintln!("detail: {msg}");
                eprintln!("hint: Supported formats are WAV, FLAC, MP3, M4A, MP4 (audio), AAC, OGG Vorbis, and AIFF.");
            } else {
                eprintln!("error: Failed to decode audio file: {p}");
                eprintln!("detail: {msg}");
                eprintln!(
                    "hint: Verify that the file is a valid, uncorrupted WAV, FLAC, MP3, M4A, MP4, AAC, OGG Vorbis, or AIFF file."
                );
            }
        }
        EngineError::EmptyAudio => {
            eprintln!("error: Audio data is empty or has an invalid sample rate: {p}");
            eprintln!("hint: Provide a non-empty WAV, FLAC, MP3, M4A, MP4, AAC, OGG Vorbis, or AIFF file.");
        }
        EngineError::Resample(msg) => {
            eprintln!("error: Failed to resample audio file: {p}");
            eprintln!("detail: {msg}");
        }
        EngineError::InvalidConfig(msg) => {
            eprintln!("error: Invalid engine configuration");
            eprintln!("detail: {msg}");
        }
    }
}

fn run(cli: Cli) -> Result<(), ExitCode> {
    let engine = MusicFeatureEngine::new();
    let full = match engine.analyze_path_with_diagnostics(&cli.input) {
        Ok(res) => res,
        Err(err) => {
            print_error(&cli.input, &err);
            return Err(ExitCode::from(1));
        }
    };
    let analysis = sonicore::MusicAnalysis {
        features: full.features,
        confidences: full.confidences,
    };

    if cli.json || cli.pretty {
        let json_res = if cli.diagnostics {
            if cli.pretty {
                serde_json::to_string_pretty(&full)
            } else {
                serde_json::to_string(&full)
            }
        } else if cli.confidence {
            if cli.pretty {
                serde_json::to_string_pretty(&analysis)
            } else {
                serde_json::to_string(&analysis)
            }
        } else if cli.pretty {
            serde_json::to_string_pretty(&analysis.features)
        } else {
            serde_json::to_string(&analysis.features)
        };

        match json_res {
            Ok(out) => println!("{out}"),
            Err(err) => {
                eprintln!("error: Failed to serialize analysis output to JSON");
                eprintln!("detail: {err}");
                return Err(ExitCode::from(1));
            }
        }
    } else {
        let f = &analysis.features;
        println!("acousticness : {:.4}", f.acousticness);
        println!("energy       : {:.4}", f.energy);
        println!("bpm          : {:.2}", f.bpm);
        println!("danceability : {:.4}", f.danceability);
        println!("valence      : {:.4}", f.valence);
        if cli.confidence {
            let c = &analysis.confidences;
            println!("--- confidences (evidence indicators, not calibrated probabilities) ---");
            println!("conf.acousticness : {:.4}", c.acousticness);
            println!("conf.energy       : {:.4}", c.energy);
            println!("conf.bpm          : {:.4}", c.bpm);
            println!("conf.danceability : {:.4}", c.danceability);
            println!("conf.valence      : {:.4}", c.valence);
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => code,
    }
}
