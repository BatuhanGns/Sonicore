# CLI Usage

## Synopsis

```text
sonicore [OPTIONS] --input <PATH>
```

## Options

| Flag | Short | Argument | Default | Description |
|---|---|---|---|---|
| `--input` | `-i` | `<PATH>` | *(required)* | Path to the audio file to analyze (`WAV`, `FLAC`, `MP3`, `M4A`, `MP4`, `AAC`, `OGG Vorbis`, `AIFF`) |
| `--json` | — | none | `false` | Emit compact JSON output |
| `--pretty` | — | none | `false` | Emit pretty-printed JSON output (takes precedence if combined with `--json`) |
| `--confidence` | — | none | `false` | Include independent `FeatureConfidences` indicators in the output |
| `--diagnostics` | — | none | `false` | Include internal tempo and reliability diagnostics (`AnalysisDiagnostics`) in JSON output (`--json` or `--pretty`); implies `features` and `confidences` in the JSON envelope |
| `--help` | `-h` | none | — | Print help |
| `--version` | `-V` | none | — | Print version (`sonicore 1.1.1`) |

> **Note:** In default human-readable mode (without `--json` or `--pretty`), `--diagnostics` does not alter `stdout`. Use `--json --diagnostics` or `--pretty --diagnostics` to inspect `diagnostics.tempo`.

## Examples

### 1. Default Human-Readable Output

```bash
sonicore --input track.wav
```

```text
acousticness : 0.3795
energy       : 0.6835
bpm          : 117.82
danceability : 0.6557
valence      : 0.5681
```

### 2. Compact JSON (Backward-Compatible Standard Format)

```bash
sonicore --input track.wav --json
```

```json
{"acousticness":0.3795,"energy":0.6835,"bpm":117.82,"danceability":0.6557,"valence":0.5681}
```

### 3. Pretty JSON with Confidence Indicators

```bash
sonicore --input track.wav --json --pretty --confidence
```

```json
{
  "features": {
    "acousticness": 0.3795,
    "energy": 0.6835,
    "bpm": 117.82,
    "danceability": 0.6557,
    "valence": 0.5681
  },
  "confidences": {
    "acousticness": 1.0,
    "energy": 1.0,
    "bpm": 0.5354,
    "danceability": 0.5644,
    "valence": 0.462
  }
}
```

### 4. Pretty JSON with Tempo Diagnostics

```bash
sonicore --input track.wav --json --pretty --diagnostics
```

```json
{
  "features": {
    "acousticness": 0.3795,
    "energy": 0.6835,
    "bpm": 117.82,
    "danceability": 0.6557,
    "valence": 0.5681
  },
  "confidences": {
    "acousticness": 1.0,
    "energy": 1.0,
    "bpm": 0.5354,
    "danceability": 0.5644,
    "valence": 0.462
  },
  "diagnostics": {
    "tempo": {
      "raw_bpm_candidate": 117.82,
      "continuous_confidence": 0.5354,
      "pulse_clarity": 0.5934,
      "beat_regularity": 0.8461,
      "window_active_count": 15,
      "window_family_agree_ratio": 0.6199,
      "window_exact_agree_ratio": 0.6199,
      "window_octave_conflict_ratio": 0.0,
      "reliability_reason": "reliable"
    }
  }
}
```

## Exit Codes & Standardized Error Output

- `0`: Success; analysis results are written to `stdout`. In JSON mode (`--json` or `--pretty`), `stdout` contains only valid JSON.
- `1`: Runtime I/O, decoding, resampling, or configuration error. Standardized `error:`, `detail:`, and `hint:` lines are written to `stderr`.
- `2`: CLI argument parsing error (missing `--input`, unknown flag, duplicate `--input`). Usage information is written to `stderr`.

Example error output (`sonicore --input missing.wav`):

```text
error: Input file not found: missing.wav
detail: No such file or directory (os error 2)
hint: Check the file path and try again.
```
