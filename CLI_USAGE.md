# CLI Usage

## Synopsis

```text
sonicore [OPTIONS] --input <PATH>
```

## Options

| Flag | Short | Argument | Default | Description |
|---|---|---|---|---|
| `--input` | `-i` | `<PATH>` | *(required)* | Path to the audio file to analyze (`WAV`, `FLAC`, `MP3`) |
| `--json` | — | none | `false` | Emit compact JSON output |
| `--pretty` | — | none | `false` | Emit pretty-printed JSON output (takes precedence if combined with `--json`) |
| `--confidence` | — | none | `false` | Include independent `FeatureConfidences` indicators in the output |
| `--help` | `-h` | none | — | Print help |
| `--version` | `-V` | none | — | Print version (`sonicore 1.0.1`) |

## Examples

### 1. Default Human-Readable Output

```bash
sonicore --input track.wav
```

```text
acousticness : 0.7185
energy       : 0.4541
bpm          : 0.00
danceability : 0.0522
valence      : 0.5892
```

### 2. Compact JSON

```bash
sonicore --input track.wav --json
```

```json
{"acousticness":0.7185,"energy":0.4541,"bpm":0.0,"danceability":0.0522,"valence":0.5892}
```

### 3. Pretty JSON with Confidence Indicators

```bash
sonicore --input track.wav --json --pretty --confidence
```

```json
{
  "features": {
    "acousticness": 0.7185,
    "energy": 0.4541,
    "bpm": 0.0,
    "danceability": 0.0522,
    "valence": 0.5892
  },
  "confidences": {
    "acousticness": 1.0,
    "energy": 1.0,
    "bpm": 0.0,
    "danceability": 0.0,
    "valence": 0.8112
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
