# CLI Usage

## Synopsis

```text
sonicore [OPTIONS] --input <PATH>
```

## Options

| Flag | Short | Argument | Default | Description |
|---|---|---|---|---|
| `--input` | `-i` | `<PATH>` | *(required)* | Path to audio file (`WAV`, `FLAC`, `MP3`) |
| `--json` | — | none | `false` | Emit compact single-line JSON output |
| `--pretty` | — | none | `false` | Emit pretty-printed JSON output (takes precedence if combined with `--json`) |
| `--confidence` | — | none | `false` | Include independent `FeatureConfidences` indicators |
| `--help` | `-h` | none | — | Print help information |
| `--version` | `-V` | none | — | Print version information (`sonicore 1.0.0`) |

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
sonicore --input track.wav --pretty --confidence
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

## Exit Codes & Error Handling

- `0`: Success; results written to `stdout`.
- `1`: Runtime I/O or decoding failure (e.g. nonexistent file, permission denied, empty file, corrupt WAV/MP3, unsupported format). Error context is written to `stderr`.
- `2`: CLI argument parsing error (missing `--input`, unknown flag, duplicate `--input`). Usage hint is written to `stderr`.

> **Note:** `--help` descriptions and runtime error messages in `src/main.rs` / `src/error.rs` are currently localized in Turkish.
