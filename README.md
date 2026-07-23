# Speech Similarity Tester

A small Python project for comparing a spoken candidate recording with one or
more reference recordings **without producing a transcript**.

The default method is:

1. Load and normalize the audio.
2. Extract frame-level WavLM speech representations.
3. Build a cosine-distance matrix.
4. Align the recordings with Dynamic Time Warping (DTW).
5. Convert the normalized distance into a heuristic 0–100 score.

An MFCC + DTW backend is also included as a lightweight baseline.

## Important limitation

The displayed percentage is a convenient test score, not a scientifically
calibrated probability. Use the `combined_distance` output to calibrate
thresholds with recordings from your real users, microphones, accents, and
noise conditions.

This project compares against **reference audio**. It does not accept reference
text directly and does not run ASR.

## Project layout

```text
speech_similarity_project/
├── compare.py
├── requirements.txt
├── speech_similarity/
│   ├── __init__.py
│   ├── audio.py
│   ├── backends.py
│   ├── cache.py
│   ├── dtw_compare.py
│   ├── engine.py
│   └── scoring.py
├── references/
├── candidates/
└── tests/
```

## Requirements

- Python 3.10–3.12 recommended
- WAV files are recommended
- Internet access on the first WavLM run so Hugging Face can download the model
- After the model is cached, comparison can run offline

## Installation

### 1. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Ubuntu/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a special CUDA or ROCm PyTorch build, install PyTorch using the command
recommended for your system, then install the remaining requirements.

## Prepare recordings

Put one or more correct recordings in `references/`.

Example:

```text
references/
├── speaker_1.wav
├── speaker_2.wav
└── speaker_3.wav
```

Put the recording being tested in `candidates/`.

```text
candidates/
└── candidate.wav
```

Recommended audio conditions:

- 16-bit or 24-bit WAV
- One speaker
- Minimal background music
- No aggressive noise suppression
- Similar microphone distance
- Full sentence, including natural pauses

The loader automatically converts audio to mono and 16 kHz and trims leading
and trailing silence.

## Run with WavLM

Compare with a directory of reference recordings:

```bash
python compare.py \
  --reference references \
  --candidate candidates/candidate.wav
```

Windows PowerShell:

```powershell
python compare.py --reference references --candidate candidates/candidate.wav
```

Compare with one reference:

```bash
python compare.py \
  --reference references/speaker_1.wav \
  --candidate candidates/candidate.wav
```

The first WavLM run downloads `microsoft/wavlm-base-plus`.

## Lightweight MFCC baseline

MFCC is much faster and does not download a model:

```bash
python compare.py \
  --reference references \
  --candidate candidates/candidate.wav \
  --backend mfcc
```

MFCC is more sensitive to speaker identity, microphone, and accent than WavLM.

## JSON output

```bash
python compare.py \
  --reference references \
  --candidate candidates/candidate.wav \
  --json
```

Example shape:

```json
{
  "backend": "wavlm:microsoft/wavlm-base-plus:layer=6",
  "candidate": "candidates/candidate.wav",
  "aggregation": "median",
  "similarity": 78.42,
  "combined_distance": 0.0809,
  "references": [
    {
      "reference": "references/speaker_1.wav",
      "similarity": 80.12,
      "acoustic_distance": 0.071,
      "duration_penalty": 0.008,
      "combined_distance": 0.079,
      "path_length": 785,
      "reference_duration_seconds": 14.8,
      "candidate_duration_seconds": 15.1
    }
  ]
}
```

## Useful options

```text
--backend wavlm|mfcc
--aggregation median|mean|best
--device auto|cpu|cuda|mps
--layer 6
--alpha 3.0
--duration-weight 0.15
--no-cache
--json
```

### WavLM layer

The default is hidden layer 6, which is a reasonable starting point for
phonetic/content comparison. Try layers 4–9 on your validation recordings.
Do not choose the best layer using only one speaker.

### Aggregation

- `median` — recommended default; robust when several references are available
- `mean` — uses every reference equally
- `best` — accepts the closest reference; useful when references cover many accents,
  but can be overly permissive

## How to calibrate it

Collect at least four groups:

1. Correct sentence, different speakers and speeds
2. One wrong number, such as `1920` versus `1910`
3. Missing or inserted words
4. Clearly different sentences

Run all recordings and save `combined_distance`.

Choose a threshold based on the errors you care about. For example, if all
correct recordings are below `0.11` and incorrect recordings are above `0.15`,
a first threshold could be around `0.13`. These numbers are only examples;
your real data determines the threshold.

The `similarity` field is computed as:

```text
100 × exp(-alpha × combined_distance)
```

Changing `alpha` changes the displayed percentage but does not change the raw
alignment result.

## Testing

Run unit tests:

```bash
pytest -q
```

Run a syntax check:

```bash
python -m compileall compare.py speech_similarity tests
```

## Known limitations

- This is sentence imitation/matching, not semantic comparison.
- It can still be affected by accent, voice, microphone, noise, and emotion.
- Direct acoustic comparison may not always distinguish very similar words or
  numbers reliably.
- A phoneme forced-alignment system is a better second stage when detecting one
  changed number or one missing word is critical.
- Long silence inside the sentence is not removed, because it is part of the
  timing/alignment.
- The first WavLM execution is slower because the model must be downloaded and
  initialized.

## Privacy

Audio is processed locally. The WavLM model download comes from Hugging Face on
the first run, but recordings are not uploaded by this project.
