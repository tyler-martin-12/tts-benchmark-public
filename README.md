# TTS Benchmark

Stress-test text-to-speech systems against journalism-style edge cases that commonly produce pronunciation and pacing errors.

This public repo contains:
- the benchmark sentence set
- generation and evaluation scripts
- tiered review notebooks
- generated demo audio reels
- aggregate result artifacts used in the accompanying blog post

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Populate `.env` with the providers you want to test. OpenAI and ElevenLabs are supported out of the box. Google Cloud TTS is optional.

## Usage

Generate audio:

```bash
python run_tts.py
```

Generate the focused demo pair set and combined reels:

```bash
python generate_demo_pairs.py
```

Only run selected systems:

```bash
python run_tts.py --systems openai elevenlabs
```

Back-transcribe the generated MP3s with OpenAI speech-to-text:

```bash
python transcribe_outputs.py --systems openai elevenlabs
```

Run phoneme recognition for the `phoneme` tier:

```bash
python recognize_phones.py --backend allosaurus --overwrite
```

Run the MFA alignment backend for the `phoneme` tier:

```bash
$HOME/miniforge3/bin/mamba create -y -n mfa-aligner -c conda-forge python=3.11 montreal-forced-aligner
$HOME/miniforge3/envs/mfa-aligner/bin/python -m montreal_forced_aligner model download dictionary english_us_arpa
$HOME/miniforge3/envs/mfa-aligner/bin/python -m montreal_forced_aligner model download acoustic english_us_arpa
export MFA_PYTHON_BIN="$HOME/miniforge3/envs/mfa-aligner/bin/python"
python recognize_phones.py --backend mfa --overwrite
```

Generate tier-aware auto-scores:

```bash
python score_transcripts.py
```

Open the WER review notebook:

```bash
jupyter notebook review_wer_notebook.ipynb
```

Open the phoneme review notebook:

```bash
jupyter notebook review_phoneme_notebook.ipynb
```

Open the manual review notebook:

```bash
jupyter notebook review_manual_notebook.ipynb
```

Artifacts now align to the blog methodology:
- `results/wer_results.json`
- `results/phoneme_results.json`
- `results/manual_results.json`
- `results/methodology_summary.md`

The generated MP3s under `output/` are intentionally included here so the notebooks and demo assets work out of the box.

Backend note:
- `allosaurus` works in this repo today
- `mfa` is now installable in a separate conda env on this machine; the script auto-detects `~/miniforge3/envs/mfa-aligner/bin/python` or respects `MFA_PYTHON_BIN`
- `mfa` is fully wired for phoneme-tier scoring and emits target-word phone spans with timestamps
- the repo still keeps `allosaurus` as the fallback backend because it is faster and easier to run
- the recognizer script exposes `--backend allosaurus|mfa` so switching backends does not require another refactor

Audio files are written to `output/[system]/[category]/[id].mp3`. Transcript JSON files are written to `transcripts/[system]/[category]/[id].json`, with an aggregate index at `transcripts.json`.
