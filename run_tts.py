from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from elevenlabs import ElevenLabs
from google.cloud import texttospeech
from openai import OpenAI


ROOT = Path(__file__).resolve().parent
SENTENCES_PATH = ROOT / "sentences.json"
OUTPUT_DIR = ROOT / "output"


def load_sentences() -> dict:
    with SENTENCES_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def synthesize_openai(text: str, destination: Path) -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_TTS_MODEL", "tts-1-hd")
    voice = os.getenv("OPENAI_TTS_VOICE", "onyx")

    ensure_parent(destination)
    with client.audio.speech.with_streaming_response.create(
        model=model,
        voice=voice,
        input=text,
        response_format="mp3",
    ) as response:
        response.stream_to_file(destination)


def synthesize_elevenlabs(text: str, destination: Path) -> None:
    api_key = os.getenv("ELEVENLABS_API_KEY")
    voice_id = os.getenv("ELEVENLABS_VOICE_ID")
    if not api_key or not voice_id:
        raise RuntimeError("ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID must be set.")

    client = ElevenLabs(api_key=api_key)
    model_id = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2")

    audio = client.text_to_speech.convert(
        voice_id=voice_id,
        model_id=model_id,
        output_format="mp3_44100_128",
        text=text,
    )

    ensure_parent(destination)
    with destination.open("wb") as handle:
        for chunk in audio:
            handle.write(chunk)


def synthesize_google(text: str, destination: Path) -> None:
    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not credentials_path:
        raise RuntimeError("GOOGLE_APPLICATION_CREDENTIALS is not set.")

    client = texttospeech.TextToSpeechClient()
    voice_name = os.getenv("GOOGLE_CLOUD_TTS_VOICE", "en-US-Neural2-D")
    language_code = "-".join(voice_name.split("-")[:2])

    response = client.synthesize_speech(
        request=texttospeech.SynthesizeSpeechRequest(
            input=texttospeech.SynthesisInput(text=text),
            voice=texttospeech.VoiceSelectionParams(
                language_code=language_code,
                name=voice_name,
            ),
            audio_config=texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.MP3
            ),
        )
    )

    ensure_parent(destination)
    destination.write_bytes(response.audio_content)


def build_systems() -> dict[str, Callable[[str, Path], None]]:
    return {
        "openai": synthesize_openai,
        "elevenlabs": synthesize_elevenlabs,
        "google": synthesize_google,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TTS synthesis across configured providers.")
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=sorted(build_systems().keys()),
        default=["openai", "elevenlabs"],
        help="Providers to run. Google is optional if credentials are configured.",
    )
    parser.add_argument(
        "--category",
        action="append",
        help="Restrict synthesis to one or more categories from sentences.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate files even when an output mp3 already exists.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip providers that are not fully configured instead of stopping the run.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    systems = build_systems()
    corpus = load_sentences()

    categories = args.category or list(corpus.keys())
    unknown = sorted(set(categories) - set(corpus.keys()))
    if unknown:
        raise SystemExit(f"Unknown categories: {', '.join(unknown)}")

    for system_name in args.systems:
        synthesize = systems[system_name]
        print(f"\n== {system_name} ==")
        system_failed = False
        for category in categories:
            for item in corpus[category]["items"]:
                destination = OUTPUT_DIR / system_name / category / f"{item['id']}.mp3"
                if destination.exists() and not args.overwrite:
                    print(f"skip {destination.relative_to(ROOT)}")
                    continue

                print(f"write {destination.relative_to(ROOT)}")
                try:
                    synthesize(item["text"], destination)
                except RuntimeError as exc:
                    if not args.skip_missing:
                        raise
                    print(f"skip {system_name}: {exc}")
                    system_failed = True
                    break
            if system_failed:
                break


if __name__ == "__main__":
    main()
