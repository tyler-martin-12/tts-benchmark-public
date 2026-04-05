from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


ROOT = Path(__file__).resolve().parent
SENTENCES_PATH = ROOT / "sentences.json"
OUTPUT_DIR = ROOT / "output"
TRANSCRIPT_DIR = ROOT / "transcripts"
INDEX_PATH = ROOT / "transcripts.json"


def load_sentences() -> dict:
    with SENTENCES_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_sentence_index(corpus: dict) -> dict[str, dict]:
    index: dict[str, dict] = {}
    for category, payload in corpus.items():
        for item in payload["items"]:
            index[item["id"]] = {
                "category": category,
                "text": item["text"],
                "risk": item["risk"],
                "expected_pronunciation": item.get("expected_pronunciation", ""),
                "target_word": item.get("target_word", ""),
                "expected_ipa": item.get("expected_ipa", ""),
                "acceptable_pronunciations": item.get("acceptable_pronunciations", []),
                "likely_failure": item.get("likely_failure", ""),
                "eval_tier": item.get("eval_tier", ""),
                "auto_confidence": item.get("auto_confidence", "normal"),
                "auto_note": item.get("auto_note", ""),
            }
    return index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Back-transcribe generated TTS outputs with OpenAI ASR.")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["openai", "elevenlabs"],
        help="Systems to transcribe from output/[system]/...",
    )
    parser.add_argument(
        "--category",
        action="append",
        help="Restrict to one or more categories from sentences.json.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate transcript JSON even if it already exists.",
    )
    return parser.parse_args()


def transcribe_file(client: OpenAI, audio_path: Path, model: str) -> dict:
    with audio_path.open("rb") as handle:
        result = client.audio.transcriptions.create(
            model=model,
            file=handle,
            response_format="json",
        )
    if hasattr(result, "model_dump"):
        return result.model_dump()
    return dict(result)


def main() -> None:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is required for back-transcription.")

    model = os.getenv("OPENAI_TRANSCRIBE_MODEL", "gpt-4o-mini-transcribe")
    client = OpenAI(api_key=api_key)
    args = parse_args()

    corpus = load_sentences()
    sentence_index = build_sentence_index(corpus)
    categories = args.category or list(corpus.keys())

    unknown = sorted(set(categories) - set(corpus.keys()))
    if unknown:
        raise SystemExit(f"Unknown categories: {', '.join(unknown)}")

    all_results: list[dict] = []

    for system in args.systems:
        for category in categories:
            for item in corpus[category]["items"]:
                item_id = item["id"]
                audio_path = OUTPUT_DIR / system / category / f"{item_id}.mp3"
                output_path = TRANSCRIPT_DIR / system / category / f"{item_id}.json"

                if not audio_path.exists():
                    print(f"missing audio {audio_path.relative_to(ROOT)}")
                    continue

                if output_path.exists() and not args.overwrite:
                    print(f"skip {output_path.relative_to(ROOT)}")
                    with output_path.open("r", encoding="utf-8") as handle:
                        all_results.append(json.load(handle))
                    continue

                print(f"transcribe {audio_path.relative_to(ROOT)}")
                transcript_payload = transcribe_file(client, audio_path, model)

                record = {
                    "id": item_id,
                    "system": system,
                    "category": category,
                    "audio_path": str(audio_path.relative_to(ROOT)),
                    "source_text": sentence_index[item_id]["text"],
                    "risk": sentence_index[item_id]["risk"],
                    "expected_pronunciation": sentence_index[item_id]["expected_pronunciation"],
                    "target_word": sentence_index[item_id]["target_word"],
                    "expected_ipa": sentence_index[item_id]["expected_ipa"],
                    "likely_failure": sentence_index[item_id]["likely_failure"],
                    "eval_tier": sentence_index[item_id]["eval_tier"],
                    "auto_confidence": sentence_index[item_id]["auto_confidence"],
                    "auto_note": sentence_index[item_id]["auto_note"],
                    "transcription_model": model,
                    "transcript_text": transcript_payload.get("text", "").strip(),
                    "raw_response": transcript_payload,
                }

                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
                all_results.append(record)

    INDEX_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"wrote {INDEX_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
