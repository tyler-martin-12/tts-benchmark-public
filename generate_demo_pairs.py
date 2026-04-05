from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from dotenv import load_dotenv

from run_tts import build_systems


ROOT = Path(__file__).resolve().parent
DEMO_SENTENCES_PATH = ROOT / "demo_sentences.json"
DEMO_OUTPUT_DIR = ROOT / "output" / "demo_pairs"
FALLBACK_FFMPEG_PATHS = [
    "/opt/homebrew/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate focused demo TTS pairs and combined reels.")
    parser.add_argument(
        "--systems",
        nargs="+",
        choices=["openai", "elevenlabs"],
        default=["openai", "elevenlabs"],
        help="Providers to synthesize for the demo set.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate per-sentence MP3s even if they already exist.",
    )
    parser.add_argument(
        "--skip-reels",
        action="store_true",
        help="Only generate the individual clips and skip the combined reel per provider.",
    )
    return parser.parse_args()


def load_demo_sentences() -> dict:
    with DEMO_SENTENCES_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    for candidate in FALLBACK_FFMPEG_PATHS:
        if Path(candidate).exists():
            return candidate
    raise RuntimeError("Could not find ffmpeg for demo reel generation.")


def build_reel(system_name: str, files: list[Path]) -> None:
    ffmpeg_bin = resolve_ffmpeg()
    concat_path = DEMO_OUTPUT_DIR / system_name / "_concat.txt"
    reel_path = DEMO_OUTPUT_DIR / system_name / f"{system_name}_demo_reel.mp3"
    concat_path.write_text("".join(f"file '{path}'\n" for path in files), encoding="utf-8")
    try:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-c:a",
                "libmp3lame",
                "-b:a",
                "192k",
                str(reel_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"write {reel_path.relative_to(ROOT)}")
    finally:
        concat_path.unlink(missing_ok=True)


def main() -> None:
    load_dotenv()
    args = parse_args()
    demo = load_demo_sentences()
    systems = build_systems()

    for system_name in args.systems:
        synthesize = systems[system_name]
        generated_files: list[Path] = []
        print(f"\n== {system_name} ==")
        for category, payload in demo.items():
            for item in payload["items"]:
                destination = DEMO_OUTPUT_DIR / system_name / category / f"{item['id']}.mp3"
                generated_files.append(destination)
                if destination.exists() and not args.overwrite:
                    print(f"skip {destination.relative_to(ROOT)}")
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                print(f"write {destination.relative_to(ROOT)}")
                synthesize(item["text"], destination)
        if not args.skip_reels:
            build_reel(system_name, generated_files)


if __name__ == "__main__":
    main()
