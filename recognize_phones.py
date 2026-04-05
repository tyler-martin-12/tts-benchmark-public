from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import allosaurus
from allosaurus.app import read_recognizer


ROOT = Path(__file__).resolve().parent
TRANSCRIPTS_PATH = ROOT / "transcripts.json"
PHONE_DIR = ROOT / "phones"
PHONE_INDEX_PATH = ROOT / "phones.json"
MODEL_URL = "https://github.com/xinjli/allosaurus/releases/download/v1.0/latest.tar.gz"
MFA_MODEL_NAME = "english_us_arpa"
MFA_BASE_DIR = Path.home() / "Documents" / "MFA" / "pretrained_models"
MFA_DICTIONARY_PATH = MFA_BASE_DIR / "dictionary" / f"{MFA_MODEL_NAME}.dict"
MFA_ACOUSTIC_PATH = MFA_BASE_DIR / "acoustic" / f"{MFA_MODEL_NAME}.zip"
FALLBACK_FFMPEG_PATHS = [
    "/opt/homebrew/bin/ffmpeg",
    "/usr/local/bin/ffmpeg",
]
MFA_EXTRA_DICTIONARY_LINES = [
    "300km TH R IY1 HH AH1 N D R AH0 D K IH1 L AH0 M IY2 T ER0 Z",
    "400m F AO1 R HH AH1 N D R AH0 D M IY1 T ER0 Z",
    "45m F AO1 R T IY0 F AY1 V M IH1 N AH0 T S",
    "300m TH R IY1 HH AH1 N D R AH0 D M IH1 L Y AH0 N",
    "forint F AO1 R IH0 N T",
    "baht B AA1 T",
    "qatar K AH0 T AA1 R",
    "Qatar K AH0 T AA1 R",
    "kyiv K IY1 V",
    "Kyiv K IY1 V",
    "djibouti JH IH0 B UW1 T IY0",
    "Djibouti JH IH0 B UW1 T IY0",
    "riksbank R IH1 K S B AE2 NG K",
    "Riksbank R IH1 K S B AE2 NG K",
    "schumpeter SH UH1 M P IH0 T ER0",
    "Schumpeter SH UH1 M P IH0 T ER0",
    "nasa N AE1 S AH0",
    "NASA N AE1 S AH0",
    "opec OW1 P EH2 K",
    "OPEC OW1 P EH2 K",
    "asean AA1 S IY0 AE2 N",
    "ASEAN AA1 S IY0 AE2 N",
    "h1 EY1 CH W AH1 N",
    "h2 EY1 CH T UW1",
    "H1 EY1 CH W AH1 N",
    "H2 EY1 CH T UW1",
]
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run phone recognition on phoneme-tier audio.")
    parser.add_argument(
        "--transcripts",
        default=str(TRANSCRIPTS_PATH),
        help="Path to transcripts.json",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate phone outputs even if cached JSON already exists.",
    )
    parser.add_argument(
        "--backend",
        choices=["allosaurus", "mfa"],
        default=os.getenv("PHONE_RECOGNIZER_BACKEND", "allosaurus"),
        help="Phone backend. `mfa` is reserved for environments where Montreal Forced Aligner is fully installed.",
    )
    return parser.parse_args()


def load_transcripts(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_model() -> None:
    pretrained_dir = Path(allosaurus.__file__).resolve().parent / "pretrained"
    model_dir = pretrained_dir / "uni2005"
    if model_dir.exists():
        return
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    tar_path = Path(tempfile.gettempdir()) / "allosaurus_latest.tar.gz"
    subprocess.run(["curl", "-L", MODEL_URL, "-o", str(tar_path)], check=True)
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(pretrained_dir)], check=True)


def resolve_ffmpeg() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        return ffmpeg_bin
    for candidate in FALLBACK_FFMPEG_PATHS:
        if Path(candidate).exists():
            return candidate
    raise SystemExit("Could not find ffmpeg. Install it or put it on PATH.")


def to_wav(audio_path: Path) -> Path:
    temp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    temp_path = Path(temp.name)
    temp.close()
    subprocess.run(
        [
            resolve_ffmpeg(),
            "-y",
            "-i",
            str(audio_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            str(temp_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return temp_path


def recognize_audio(recognizer, audio_path: Path) -> str:
    wav_path = to_wav(audio_path)
    try:
        return recognizer.recognize(str(wav_path)).strip()
    finally:
        wav_path.unlink(missing_ok=True)


def resolve_mfa_python() -> list[str]:
    configured = os.getenv("MFA_PYTHON_BIN", "").strip()
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend(
        [
            Path.home() / "miniforge3" / "envs" / "mfa-aligner" / "bin" / "python",
            Path.home() / "mambaforge" / "envs" / "mfa-aligner" / "bin" / "python",
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return [str(candidate)]

    mfa_bin = shutil.which("mfa")
    if mfa_bin:
        return [mfa_bin]

    mamba_bin = shutil.which("mamba") or str(Path.home() / "miniforge3" / "bin" / "mamba")
    if Path(mamba_bin).exists():
        return [mamba_bin, "run", "-n", "mfa-aligner", "python"]

    conda_bin = shutil.which("conda") or str(Path.home() / "miniforge3" / "bin" / "conda")
    if Path(conda_bin).exists():
        return [conda_bin, "run", "-n", "mfa-aligner", "python"]

    return []


def ensure_mfa_available() -> list[str]:
    base_cmd = resolve_mfa_python()
    if not base_cmd:
        raise SystemExit(
            "MFA backend requested, but no MFA Python entrypoint was found. "
            "Set MFA_PYTHON_BIN or install the `mfa-aligner` conda environment. "
            "Use `--backend allosaurus` to keep the existing fallback."
        )

    if len(base_cmd) == 1 and base_cmd[0].endswith("/mfa"):
        result = subprocess.run(
            [*base_cmd, "--help"],
            capture_output=True,
            text=True,
        )
    else:
        result = subprocess.run(
            [*base_cmd, "-m", "montreal_forced_aligner", "version"],
            capture_output=True,
            text=True,
        )

    if result.returncode != 0:
        raise SystemExit(
            "MFA backend requested, but the MFA environment is still not usable. "
            f"Command: {' '.join(base_cmd)} "
            "Failure: "
            f"{result.stderr.strip() or result.stdout.strip()} "
            "Use `--backend allosaurus` while keeping the MFA env available for later alignment work."
        )
    return base_cmd


def mfa_env(base_cmd: list[str]) -> dict[str, str]:
    env = os.environ.copy()
    if len(base_cmd) == 1 and base_cmd[0].endswith("/python"):
        mfa_bin = str(Path(base_cmd[0]).resolve().parent)
        env["PATH"] = f"{mfa_bin}:{env.get('PATH', '')}"
    return env


def ensure_mfa_models() -> None:
    if MFA_DICTIONARY_PATH.exists() and MFA_ACOUSTIC_PATH.exists():
        return
    raise SystemExit(
        "MFA backend requested, but the english_us_arpa models are missing. "
        "Run:\n"
        "  ~/miniforge3/envs/mfa-aligner/bin/python -m montreal_forced_aligner model download dictionary english_us_arpa\n"
        "  ~/miniforge3/envs/mfa-aligner/bin/python -m montreal_forced_aligner model download acoustic english_us_arpa"
    )


def build_custom_mfa_dictionary(temp_dir: Path) -> Path:
    custom_path = temp_dir / f"{MFA_MODEL_NAME}_custom.dict"
    shutil.copy(MFA_DICTIONARY_PATH, custom_path)
    with custom_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
        for line in MFA_EXTRA_DICTIONARY_LINES:
            handle.write(f"{line}\n")
    return custom_path


def normalize_alignment_word(text: str) -> str:
    value = text.strip().lower()
    if value in {"<eps>", "<unk>", "spn", "sil"}:
        return value
    if value.endswith("'s"):
        value = value[:-2]
    return "".join(ch for ch in value if ch.isalnum())


def find_target_interval(word_entries: list[list], target_word: str) -> tuple[float, float, str] | None:
    target = normalize_alignment_word(target_word)
    for start, end, label in word_entries:
        normalized = normalize_alignment_word(label)
        if normalized == target:
            return float(start), float(end), str(label)
        if normalized.startswith(target) and target:
            return float(start), float(end), str(label)
    return None


def phones_for_interval(phone_entries: list[list], start_time: float, end_time: float) -> list[str]:
    phones: list[str] = []
    for start, end, label in phone_entries:
        start = float(start)
        end = float(end)
        if end <= start_time or start >= end_time:
            continue
        label = str(label)
        if label.lower() in {"sil", "spn"}:
            continue
        phones.append(label)
    return phones


def flatten_phone_entries(phone_entries: list[list]) -> list[str]:
    phones: list[str] = []
    for _, _, label in phone_entries:
        label = str(label)
        if label.lower() in {"sil", "spn"}:
            continue
        phones.append(label)
    return phones


def recognize_with_mfa(
    base_cmd: list[str],
    env: dict[str, str],
    dictionary_path: Path,
    audio_path: Path,
    source_text: str,
    target_word: str,
    temp_dir: Path,
) -> dict:
    wav_path = temp_dir / "input.wav"
    output_path = temp_dir / "aligned.json"
    subprocess.run(
        [
            resolve_ffmpeg(),
            "-y",
            "-i",
            str(audio_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            str(wav_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    text_path = temp_dir / "input.lab"
    text_path.write_text(f"{source_text.strip()}\n", encoding="utf-8")
    cmd = [
        *base_cmd,
        "-m",
        "montreal_forced_aligner",
        "align_one",
        str(wav_path),
        str(text_path),
        str(dictionary_path),
        MFA_MODEL_NAME,
        str(output_path),
        "--output_format",
        "json",
        "--single_speaker",
        "--clean",
        "--final_clean",
        "--quiet",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if result.returncode != 0:
        return {
            "backend": "mfa",
            "alignment_error": result.stderr.strip() or result.stdout.strip() or "Unknown MFA error",
            "phones_text": "",
            "target_phones_text": "",
            "matched_target_word": "",
        }

    aligned = json.loads(output_path.read_text(encoding="utf-8"))
    word_entries = aligned.get("tiers", {}).get("words", {}).get("entries", [])
    phone_entries = aligned.get("tiers", {}).get("phones", {}).get("entries", [])
    target_interval = find_target_interval(word_entries, target_word)
    target_phones = []
    matched_word = ""
    start_time = end_time = None
    if target_interval:
        start_time, end_time, matched_word = target_interval
        target_phones = phones_for_interval(phone_entries, start_time, end_time)

    return {
        "backend": "mfa",
        "phones_text": " ".join(flatten_phone_entries(phone_entries)),
        "target_phones_text": " ".join(target_phones),
        "matched_target_word": matched_word,
        "target_start": start_time,
        "target_end": end_time,
        "alignment_error": "",
        "mfa_word_entries": word_entries,
        "mfa_phone_entries": phone_entries,
    }


def main() -> None:
    args = parse_args()
    transcripts = load_transcripts(Path(args.transcripts))
    recognizer = None
    mfa_cmd: list[str] | None = None
    mfa_command_env: dict[str, str] | None = None
    custom_dictionary_path: Path | None = None
    mfa_temp_root = None
    if args.backend == "allosaurus":
        ensure_model()
        recognizer = read_recognizer("uni2005")
    else:
        ensure_mfa_models()
        mfa_cmd = ensure_mfa_available()
        mfa_command_env = mfa_env(mfa_cmd)
        mfa_temp_root = tempfile.TemporaryDirectory()
        custom_dictionary_path = build_custom_mfa_dictionary(Path(mfa_temp_root.name))

    all_records: list[dict] = []
    try:
        for record in transcripts:
            if record.get("eval_tier") != "phoneme":
                continue

            audio_path = ROOT / record["audio_path"]
            output_path = PHONE_DIR / record["system"] / record["category"] / f"{record['id']}.json"

            if output_path.exists() and not args.overwrite:
                print(f"skip {output_path.relative_to(ROOT)}")
                with output_path.open("r", encoding="utf-8") as handle:
                    all_records.append(json.load(handle))
                continue

            print(f"recognize {audio_path.relative_to(ROOT)}")
            out = {
                "id": record["id"],
                "system": record["system"],
                "category": record["category"],
                "audio_path": record["audio_path"],
                "backend": args.backend,
                "target_word": record.get("target_word", ""),
                "expected_ipa": record.get("expected_ipa", ""),
                "eval_tier": record.get("eval_tier", ""),
                "auto_confidence": record.get("auto_confidence", "normal"),
            }
            if args.backend == "allosaurus":
                out["phones_text"] = recognize_audio(recognizer, audio_path)
            else:
                assert mfa_cmd is not None
                assert mfa_command_env is not None
                assert custom_dictionary_path is not None
                with tempfile.TemporaryDirectory() as one_off_dir:
                    mfa_result = recognize_with_mfa(
                        mfa_cmd,
                        mfa_command_env,
                        custom_dictionary_path,
                        audio_path,
                        record.get("source_text") or record.get("text") or "",
                        record.get("target_word", ""),
                        Path(one_off_dir),
                    )
                out.update(mfa_result)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            all_records.append(out)
    finally:
        if mfa_temp_root is not None:
            mfa_temp_root.cleanup()

    PHONE_INDEX_PATH.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"wrote {PHONE_INDEX_PATH.name}")


if __name__ == "__main__":
    main()
