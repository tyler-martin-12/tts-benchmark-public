from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from num2words import num2words


ROOT = Path(__file__).resolve().parent
TRANSCRIPTS_PATH = ROOT / "transcripts.json"
PHONES_PATH = ROOT / "phones.json"
SENTENCES_PATH = ROOT / "sentences.json"
SCORES_PATH = ROOT / "auto_scores.json"
SCORES_MD_PATH = ROOT / "auto_scores.md"
RESULTS_DIR = ROOT / "results"
WER_RESULTS_PATH = RESULTS_DIR / "wer_results.json"
PHONEME_RESULTS_PATH = RESULTS_DIR / "phoneme_results.json"
MANUAL_RESULTS_PATH = RESULTS_DIR / "manual_results.json"
METHODOLOGY_SUMMARY_PATH = RESULTS_DIR / "methodology_summary.md"

TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
NUMBER_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?(?:m|bn|b|k)?\b", re.IGNORECASE)
IPA_RE = re.compile(r"/([^/]+)/")
NUMERIC_TARGET_RE = re.compile(r"^\$?\d+(?:\.\d+)?[a-z]+\d*$", re.IGNORECASE)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "in", "is", "it", "its",
    "of", "on", "or", "that", "the", "their", "to", "was", "with",
}

KEYWORDS = {
    "banxico", "basis", "bps", "bundesbank", "djibouti", "ebitda", "forint", "javier",
    "kiev", "kyiv", "leicester", "limjaroenrat", "meloni", "milei", "norges", "pboc",
    "peso", "pesos", "qe", "qatar", "repo", "riksbank", "scholz", "seoul", "suk-yeol",
    "won", "worcestershire", "yoon", "zloty",
}

IPA_NORMALIZATION = {
    "ˈ": "",
    "ˌ": "",
    "ː": "",
    " ": "",
    "ɹ": "r",
    "ɻ": "r",
    "ɾ": "r",
    "ə": "ə",
    "ɚ": "ər",
    "ɝ": "ər",
    "ɐ": "a",
    "ʊ": "u",
}

ARPA_TO_IPA = {
    "AA": "a",
    "AE": "æ",
    "AH": "ə",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "EH": "ɛ",
    "ER": "ər",
    "EY": "eɪ",
    "F": "f",
    "G": "g",
    "HH": "h",
    "IH": "ɪ",
    "IY": "i",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "P": "p",
    "R": "r",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "UH": "ʊ",
    "UW": "u",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score transcripts with tier-aware heuristics.")
    parser.add_argument("--transcripts", default=str(TRANSCRIPTS_PATH), help="Path to transcripts.json")
    parser.add_argument("--phones", default=str(PHONES_PATH), help="Path to phones.json from recognize_phones.py")
    return parser.parse_args()


def load_json(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_sentence_index(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    corpus = json.loads(path.read_text(encoding="utf-8"))
    index: dict[str, dict] = {}
    for category, payload in corpus.items():
        for item in payload.get("items", []):
            index[item["id"]] = {
                "category": category,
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


def merge_metadata(record: dict, metadata: dict | None) -> dict:
    if not metadata:
        return record
    merged = dict(metadata)
    merged.update(record)
    if "acceptable_pronunciations" not in merged:
        merged["acceptable_pronunciations"] = metadata.get("acceptable_pronunciations", [])
    return merged


def expand_number_token(match: re.Match[str]) -> str:
    token = match.group(0).lower().replace(",", "")
    multiplier = ""
    if token.endswith("bn"):
        token = token[:-2]
        multiplier = " billion"
    elif token.endswith("m"):
        token = token[:-1]
        multiplier = " million"
    elif token.endswith("b"):
        token = token[:-1]
        multiplier = " billion"
    elif token.endswith("k"):
        token = token[:-1]
        multiplier = " thousand"

    try:
        if "." in token:
            whole, frac = token.split(".", 1)
            words = num2words(int(whole))
            frac_words = " ".join(num2words(int(digit)) for digit in frac)
            return f"{words} point {frac_words}{multiplier}"
        return f"{num2words(int(token))}{multiplier}"
    except ValueError:
        return match.group(0)


def normalize_text(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = NUMBER_RE.sub(expand_number_token, text)
    text = text.replace("mr ", "mister ")
    text = text.replace("ms ", "miz ")
    text = text.replace("qe", "q e")
    text = text.replace("pboc", "p b o c")
    text = text.replace("bps", "b p s")
    text = text.replace("ebitda", "e bitda")
    return TOKEN_RE.findall(text)


def word_error_rate(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int, float]:
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)

    i, j = len(reference), len(hypothesis)
    substitutions = deletions = insertions = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == hypothesis[j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    total = max(len(reference), 1)
    wer = (substitutions + deletions + insertions) / total
    return substitutions, deletions, insertions, wer


def extract_critical_terms(source_tokens: list[str]) -> list[str]:
    counts = Counter(source_tokens)
    return sorted(token for token in counts if token in KEYWORDS and token not in STOPWORDS)


def missing_terms(terms: list[str], hypothesis_tokens: list[str]) -> list[str]:
    hypothesis = Counter(hypothesis_tokens)
    return [term for term in terms if hypothesis[term] == 0]


def mismatch_examples(reference: list[str], hypothesis: list[str], limit: int = 6) -> list[str]:
    matcher = SequenceMatcher(a=reference, b=hypothesis)
    examples: list[str] = []
    for opcode, a0, a1, b0, b1 in matcher.get_opcodes():
        if opcode == "equal":
            continue
        ref = " ".join(reference[a0:a1]) or "∅"
        hyp = " ".join(hypothesis[b0:b1]) or "∅"
        examples.append(f"{opcode}: '{ref}' -> '{hyp}'")
        if len(examples) >= limit:
            break
    return examples


def normalize_ipa(text: str) -> str:
    value = text.strip()
    for old, new in IPA_NORMALIZATION.items():
        value = value.replace(old, new)
    return value


def arpa_to_ipaish(text: str) -> str:
    converted: list[str] = []
    for token in text.split():
        token = re.sub(r"\d", "", token).upper()
        converted.append(ARPA_TO_IPA.get(token, token.lower()))
    return normalize_ipa("".join(converted))


def extract_ipa_candidates(text: str) -> list[str]:
    candidates = [normalize_ipa(match.group(1)) for match in IPA_RE.finditer(text)]
    return [candidate for candidate in candidates if candidate]


def accepted_ipa_candidates(record: dict) -> list[str]:
    values: list[str] = []
    values.extend(extract_ipa_candidates(record.get("expected_ipa", "")))
    for variant in record.get("acceptable_pronunciations", []) or []:
        values.extend(extract_ipa_candidates(variant))

    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and value not in seen:
            deduped.append(value)
            seen.add(value)
    return deduped


def focus_ipa_candidates(record: dict, candidates: list[str]) -> list[str]:
    target_word = (record.get("target_word") or "").strip()
    if not target_word:
        return candidates

    focused: list[str] = []

    if NUMERIC_TARGET_RE.match(target_word):
        for candidate in candidates:
            parts = [part for part in re.split(r"\s+", record.get("expected_ipa", "").replace("/", " ")) if part]
            if parts:
                focused.append(normalize_ipa(parts[-1]))
        return [candidate for candidate in focused if candidate] or candidates

    if target_word.lower() in {"h1", "h2"} and len(candidates) > 1:
        return [candidates[0] if target_word.lower() == "h1" else candidates[-1]]

    return candidates


def char_edit_distance(a: str, b: str) -> int:
    rows = len(a) + 1
    cols = len(b) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[-1][-1]


def best_phone_window(expected: str, observed: str) -> tuple[str, float]:
    if not expected or not observed:
        return "", 1.0
    min_len = max(1, int(len(expected) * 0.5))
    max_len = min(len(observed), max(min_len, int(len(expected) * 1.75)))
    best_window = observed[:max_len]
    best_distance = 1.0
    for start in range(len(observed)):
        for end in range(start + min_len, min(len(observed), start + max_len) + 1):
            window = observed[start:end]
            dist = char_edit_distance(expected, window) / max(len(expected), 1)
            if dist < best_distance:
                best_distance = dist
                best_window = window
    return best_window, best_distance


def score_wer_like(record: dict) -> dict:
    source_tokens = normalize_text(record["source_text"])
    transcript_tokens = normalize_text(record["transcript_text"])
    substitutions, deletions, insertions, wer = word_error_rate(source_tokens, transcript_tokens)
    critical_terms = extract_critical_terms(source_tokens)
    missing = missing_terms(critical_terms, transcript_tokens)
    score = max(0.0, 100.0 - (wer * 100.0) - (len(missing) * 12.5))
    if record["transcript_text"].strip() == "":
        score = 0.0
    return {
        **record,
        "normalized_source": " ".join(source_tokens),
        "normalized_transcript": " ".join(transcript_tokens),
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "word_error_rate": round(wer, 4),
        "critical_terms": critical_terms,
        "missing_critical_terms": missing,
        "auto_score": round(score, 1),
        "mismatch_examples": mismatch_examples(source_tokens, transcript_tokens),
        "score_method": "wer",
    }


def score_manual(record: dict) -> dict:
    base = score_wer_like(record)
    return {
        **base,
        "auto_score": round(min(base["auto_score"], 85.0), 1),
        "score_method": "manual_triage",
        "manual_review_required": True,
    }


def score_phoneme(record: dict, phone_record: dict | None) -> dict:
    base = score_wer_like(record)
    backend = (phone_record or {}).get("backend", "")
    if backend == "mfa":
        observed_phones = arpa_to_ipaish((phone_record or {}).get("target_phones_text", ""))
        fallback_observed = arpa_to_ipaish((phone_record or {}).get("phones_text", ""))
    else:
        observed_phones = normalize_ipa((phone_record or {}).get("phones_text", ""))
        fallback_observed = observed_phones
    expected_candidates = accepted_ipa_candidates(record)
    focused_candidates = focus_ipa_candidates(record, expected_candidates)

    best_expected = ""
    best_window = ""
    best_distance = 1.0
    for candidate in focused_candidates:
        window, distance = best_phone_window(candidate, observed_phones)
        if distance < best_distance:
            best_expected = candidate
            best_window = window
            best_distance = distance

    phoneme_score = max(0.0, 100.0 - (best_distance * 100.0))
    combined_score = round((phoneme_score * 0.85) + (base["auto_score"] * 0.15), 1) if backend == "mfa" else round((phoneme_score * 0.7) + (base["auto_score"] * 0.3), 1)
    if not phone_record:
        combined_score = round(base["auto_score"] * 0.5, 1)

    return {
        **base,
        "score_method": "mfa_alignment" if backend == "mfa" else "phoneme_proxy",
        "phone_backend": backend or "missing",
        "phones_text": (phone_record or {}).get("phones_text", ""),
        "target_phones_text": (phone_record or {}).get("target_phones_text", ""),
        "matched_target_word": (phone_record or {}).get("matched_target_word", ""),
        "target_start": (phone_record or {}).get("target_start"),
        "target_end": (phone_record or {}).get("target_end"),
        "alignment_error": (phone_record or {}).get("alignment_error", ""),
        "expected_ipa_candidates": expected_candidates,
        "acceptable_pronunciations": record.get("acceptable_pronunciations", []),
        "focused_ipa_candidates": focused_candidates,
        "matched_expected_ipa": best_expected,
        "matched_phone_window": best_window,
        "phoneme_distance": round(best_distance, 4),
        "phoneme_score": round(phoneme_score, 1),
        "auto_score": combined_score,
        "observed_phone_source": observed_phones or fallback_observed,
    }


def apply_confidence_adjustment(record: dict) -> dict:
    confidence = record.get("auto_confidence", "normal")
    note = record.get("auto_note", "")
    if confidence == "low":
        record["manual_review_required"] = True
        record["score_method"] = f"{record.get('score_method', 'auto')}+low_confidence"
        record["auto_note"] = note
    return record


def write_markdown(records: list[dict]) -> None:
    grouped: dict[str, list[dict]] = {}
    for record in sorted(records, key=lambda item: (item["category"], item["id"], item["system"])):
        grouped.setdefault(record["category"], []).append(record)

    phoneme_backends = sorted({r.get("phone_backend") for r in records if r.get("score_method") in {"phoneme_proxy", "mfa_alignment"} and r.get("phone_backend")})
    if phoneme_backends:
        phoneme_note = ", ".join(phoneme_backends)
    else:
        phoneme_note = "phoneme backend"

    lines = [
        "# Automatic Scores\n",
        "\n",
        f"Tier-aware scores using OpenAI back-transcription for `wer` and `manual`, plus `{phoneme_note}` for `phoneme`.\n",
        "\n",
    ]
    for category, items in grouped.items():
        lines.append(f"## {category.replace('_', ' ').title()}\n\n")
        lines.append("| ID | System | Tier | Score | Method | WER | Phoneme distance | Missing critical terms |\n")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for item in items:
            missing = ", ".join(item.get("missing_critical_terms", [])) or "-"
            phoneme_distance = item.get("phoneme_distance", "-")
            lines.append(
                f"| `{item['id']}` | {item['system']} | {item.get('eval_tier', '-')} | {item['auto_score']} | {item.get('score_method', '-')} | {item.get('word_error_rate', '-')} | {phoneme_distance} | {missing} |\n"
            )
        lines.append("\n")
    SCORES_MD_PATH.write_text("".join(lines), encoding="utf-8")


def write_tier_results(records: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    wer_records = sorted(records, key=lambda item: (item["category"], item["id"], item["system"]))
    phoneme_records = [item for item in wer_records if item.get("eval_tier") == "phoneme"]
    manual_records = [item for item in wer_records if item.get("eval_tier") == "manual"]

    WER_RESULTS_PATH.write_text(json.dumps(wer_records, indent=2), encoding="utf-8")
    PHONEME_RESULTS_PATH.write_text(json.dumps(phoneme_records, indent=2), encoding="utf-8")
    MANUAL_RESULTS_PATH.write_text(json.dumps(manual_records, indent=2), encoding="utf-8")

    lines = [
        "# Methodology Summary\n",
        "\n",
        "Outputs grouped to match the blog methodology: WER, phoneme, and manual tiers.\n",
        "\n",
    ]
    for tier in ["wer", "phoneme", "manual"]:
        tier_records = [item for item in records if item.get("eval_tier") == tier]
        if not tier_records:
            continue
        lines.append(f"## {tier.upper()}\n\n")
        for system in sorted({item["system"] for item in tier_records}):
            subset = [item for item in tier_records if item["system"] == system]
            avg = round(sum(item["auto_score"] for item in subset) / len(subset), 2)
            lines.append(f"- {system}: {len(subset)} items, average auto score {avg}\n")
        lines.append("\n")

    METHODOLOGY_SUMMARY_PATH.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    transcripts = load_json(Path(args.transcripts))
    phones = load_json(Path(args.phones))
    sentence_index = load_sentence_index(SENTENCES_PATH)
    phone_index = {(record["id"], record["system"]): record for record in phones}

    scored: list[dict] = []
    for record in transcripts:
        record = merge_metadata(record, sentence_index.get(record["id"]))
        tier = record.get("eval_tier", "wer")
        if tier == "phoneme":
            scored.append(apply_confidence_adjustment(score_phoneme(record, phone_index.get((record["id"], record["system"])))) )
        elif tier == "manual":
            scored.append(apply_confidence_adjustment(score_manual(record)))
        else:
            scored.append(apply_confidence_adjustment(score_wer_like(record)))

    SCORES_PATH.write_text(json.dumps(scored, indent=2), encoding="utf-8")
    write_markdown(scored)
    write_tier_results(scored)
    print(f"wrote {SCORES_PATH.name}")
    print(f"wrote {SCORES_MD_PATH.name}")


if __name__ == "__main__":
    main()
