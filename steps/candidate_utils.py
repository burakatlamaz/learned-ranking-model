import re


def split_predictions(text: str) -> list[str]:
    return [part.strip() for part in text.split("|")]


def use_candidate_generation(column_name: str) -> bool:
    parts = [part for part in re.split(r"[_\W]+", column_name.lower()) if part]
    if not parts:
        return False

    compact_len = len("".join(parts))
    short_parts = sum(len(part) <= 2 for part in parts)

    return compact_len <= 4 or short_parts >= max(1, len(parts) - 1)


def _normalize_key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _clean_candidate(candidate: str, abbreviation: str) -> str | None:
    candidate = candidate.strip().strip("\"'`")
    candidate = re.sub(r"\s+", " ", candidate)
    if not candidate:
        return None
    if candidate.lower() in {"none", "n/a", "unknown", "unsure"}:
        return None
    if _normalize_key(candidate) == _normalize_key(abbreviation):
        return None
    if len(candidate) < 2:
        return None
    return candidate


def parse_candidate_response(response_text: str, expected_abbreviations: list[str]) -> dict[str, list[str]]:
    parsed: dict[str, list[str]] = {}
    if not response_text or not expected_abbreviations:
        return parsed

    segments = [
        segment.strip()
        for segment in re.split(r"\s*\|\s*|\n+", response_text)
        if segment.strip()
    ]
    expected_by_key = {_normalize_key(abbr): abbr for abbr in expected_abbreviations}

    for segment in segments:
        if "->" not in segment:
            continue

        abbreviation_part, candidate_part = segment.split("->", 1)
        abbreviation = expected_by_key.get(_normalize_key(abbreviation_part))
        if abbreviation is None:
            continue

        cleaned_candidates: list[str] = []
        seen_candidates: set[str] = set()
        for raw_candidate in candidate_part.split(";"):
            candidate = _clean_candidate(raw_candidate, abbreviation)
            if candidate is None:
                continue

            candidate_key = _normalize_key(candidate)
            if candidate_key in seen_candidates:
                continue

            seen_candidates.add(candidate_key)
            cleaned_candidates.append(candidate)
            if len(cleaned_candidates) == 2:
                break

        if cleaned_candidates:
            parsed[abbreviation] = cleaned_candidates

    return parsed


def format_candidate_options(candidate_map: dict[str, list[str]], expected_abbreviations: list[str]) -> str:
    lines = []
    for abbreviation in expected_abbreviations:
        candidates = candidate_map.get(abbreviation)
        if not candidates:
            continue
        lines.append(f"{abbreviation} -> {' ; '.join(candidates)}")
    return "\n".join(lines)
