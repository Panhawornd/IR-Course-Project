from collections.abc import Mapping

from symspellpy import SymSpell, Verbosity

from .corpus import TOKEN_PATTERN


SUSPICIOUS_WORD_MAX_FREQUENCY = 50
COMMON_ALTERNATIVE_MIN_FREQUENCY = 100
COMMON_ALTERNATIVE_FREQUENCY_RATIO = 20
FARTHER_CANDIDATE_FREQUENCY_RATIO = 1.5
MIN_PREFIX_LENGTH = 3
MIN_PREFIX_COMPLETION_FREQUENCY = 10
MAX_PREFIX_COMPLETION_EXTRA_CHARACTERS = 8


def build_spellchecker(
    term_frequencies: Mapping[str, int],
    *,
    max_edit_distance: int = 2,
    prefix_length: int = 7,
) -> SymSpell:
    """Build SymSpell's dictionary from frequencies in the scraped corpus."""
    spellchecker = SymSpell(
        max_dictionary_edit_distance=max_edit_distance,
        prefix_length=prefix_length,
    )
    for term, frequency in term_frequencies.items():
        spellchecker.create_dictionary_entry(term, int(frequency))
    return spellchecker


def _rank_candidates(query_word: str, candidates):
    """Promote a much more common two-edit completion of a long prefix."""
    closest = sorted(
        (candidate for candidate in candidates if candidate.distance == 1),
        key=lambda candidate: (-candidate.count, candidate.term),
    )
    farther = sorted(
        (candidate for candidate in candidates if candidate.distance > 1),
        key=lambda candidate: (candidate.distance, -candidate.count, candidate.term),
    )
    if not closest:
        return farther

    promoted = [
        candidate
        for candidate in farther
        if candidate.distance == 2
        and candidate.term.startswith(query_word[: max(3, len(query_word) - 2)])
        and candidate.count
        >= closest[0].count * FARTHER_CANDIDATE_FREQUENCY_RATIO
    ]
    remaining = [candidate for candidate in farther if candidate not in promoted]
    return promoted + closest + remaining


def _prefix_completions(query_word: str, known_words, limit: int):
    """Find frequent corpus words that continue an incomplete query token."""
    if len(query_word) < MIN_PREFIX_LENGTH:
        return []

    completions = [
        (term, frequency)
        for term, frequency in known_words.items()
        if term.startswith(query_word)
        and len(term) > len(query_word)
        and len(term) - len(query_word) <= MAX_PREFIX_COMPLETION_EXTRA_CHARACTERS
        and term.isalpha()
        and frequency >= MIN_PREFIX_COMPLETION_FREQUENCY
    ]
    return sorted(completions, key=lambda item: (-item[1], item[0]))[:limit]


def suggest_query(
    query: str,
    spellchecker: SymSpell,
    *,
    max_edit_distance: int = 2,
    limit: int = 6,
) -> list[dict[str, object]]:
    """Suggest corpus words for unknown terms and likely misspellings."""
    suggestions = []
    known_words = spellchecker.words

    for match in TOKEN_PATTERN.finditer(query):
        word = match.group()
        normalized = word.casefold()
        word_frequency = known_words.get(normalized)
        if (
            word_frequency is not None
            and word_frequency > SUSPICIOUS_WORD_MAX_FREQUENCY
        ):
            continue

        completions = _prefix_completions(normalized, known_words, limit)
        if completions:
            suggestions.extend(
                {
                    "query_word": word,
                    "suggestion": term,
                    "edit_distance": None,
                    "corpus_frequency": frequency,
                    "match_type": "prefix",
                }
                for term, frequency in completions
            )
            continue

        if word_frequency is not None:
            candidates = [
                candidate
                for candidate in spellchecker.lookup(
                    normalized,
                    Verbosity.ALL,
                    max_edit_distance=1,
                )
                if candidate.distance == 1
                and candidate.count >= COMMON_ALTERNATIVE_MIN_FREQUENCY
                and candidate.count
                >= word_frequency * COMMON_ALTERNATIVE_FREQUENCY_RATIO
            ]
        else:
            candidates = spellchecker.lookup(
                normalized,
                Verbosity.ALL,
                max_edit_distance=max_edit_distance,
            )

        for candidate in _rank_candidates(normalized, candidates)[:limit]:
            suggestions.append(
                {
                    "query_word": word,
                    "suggestion": candidate.term,
                    "edit_distance": candidate.distance,
                    "corpus_frequency": candidate.count,
                    "match_type": "spelling",
                }
            )

    return suggestions


def apply_accepted_corrections(
    query: str,
    accepted_corrections: Mapping[str, str],
) -> str:
    """Apply only the word replacements explicitly accepted by the user."""
    normalized_corrections = {
        original.casefold(): replacement
        for original, replacement in accepted_corrections.items()
    }

    def replace(match):
        original = match.group()
        replacement = normalized_corrections.get(original.casefold())
        if replacement is None:
            return original
        if original.isupper():
            return replacement.upper()
        if original.istitle():
            return replacement.title()
        return replacement

    return TOKEN_PATTERN.sub(replace, query)


def correct_suspicious_query(
    query: str,
    spellchecker: SymSpell,
    *,
    max_edit_distance: int = 2,
) -> tuple[str, list[dict[str, object]]]:
    """Correct likely typos while leaving punctuated names and compounds intact."""
    suggestions = suggest_query(
        query,
        spellchecker,
        max_edit_distance=max_edit_distance,
        limit=1,
    )
    accepted = {
        item["query_word"]: item["suggestion"]
        for item in suggestions
        if not any(mark in str(item["query_word"]) for mark in ("-", "'"))
    }
    corrected_query = apply_accepted_corrections(query, accepted)
    return corrected_query, suggestions
