"""Context-aware baseline gloss-to-sentence interpreter & 4-mode language router.

Linguistic safeguards (Addendum Sections 7 & 17):
- ISL is an independent natural language; do NOT assume word-for-word alignment.
- Preserves original recognized gloss labels alongside every provisional sentence.
- Never invents meaning for unknown/unsupported glosses — flags them explicitly.
- Supports all four communication modes: ta->ta, ta->en, en->ta, en->en.
- Rule-based baseline only; mappings require validation by ISL-fluent reviewers.
"""

from __future__ import annotations

from typing import Any

from app.models.session_repository import InvalidSessionInputError, validate_language

# Baseline phrase mappings aligned with our currently trained INCLUDE Greetings vocabulary.
# Marked provisional until reviewed by an ISL-fluent linguistic reviewer.
SUPPORTED_GLOSS_PHRASES: dict[str, dict[str, str]] = {
    "HELLO": {"en": "Hello.", "ta": "வணக்கம்."},
    "HOW_ARE_YOU": {"en": "How are you?", "ta": "நீங்கள் எப்படி இருக்கிறீர்கள்?"},
    "ALRIGHT": {"en": "I am alright.", "ta": "நான் நலமாக இருக்கிறேன்."},
    "GOOD_MORNING": {"en": "Good morning.", "ta": "காலை வணக்கம்."},
    "GOOD_AFTERNOON": {"en": "Good afternoon.", "ta": "மதிய வணக்கம்."},
    "GOOD_EVENING": {"en": "Good evening.", "ta": "மாலை வணக்கம்."},
    "GOOD_NIGHT": {"en": "Good night.", "ta": "இரவு வணக்கம்."},
    "THANK_YOU": {"en": "Thank you.", "ta": "நன்றி."},
    "PLEASED": {"en": "Pleased to meet you.", "ta": "உங்களைச் சந்தித்ததில் மகிழ்ச்சி."},
}

# Small constrained multi-gloss combination rules (preserve original labels & require confirmation)
MULTI_GLOSS_RULES: dict[tuple[str, ...], dict[str, str]] = {
    ("HELLO", "HOW_ARE_YOU"): {
        "en": "Hello, how are you?",
        "ta": "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?",
    },
    ("THANK_YOU", "GOOD_NIGHT"): {
        "en": "Thank you, good night.",
        "ta": "நன்றி, இரவு வணக்கம்.",
    },
    ("ALRIGHT", "THANK_YOU"): {
        "en": "I am alright, thank you.",
        "ta": "நான் நலமாக இருக்கிறேன், நன்றி.",
    },
}


def resolve_translation_mode(source_language: str, target_language: str) -> dict[str, Any]:
    """Validate and classify one of Kaiora's 4 communication modes."""
    src = validate_language(source_language)
    tgt = validate_language(target_language)
    return {
        "source_language": src,
        "target_language": tgt,
        "mode": f"{src}->{tgt}",
        "requires_translation": src != tgt,
    }


def interpret_gloss_sequence(
    glosses: list[str],
    target_language: str = "en",
) -> dict[str, Any]:
    """Convert recognized ISL gloss labels into a provisional sentence without losing provenance."""
    lang = validate_language(target_language)
    if not isinstance(glosses, list) or not glosses:
        raise InvalidSessionInputError("glosses must be a non-empty list of sign labels.")

    normalized_glosses: list[str] = []
    for item in glosses:
        if not isinstance(item, str) or not item.strip():
            raise InvalidSessionInputError("Each gloss label must be a non-empty string.")
        normalized_glosses.append(item.strip().upper().replace(" ", "_"))

    # Collapse immediate consecutive duplicate labels (defensive safety guard)
    deduped: list[str] = []
    for g in normalized_glosses:
        if not deduped or deduped[-1] != g:
            deduped.append(g)

    key = tuple(deduped)
    if key in MULTI_GLOSS_RULES:
        return {
            "original_glosses": normalized_glosses,
            "deduped_glosses": deduped,
            "target_language": lang,
            "provisional_text": MULTI_GLOSS_RULES[key][lang],
            "interpretation_method": "rule_baseline_multi_gloss",
            "has_unsupported_gloss": False,
            "unsupported_glosses": [],
            "requires_confirmation": True,
            "validated_by_isl_reviewer": False,
        }

    parts: list[str] = []
    unsupported: list[str] = []
    for g in deduped:
        entry = SUPPORTED_GLOSS_PHRASES.get(g)
        if entry is not None:
            parts.append(entry[lang])
        else:
            # Never fabricate meaning for unsupported glosses; keep raw label clearly marked.
            unsupported.append(g)
            parts.append(f"[{g}]")

    return {
        "original_glosses": normalized_glosses,
        "deduped_glosses": deduped,
        "target_language": lang,
        "provisional_text": " ".join(parts),
        "interpretation_method": "rule_baseline",
        "has_unsupported_gloss": bool(unsupported),
        "unsupported_glosses": unsupported,
        "requires_confirmation": True,
        "validated_by_isl_reviewer": False,
    }
