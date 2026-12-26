"""Unit tests for Phase 4 Task 4.1: baseline gloss interpretation & 4-mode routing."""

from __future__ import annotations

import pytest

from app.models.session_repository import InvalidSessionInputError
from app.services.interpretation import (
    SUPPORTED_GLOSS_PHRASES,
    interpret_gloss_sequence,
    resolve_translation_mode,
)


@pytest.mark.parametrize("gloss", sorted(SUPPORTED_GLOSS_PHRASES.keys()))
@pytest.mark.parametrize("lang", ["en", "ta"])
def test_all_trained_greetings_glosses_interpret_cleanly(gloss, lang):
    result = interpret_gloss_sequence([gloss], target_language=lang)
    assert result["original_glosses"] == [gloss]
    assert result["target_language"] == lang
    assert result["has_unsupported_gloss"] is False
    assert result["requires_confirmation"] is True
    assert result["validated_by_isl_reviewer"] is False
    assert result["provisional_text"] == SUPPORTED_GLOSS_PHRASES[gloss][lang]


def test_multi_gloss_rule_and_consecutive_dedup():
    res = interpret_gloss_sequence(["hello", "HELLO", "how are you"], target_language="ta")
    assert res["original_glosses"] == ["HELLO", "HELLO", "HOW_ARE_YOU"]
    assert res["deduped_glosses"] == ["HELLO", "HOW_ARE_YOU"]
    assert res["interpretation_method"] == "rule_baseline_multi_gloss"
    assert "வணக்கம்" in res["provisional_text"]


def test_unsupported_gloss_is_flagged_never_fabricated():
    res = interpret_gloss_sequence(["HELLO", "HOSPITAL"], target_language="en")
    assert res["has_unsupported_gloss"] is True
    assert res["unsupported_glosses"] == ["HOSPITAL"]
    assert "[HOSPITAL]" in res["provisional_text"]


def test_empty_gloss_list_rejected():
    with pytest.raises(InvalidSessionInputError):
        interpret_gloss_sequence([], target_language="en")


@pytest.mark.parametrize(
    ("src", "tgt", "needs_tx"),
    [
        ("en", "en", False),
        ("ta", "ta", False),
        ("en", "ta", True),
        ("ta", "en", True),
    ],
)
def test_all_four_translation_modes(src, tgt, needs_tx):
    info = resolve_translation_mode(src, tgt)
    assert info["mode"] == f"{src}->{tgt}"
    assert info["requires_translation"] is needs_tx


def test_invalid_language_mode_rejected():
    with pytest.raises(InvalidSessionInputError):
        resolve_translation_mode("en", "hi")
