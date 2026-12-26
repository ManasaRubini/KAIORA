"""Unit tests for Phase 4 Task 4.2: local IndicTrans2 translation service wrapper."""

from __future__ import annotations

import pytest

from app.models.session_repository import InvalidSessionInputError
from app.services.translation import TranslationService


def test_same_language_passthrough():
    svc = TranslationService(backend_translate_fn=lambda *_: None)
    en_res = svc.translate("Good morning.", "en", "en")
    assert en_res["engine"] == "passthrough"
    assert en_res["translated_text"] == "Good morning."
    assert en_res["processing_location"] == "local"

    ta_res = svc.translate("வணக்கம்.", "ta", "ta")
    assert ta_res["engine"] == "passthrough"
    assert ta_res["translated_text"] == "வணக்கம்."


def test_verified_phrase_fast_path_both_directions():
    svc = TranslationService(backend_translate_fn=lambda *_: None)
    en_to_ta = svc.translate("Hello.", "en", "ta")
    assert en_to_ta["translated"] is True
    assert en_to_ta["engine"] == "phrase_baseline"
    assert en_to_ta["translated_text"] == "வணக்கம்."

    ta_to_en = svc.translate("நன்றி.", "ta", "en")
    assert ta_to_en["translated"] is True
    assert ta_to_en["translated_text"] == "Thank you."


def test_unavailable_local_model_returns_honest_original_text():
    svc = TranslationService(backend_translate_fn=lambda *_: None)
    res = svc.translate("Please meet me near the library.", "en", "ta")
    assert res["translated"] is False
    assert res["engine"] == "unavailable_local_model"
    assert res["translated_text"] == "Please meet me near the library."
    assert res["processing_location"] == "inactive"


def test_mocked_indictrans2_backend_used_for_arbitrary_text():
    svc = TranslationService(
        backend_translate_fn=lambda txt, src, tgt: "நூலகத்திற்கு அருகில் சந்திக்கவும்."
        if src == "en" and tgt == "ta"
        else None
    )
    res = svc.translate("Please meet me near the library.", "en", "ta")
    assert res["translated"] is True
    assert res["engine"] == "indictrans2_local"
    assert res["translated_text"] == "நூலகத்திற்கு அருகில் சந்திக்கவும்."


def test_rejects_empty_text_and_unsupported_language():
    svc = TranslationService(backend_translate_fn=lambda *_: None)
    with pytest.raises(InvalidSessionInputError):
        svc.translate("   ", "en", "ta")
    with pytest.raises(InvalidSessionInputError):
        svc.translate("Hello", "en", "fr")
