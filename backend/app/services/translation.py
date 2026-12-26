"""Local Tamil <-> English translation service wrapping IndicTrans2 (open-source MIT).

Design & privacy guarantees:
- Zero paid APIs or mandatory cloud inference.
- Lazy-loads IndicTrans2 (`transformers` + optional `IndicTransToolkit`) ONLY when
  invoked and only from local files by default (`local_files_only=True`).
- Never silently downloads multi-hundred-MB checkpoints during backend startup.
- Exact-phrase fast path for our 9 verified greeting phrases (`en` <-> `ta`).
- Honest degradation: if local IndicTrans2 is unavailable for arbitrary text,
  returns `translated=False` with the original text — NEVER fabricates output.

Note on model access:
  Official AI4Bharat distilled checkpoints (`ai4bharat/indictrans2-en-indic-dist-200M`
  and `ai4bharat/indictrans2-indic-en-dist-200M`) are MIT-licensed and gated on
  Hugging Face; download locally after accepting model terms to enable full
  arbitrary Tamil <-> English translation.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from app.models.session_repository import InvalidSessionInputError
from app.services.interpretation import (
    MULTI_GLOSS_RULES,
    SUPPORTED_GLOSS_PHRASES,
    resolve_translation_mode,
)

logger = logging.getLogger(__name__)

INDICTRANS_LANG_TAGS: dict[str, str] = {
    "en": "eng_Latn",
    "ta": "tam_Taml",
}

DEFAULT_MODEL_IDS: dict[str, str] = {
    "en->ta": "ai4bharat/indictrans2-en-indic-dist-200M",
    "ta->en": "ai4bharat/indictrans2-indic-en-dist-200M",
}


def _build_exact_phrase_lookup() -> dict[tuple[str, str, str], str]:
    """Build exact-match phrase pairs from our supported baseline gloss table."""
    lookup: dict[tuple[str, str, str], str] = {}
    for entry in list(SUPPORTED_GLOSS_PHRASES.values()) + list(MULTI_GLOSS_RULES.values()):
        en_text = entry["en"].strip()
        ta_text = entry["ta"].strip()
        lookup[("en", "ta", en_text.lower())] = ta_text
        lookup[("en", "ta", en_text.rstrip(".?!").lower())] = ta_text.rstrip(".?!")
        lookup[("ta", "en", ta_text)] = en_text
        lookup[("ta", "en", ta_text.rstrip(".?!"))] = en_text.rstrip(".?!")
    return lookup


_PHRASE_LOOKUP = _build_exact_phrase_lookup()


class LocalIndicTrans2Backend:
    """Lazy loader for local Hugging Face IndicTrans2 checkpoints (CPU-safe)."""

    def __init__(self, local_files_only: bool = True) -> None:
        self.local_files_only = local_files_only
        self._pipelines: dict[str, tuple[Any, Any, Any]] = {}
        self._unavailable_reason: dict[str, str] = {}

    def translate(self, text: str, source_language: str, target_language: str) -> str | None:
        """Return translated text if local model is ready, else None."""
        mode = f"{source_language}->{target_language}"
        if mode in self._unavailable_reason:
            return None

        if mode not in self._pipelines:
            try:
                import torch
                from IndicTransToolkit.processor import IndicProcessor
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                model_id = DEFAULT_MODEL_IDS[mode]
                tokenizer = AutoTokenizer.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    local_files_only=self.local_files_only,
                )
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_id,
                    trust_remote_code=True,
                    local_files_only=self.local_files_only,
                )
                model.eval()
                processor = IndicProcessor(inference=True)
                self._pipelines[mode] = (tokenizer, model, processor)
                _ = torch  # keep reference clarity
            except Exception as exc:
                self._unavailable_reason[mode] = str(exc)
                logger.info(
                    "Local IndicTrans2 (%s) unavailable; falling back honestly.", mode
                )
                return None

        import torch

        tokenizer, model, processor = self._pipelines[mode]
        src_tag = INDICTRANS_LANG_TAGS[source_language]
        tgt_tag = INDICTRANS_LANG_TAGS[target_language]
        batch = processor.preprocess_batch([text], src_lang=src_tag, tgt_lang=tgt_tag)
        inputs = tokenizer(
            batch,
            truncation=True,
            padding="longest",
            return_tensors="pt",
        )
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                use_cache=True,
                min_length=0,
                max_length=256,
                num_beams=4,
            )
        decoded = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )
        post = processor.postprocess_batch(decoded, lang=tgt_tag)
        return post[0].strip() if post else None

    def status(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for mode in ("en->ta", "ta->en"):
            if mode in self._pipelines:
                result[mode] = "loaded_local"
            elif mode in self._unavailable_reason:
                result[mode] = "unavailable"
            else:
                result[mode] = "not_loaded"
        return result


class TranslationService:
    """Routes Tamil/English translation across all 4 modes with honest fallback."""

    def __init__(
        self,
        backend_translate_fn: Callable[[str, str, str], str | None] | None = None,
    ) -> None:
        self._default_backend = LocalIndicTrans2Backend(local_files_only=True)
        self._backend_fn = backend_translate_fn or self._default_backend.translate

    def translate(
        self,
        text: str,
        source_language: str,
        target_language: str,
    ) -> dict[str, Any]:
        if not isinstance(text, str) or not text.strip():
            raise InvalidSessionInputError("text must be a non-empty string.")
        cleaned = text.strip()
        mode_info = resolve_translation_mode(source_language, target_language)
        src = mode_info["source_language"]
        tgt = mode_info["target_language"]

        if not mode_info["requires_translation"]:
            return {
                "source_text": cleaned,
                "translated_text": cleaned,
                "source_language": src,
                "target_language": tgt,
                "mode": mode_info["mode"],
                "translated": True,
                "engine": "passthrough",
                "processing_location": "local",
            }

        # Exact phrase fast path (zero RAM overhead for verified greetings)
        lookup_key = (src, tgt, cleaned.lower() if src == "en" else cleaned)
        phrase_hit = _PHRASE_LOOKUP.get(lookup_key)
        if phrase_hit is not None:
            return {
                "source_text": cleaned,
                "translated_text": phrase_hit,
                "source_language": src,
                "target_language": tgt,
                "mode": mode_info["mode"],
                "translated": True,
                "engine": "phrase_baseline",
                "processing_location": "local",
            }

        # Attempt local IndicTrans2 backend
        translated = self._backend_fn(cleaned, src, tgt)
        if translated:
            return {
                "source_text": cleaned,
                "translated_text": translated,
                "source_language": src,
                "target_language": tgt,
                "mode": mode_info["mode"],
                "translated": True,
                "engine": "indictrans2_local",
                "processing_location": "local",
            }

        # Honest degradation — never fabricate a translation
        return {
            "source_text": cleaned,
            "translated_text": cleaned,
            "source_language": src,
            "target_language": tgt,
            "mode": mode_info["mode"],
            "translated": False,
            "engine": "unavailable_local_model",
            "processing_location": "inactive",
            "note": (
                "Local IndicTrans2 model/toolkit is not installed for this text. "
                "Displaying original text without fabrication."
            ),
        }

    def get_status(self) -> dict[str, str]:
        return self._default_backend.status()
