"""Validated ISL signing video lookup and coverage tracker.

Safety & linguistic guarantees (Addendum Section 17):
- Serves ONLY clips marked `validation_status == "approved"` whose file actually
  exists inside `isl_assets/videos/validated/`.
- Never fabricates or substitutes signing clips for unsupported expressions.
- Prevents path traversal when resolving requested video filenames.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.models.session_repository import InvalidSessionInputError, validate_language

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "isl_assets" / "metadata" / "manifest.json"
DEFAULT_VIDEOS_DIR = PROJECT_ROOT / "isl_assets" / "videos" / "validated"

_PUNCT_RE = re.compile(r"[.?!,;:\"'()]+")


def _normalize_phrase(text: str) -> str:
    cleaned = _PUNCT_RE.sub("", text).strip().lower()
    return " ".join(cleaned.split())


def _is_safe_filename(filename: str) -> bool:
    if not filename or filename in {".", ".."}:
        return False
    if "/" in filename or "\\" in filename:
        return False
    return Path(filename).name == filename


class ISLVideoCatalog:
    """Read-only catalog over expert-reviewed ISL video metadata."""

    def __init__(
        self,
        manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
        videos_dir: Path | str = DEFAULT_VIDEOS_DIR,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.videos_dir = Path(videos_dir).resolve()

    def _load_assets(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            return []
        data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        assets = data.get("assets", [])
        return assets if isinstance(assets, list) else []

    def _file_exists_safely(self, filename: str) -> Path | None:
        if not _is_safe_filename(filename):
            return None
        candidate = (self.videos_dir / filename).resolve()
        try:
            candidate.relative_to(self.videos_dir)
        except ValueError:
            return None
        if candidate.exists() and candidate.is_file():
            return candidate
        return None

    def lookup(self, text: str, language: str = "en") -> dict[str, Any]:
        """Look up an approved, existing ISL video clip matching `text` and `language`."""
        lang = validate_language(language)
        if not isinstance(text, str) or not text.strip():
            raise InvalidSessionInputError("text must be a non-empty string.")
        needle = _normalize_phrase(text)

        for asset in self._load_assets():
            if str(asset.get("language", "")).strip().lower() != lang:
                continue
            display_norm = _normalize_phrase(str(asset.get("display_text", "")))
            gloss_norm = _normalize_phrase(str(asset.get("gloss_key", "")).replace("_", " "))
            if needle not in {display_norm, gloss_norm}:
                continue

            status = str(asset.get("validation_status", "pending")).lower()
            filename = str(asset.get("video_filename", "")).strip()
            if status != "approved":
                return {
                    "found": False,
                    "supported": False,
                    "language": lang,
                    "gloss_key": asset.get("gloss_key"),
                    "display_text": asset.get("display_text"),
                    "video_filename": None,
                    "video_url": None,
                    "validation_status": status,
                    "reason": (
                        f"Clip for {asset.get('gloss_key')} is '{status}' (not yet approved "
                        "by an ISL-fluent reviewer). Display text caption instead."
                    ),
                }

            resolved = self._file_exists_safely(filename)
            if resolved is None:
                return {
                    "found": False,
                    "supported": False,
                    "language": lang,
                    "gloss_key": asset.get("gloss_key"),
                    "display_text": asset.get("display_text"),
                    "video_filename": None,
                    "video_url": None,
                    "validation_status": "missing_file",
                    "reason": "Approved clip metadata exists, but video file is missing locally.",
                }

            return {
                "found": True,
                "supported": True,
                "language": lang,
                "gloss_key": asset.get("gloss_key"),
                "display_text": asset.get("display_text"),
                "video_filename": filename,
                "video_url": f"/api/reverse/isl-videos/file/{filename}",
                "validation_status": "approved",
            }

        return {
            "found": False,
            "supported": False,
            "language": lang,
            "gloss_key": None,
            "display_text": text.strip(),
            "video_filename": None,
            "video_url": None,
            "validation_status": "unsupported",
            "reason": (
                "No expert-validated ISL clip is available for this expression. "
                "Displaying text caption only (no fabricated signing video)."
            ),
        }

    def resolve_approved_file(self, filename: str) -> Path | None:
        """Return safe local Path ONLY if `filename` belongs to an approved manifest entry."""
        if not _is_safe_filename(filename):
            return None
        for asset in self._load_assets():
            if (
                str(asset.get("video_filename", "")).strip() == filename
                and str(asset.get("validation_status", "")).lower() == "approved"
            ):
                return self._file_exists_safely(filename)
        return None

    def get_coverage(self) -> dict[str, Any]:
        """Report honest validated signing-video coverage statistics."""
        assets = self._load_assets()
        approved = 0
        approved_with_file = 0
        pending = 0
        rejected = 0
        by_lang: dict[str, list[str]] = {"en": [], "ta": []}

        for asset in assets:
            status = str(asset.get("validation_status", "pending")).lower()
            lang = str(asset.get("language", "")).lower()
            filename = str(asset.get("video_filename", "")).strip()
            if status == "approved":
                approved += 1
                if self._file_exists_safely(filename) is not None:
                    approved_with_file += 1
                    if lang in by_lang:
                        by_lang[lang].append(str(asset.get("display_text", "")))
            elif status == "rejected":
                rejected += 1
            else:
                pending += 1

        return {
            "total_entries": len(assets),
            "approved_count": approved,
            "approved_with_file_count": approved_with_file,
            "pending_count": pending,
            "rejected_count": rejected,
            "playable_phrases_by_language": by_lang,
        }
