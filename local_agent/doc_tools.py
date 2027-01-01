"""Offline PDF and image document reader using pdftotext, apple-vision-ocr, and tesseract."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

APPLE_VISION_OCR_DEFAULT = "/Users/kanghyeok/.local/bin/apple-vision-ocr"
IMAGE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".heic",
    ".heif",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
}
MAX_PDF_PAGES_PER_CALL = 10
MAX_DOC_CHARS = 8000

_VISION_LANG_MAP = {
    "ko": "ko-KR",
    "kor": "ko-KR",
    "en": "en-US",
    "eng": "en-US",
    "es": "es-ES",
    "spa": "es-ES",
}
_TESS_LANG_MAP = {
    "ko": "kor",
    "ko-kr": "kor",
    "kor": "kor",
    "en": "eng",
    "en-us": "eng",
    "eng": "eng",
    "es": "spa",
    "es-es": "spa",
    "spa": "spa",
}


def _find_apple_vision_ocr() -> str | None:
    if Path(APPLE_VISION_OCR_DEFAULT).is_file():
        return APPLE_VISION_OCR_DEFAULT
    return shutil.which("apple-vision-ocr")


def _vision_langs(lang: str) -> str:
    mapped: list[str] = []
    for item in lang.split(","):
        key = item.strip().lower()
        val = _VISION_LANG_MAP.get(key, item.strip())
        if val and val not in mapped:
            mapped.append(val)
    return ",".join(mapped) or "ko-KR,en-US"


def _tesseract_langs(lang: str) -> str:
    mapped: list[str] = []
    for item in lang.replace("+", ",").split(","):
        key = item.strip().lower()
        val = _TESS_LANG_MAP.get(key, key)
        if val and val not in mapped:
            mapped.append(val)
    return "+".join(mapped) or "kor+eng"


def _clip_doc_text(text: str, max_chars: int = MAX_DOC_CHARS) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return (
        cleaned[:max_chars]
        + f"\n... [truncated at {max_chars} chars of {len(cleaned)}; read smaller page_range]"
    )


def _read_pdf_with_pdftotext(
    pdf_path: Path, start_page: int, end_page: int
) -> str | None:
    pdftotext = shutil.which("pdftotext")
    if not pdftotext:
        return None
    proc = subprocess.run(
        [pdftotext, "-f", str(start_page), "-l", str(end_page), str(pdf_path), "-"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout


def _ocr_pdf_with_vision(
    pdf_path: Path, start_page: int, end_page: int, lang: str
) -> str:
    vision_bin = _find_apple_vision_ocr()
    if not vision_bin:
        return "Error: PDF has no selectable text and apple-vision-ocr was not found."

    with tempfile.TemporaryDirectory(prefix="la_ocr_") as tmp_dir:
        out_txt = Path(tmp_dir) / "ocr.txt"
        cmd = [
            vision_bin,
            str(pdf_path),
            "--txt-only",
            "--txt-output",
            str(out_txt),
            "--page-breaks",
            "--page-range",
            f"{start_page}-{end_page}",
            "--lang",
            _vision_langs(lang),
            "--render-scale",
            "1.5",
        ]
        proc = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=180
        )
        if proc.returncode != 0 or not out_txt.is_file():
            detail = (proc.stderr or proc.stdout).strip()
            return f"Error: apple-vision-ocr failed (exit {proc.returncode}): {detail}"
        return out_txt.read_text(encoding="utf-8", errors="replace")


def _ocr_image_with_tesseract(img_path: Path, lang: str) -> str:
    tesseract = shutil.which("tesseract")
    if not tesseract:
        return "Error: tesseract is not installed for image OCR."

    target_img = img_path
    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    try:
        # Convert HEIC/HEIF via macOS sips because tesseract may not decode HEIC directly.
        if img_path.suffix.lower() in {".heic", ".heif"}:
            sips = shutil.which("sips")
            if sips:
                tmp_dir_obj = tempfile.TemporaryDirectory(prefix="la_img_")
                converted = Path(tmp_dir_obj.name) / "converted.png"
                conv = subprocess.run(
                    [
                        sips,
                        "-s",
                        "format",
                        "png",
                        str(img_path),
                        "--out",
                        str(converted),
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if conv.returncode == 0 and converted.is_file():
                    target_img = converted

        proc = subprocess.run(
            [tesseract, str(target_img), "stdout", "-l", _tesseract_langs(lang)],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return f"Error: tesseract failed (exit {proc.returncode}): {proc.stderr.strip()}"
        return proc.stdout
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


def read_document_file(
    resolve_path: Callable[[str], Path],
    rel_str: Callable[[Path], str],
    path: str,
    start_page: int = 1,
    end_page: int | None = None,
    lang: str = "ko,en,es",
    force_ocr: bool = False,
) -> str:
    """Extract text from a PDF (pdftotext + apple-vision-ocr fallback) or image (tesseract)."""
    target = resolve_path(path)
    if not target.exists() or not target.is_file():
        return f"Error: File not found: {path}"

    suffix = target.suffix.lower()
    rel = rel_str(target)

    if suffix == ".pdf":
        start = max(1, int(start_page))
        end = start + 4 if end_page is None else max(start, int(end_page))
        if end - start + 1 > MAX_PDF_PAGES_PER_CALL:
            end = start + MAX_PDF_PAGES_PER_CALL - 1

        method = "pdftotext"
        text = None if force_ocr else _read_pdf_with_pdftotext(target, start, end)
        non_ws = len("".join((text or "").split()))
        if text is None or non_ws < 40:
            method = "apple-vision-ocr"
            text = _ocr_pdf_with_vision(target, start, end, lang)
            if text.startswith("Error:"):
                return text

        if not text.strip():
            return (
                f"Document: {rel} (pages {start}-{end}, {method}) — no text detected."
            )
        return (
            f"Document: {rel} (pages {start}-{end}, {method})\n{_clip_doc_text(text)}"
        )

    if suffix in IMAGE_SUFFIXES:
        text = _ocr_image_with_tesseract(target, lang)
        if text.startswith("Error:"):
            return text
        if not text.strip():
            return f"Image OCR: {rel} (tesseract) — no text detected."
        return f"Image OCR: {rel} (tesseract)\n{_clip_doc_text(text)}"

    return (
        f"Error: Unsupported document type '{suffix}'. "
        "Use read_file for text files, or provide a .pdf / image file."
    )
