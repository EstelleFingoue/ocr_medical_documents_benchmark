"""
Extraction directe de texte/markdown depuis des PDF (sans OCR).

Trois méthodes : PyPDF2, pymupdf4llm, markitdown.
Critère de fiabilité : longueur minimale + ratio de caractères alphanumériques.
"""
from __future__ import annotations

from pathlib import Path
import re


def is_extraction_reliable(
    text: str,
    min_chars: int = 100,
    min_alpha_ratio: float = 0.5,
) -> bool:
    """
    Retourne True si l'extraction est jugée fiable :
    - longueur >= min_chars
    - ratio (lettres / caractères considérés) >= min_alpha_ratio
    """
    if not text or not isinstance(text, str):
        return False
    s = text.strip()
    if len(s) < min_chars:
        return False
    letters = sum(1 for c in s if c.isalpha())
    alnum = sum(1 for c in s if c.isalnum() or c.isspace())
    if alnum < 1:
        return False
    ratio = letters / alnum
    return ratio >= min_alpha_ratio


def extract_with_pypdf2(pdf_path: Path) -> str:
    """Extraction texte via PyPDF2 (pas de markdown natif)."""
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        return ""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        return ""
    try:
        reader = PdfReader(str(pdf_path))
        parts = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                parts.append(t)
        return "\n".join(parts) if parts else ""
    except Exception:
        return ""


def extract_with_pymupdf4llm(pdf_path: Path) -> str:
    """Extraction markdown/texte via pymupdf4llm (privilégie markdown)."""
    try:
        import pymupdf4llm
    except ImportError:
        return ""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        return ""
    try:
        # pymupdf4llm.to_markdown(path) returns markdown string
        out = pymupdf4llm.to_markdown(str(pdf_path))
        return out if isinstance(out, str) else ""
    except Exception:
        return ""


def extract_with_markitdown(pdf_path: Path) -> str:
    """Extraction markdown via markitdown (Microsoft)."""
    try:
        from markitdown import MarkItDown
    except ImportError:
        return ""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        return ""
    try:
        md = MarkItDown()
        result = md.convert(str(pdf_path))
        if result is None:
            return ""
        text = getattr(result, "text_content", None) or getattr(result, "text", None)
        if text is None and hasattr(result, "__str__"):
            text = str(result)
        return text if isinstance(text, str) else ""
    except Exception:
        return ""


PDF_EXTRACTORS = [
    ("PyPDF2", extract_with_pypdf2),
    ("pymupdf4llm", extract_with_pymupdf4llm),
    ("markitdown", extract_with_markitdown),
]


def try_pdf_extraction(
    pdf_path: Path,
    min_chars: int = 100,
    min_alpha_ratio: float = 0.5,
) -> tuple[dict[str, tuple[str, bool]], str | None]:
    """
    Pour un PDF, exécute les 3 méthodes et évalue chacune.

    Returns
    -------
    results : dict
        Clé = nom méthode, valeur = (sortie_texte_ou_markdown, est_fiable)
    best_method : str | None
        Nom de la première méthode ayant donné une extraction fiable, ou None
    """
    pdf_path = Path(pdf_path)
    results: dict[str, tuple[str, bool]] = {}
    best_method: str | None = None

    for name, extract_fn in PDF_EXTRACTORS:
        out = extract_fn(pdf_path)
        reliable = is_extraction_reliable(out, min_chars=min_chars, min_alpha_ratio=min_alpha_ratio)
        results[name] = (out, reliable)
        if reliable and best_method is None:
            best_method = name

    return results, best_method
