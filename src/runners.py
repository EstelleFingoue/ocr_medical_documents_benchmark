"""
Wrappers d'appel par moteur OCR (retournent la sortie brute).
Utilisés par le benchmark et par run_pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def run_tesseract(img_path: Path | str, lang: str = "fra", psm: int = 3, **kwargs: Any) -> str:
    import pytesseract
    from PIL import Image
    img = Image.open(img_path)
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")


def run_easyocr(img_path: Path | str, lang_list: list[str] | None = None, **kwargs: Any) -> list:
    import easyocr
    reader = easyocr.Reader(lang_list or ["fr"], gpu=kwargs.get("gpu", False))
    return reader.readtext(str(img_path))


def run_doctr(img_path: Path | str, **kwargs: Any) -> Any:
    from doctr.io import DocumentFile
    from doctr.models import ocr_predictor
    model = ocr_predictor(pretrained=True)
    doc = DocumentFile.from_images(str(img_path))
    return model(doc)


def run_docling(doc_path: Path | str, use_granite: bool = False, **kwargs: Any) -> Any:
    from docling.document_converter import DocumentConverter
    conv = DocumentConverter()
    result = conv.convert(str(doc_path))
    return result.document


def run_granite_docling(doc_path: Path | str, **kwargs: Any) -> Any:
    return run_docling(doc_path, use_granite=True)


OCR_TOOLS = [
    "tesseract",
    "easyocr",
    "doctr",
    "docling",
    "granite_docling",
]

RUN_FN = {
    "tesseract": run_tesseract,
    "easyocr": run_easyocr,
    "doctr": run_doctr,
    "docling": run_docling,
    "granite_docling": run_granite_docling,
}
