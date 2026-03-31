"""
Wrappers d'appel par moteur OCR (retournent la sortie brute).
Utilisés par le benchmark et par run_pipeline.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
from dotenv import load_dotenv

load_dotenv()


def run_tesseract(img_path: Path | str, lang: str = "fra+eng", psm: int = 3, **kwargs: Any) -> str:
    import os
    import pytesseract
    from PIL import Image
    cmd = os.getenv("TESSERACT_CMD")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    img = Image.open(img_path)
    return pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")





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



# ============================================================
# SURYA
# ============================================================
_surya_models = None

def run_surya(img_path: Path | str, **kwargs: Any) -> Any:
    global _surya_models
    from PIL import Image
    import fitz
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor

    if _surya_models is None:
        foundation = FoundationPredictor()
        _surya_models = {
            "det": DetectionPredictor(),
            "rec": RecognitionPredictor(foundation),
        }

    path = str(img_path)
    if path.lower().endswith(".pdf"):
        doc = fitz.open(path)
        images = []
        for page in doc:
            pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            images.append(img)
        doc.close()
    else:
        images = [Image.open(path).convert("RGB")]

    results = []
    for image in images:
        preds = _surya_models["rec"]([image], det_predictor=_surya_models["det"])
        results.extend(preds)

    return results


# ============================================================
# REGISTRY
# ============================================================
OCR_TOOLS = [
    "tesseract",
    "doctr",
    "docling",
    "granite_docling",
    "surya",
]

RUN_FN = {
    "tesseract": run_tesseract,
    
    "doctr": run_doctr,
    "docling": run_docling,
    "granite_docling": run_granite_docling,
    
    "surya": run_surya,
}