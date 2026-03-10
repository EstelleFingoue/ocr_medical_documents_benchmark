"""
Normalisation des sorties brutes de chaque moteur OCR vers des formats unifiés.

Chaque moteur retourne des structures différentes ; on ramène tout vers :
  1. Texte brut UTF-8 (pour CER/WER)
  2. JSON de structure unifié (pour Layout F1)
"""
from __future__ import annotations

import re
from typing import Any


def _to_native_json_scalar(x: Any) -> Any:
    """Convert numpy (and similar) scalars to native Python for JSON serialization."""
    if hasattr(x, "item") and callable(getattr(x, "item", None)):
        return x.item()
    if isinstance(x, (int, float, str, type(None), bool)):
        return x
    return int(x) if isinstance(x, (int, float)) else float(x)

# Schéma unifié : blocs avec type, text, bbox, reading_order
UNIFIED_STRUCTURE_SCHEMA = {
    "blocks": [
        {
            "type": "title|paragraph|table|list|header|footer|caption",
            "text": "str",
            "bbox": [0, 0, 0, 0],
            "reading_order": 0,
        }
    ]
}


def _normalize_whitespace(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_to_text(raw_output: Any, tool_name: str) -> str:
    """
    Convertit la sortie brute d'un outil vers du texte brut UTF-8.
    Normalisation : strip des espaces multiples, normalisation des fins de ligne.
    """
    if raw_output is None:
        return ""

    tool_name = (tool_name or "").strip().lower().replace("-", "_")

    if tool_name == "tesseract":
        if isinstance(raw_output, str):
            return _normalize_whitespace(raw_output)
        if isinstance(raw_output, dict) and "text" in raw_output:
            return _normalize_whitespace(str(raw_output["text"]))
        return _normalize_whitespace(str(raw_output))

    if tool_name == "easyocr":
        if isinstance(raw_output, list):
            parts = []
            for item in raw_output:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    parts.append(str(item[1]))
                elif isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
            return _normalize_whitespace(" ".join(parts))
        return _normalize_whitespace(str(raw_output))

    if tool_name == "doctr":
        # docTR Document with export_as_string() or pages
        if hasattr(raw_output, "export_as_string"):
            return _normalize_whitespace(raw_output.export_as_string())
        if hasattr(raw_output, "pages"):
            parts = []
            for page in raw_output.pages:
                if hasattr(page, "blocks"):
                    for block in page.blocks:
                        if hasattr(block, "lines"):
                            for line in block.lines:
                                if hasattr(line, "value"):
                                    parts.append(line.value)
                                elif hasattr(line, "words"):
                                    parts.append(" ".join(w.value for w in line.words))
            return _normalize_whitespace(" ".join(parts))
        return _normalize_whitespace(str(raw_output))

    if tool_name in ("docling", "granite_docling"):
        if hasattr(raw_output, "export_to_markdown"):
            return _normalize_whitespace(raw_output.export_to_markdown())
        if hasattr(raw_output, "export_to_text"):
            return _normalize_whitespace(raw_output.export_to_text())
        if isinstance(raw_output, dict) and "text" in raw_output:
            return _normalize_whitespace(str(raw_output["text"]))
        return _normalize_whitespace(str(raw_output))

    return _normalize_whitespace(str(raw_output))


def normalize_to_markdown(raw_output: Any, tool_name: str) -> str:
    """
    Convertit la sortie brute vers du Markdown quand c'est possible.
    Sinon génère un Markdown minimal à partir de la structure unifiée.
    """
    if raw_output is None:
        return ""

    tool_name = (tool_name or "").strip().lower().replace("-", "_")

    # Outils avec Markdown natif
    if tool_name in ("docling", "granite_docling"):
        if hasattr(raw_output, "export_to_markdown"):
            return raw_output.export_to_markdown() or ""
        if hasattr(raw_output, "export_to_text"):
            return raw_output.export_to_text() or ""

    # Autres outils : construire Markdown à partir de la structure
    struct = normalize_to_structure(raw_output, tool_name)
    blocks = struct.get("blocks") if isinstance(struct, dict) else []
    if not blocks:
        return normalize_to_text(raw_output, tool_name)

    lines = []
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        bt = (blk.get("type") or "paragraph").lower()
        txt = (blk.get("text") or "").strip()
        if not txt:
            continue
        if bt in ("title", "header"):
            lines.append(f"## {txt}")
        elif bt == "paragraph":
            lines.append(txt)
        else:
            lines.append(txt)
    return "\n\n".join(lines) if lines else normalize_to_text(raw_output, tool_name)


def _make_block(block_type: str, text: str, bbox: list[float] | None = None, reading_order: int = 0) -> dict:
    out_bbox = None
    if bbox and len(bbox) >= 4:
        out_bbox = [_to_native_json_scalar(v) for v in bbox[:4]]
    return {
        "type": block_type,
        "text": text or "",
        "bbox": out_bbox,
        "reading_order": _to_native_json_scalar(reading_order),
    }


def normalize_to_structure(raw_output: Any, tool_name: str) -> dict:
    """
    Convertit la sortie brute vers le JSON de structure unifié.
    Pour les outils sans layout (Tesseract, EasyOCR), retourne un bloc unique type "paragraph".
    """
    text = normalize_to_text(raw_output, tool_name)
    default_single = {"blocks": [_make_block("paragraph", text, None, 0)]}

    if raw_output is None:
        return default_single

    tool_name = (tool_name or "").strip().lower().replace("-", "_")

    if tool_name == "tesseract":
        return default_single

    if tool_name == "easyocr":
        if isinstance(raw_output, list) and raw_output:
            blocks = []
            for i, item in enumerate(raw_output):
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    bbox = list(item[0]) if isinstance(item[0], (list, tuple)) and len(item[0]) >= 4 else None
                    if bbox and len(bbox) == 4:
                        xcoords = [p[0] for p in bbox]
                        ycoords = [p[1] for p in bbox]
                        bbox = [min(xcoords), min(ycoords), max(xcoords), max(ycoords)]
                    blocks.append(_make_block("paragraph", str(item[1]), bbox, i))
            if blocks:
                return {"blocks": blocks}
        return default_single

    if tool_name == "doctr":
        if hasattr(raw_output, "pages"):
            blocks = []
            ro = 0
            for page in raw_output.pages:
                if hasattr(page, "blocks"):
                    for block in page.blocks:
                        bt = "paragraph"
                        if hasattr(block, "geometry"):
                            bbox = getattr(block.geometry, "coordinates", None) or getattr(block, "bbox", None)
                            if bbox and hasattr(bbox, "__iter__") and len(list(bbox)) >= 4:
                                bbox = list(bbox)[:4]
                            else:
                                bbox = None
                        else:
                            bbox = None
                        line_texts = []
                        if hasattr(block, "lines"):
                            for line in block.lines:
                                if hasattr(line, "value"):
                                    line_texts.append(line.value)
                                elif hasattr(line, "words"):
                                    line_texts.append(" ".join(w.value for w in line.words))
                        blocks.append(_make_block(bt, " ".join(line_texts), bbox, ro))
                        ro += 1
            if blocks:
                return {"blocks": blocks}
        return default_single

    if tool_name in ("docling", "granite_docling"):
        if hasattr(raw_output, "export_to_dict"):
            d = raw_output.export_to_dict()
            if isinstance(d, dict) and "blocks" in d:
                return d
        if hasattr(raw_output, "pages"):
            blocks = []
            ro = 0
            for page in raw_output.pages:
                if hasattr(page, "blocks") or hasattr(page, "elements"):
                    for blk in getattr(page, "blocks", None) or getattr(page, "elements", []):
                        txt = getattr(blk, "text", None) or getattr(blk, "content", "") or ""
                        bbox = getattr(blk, "bbox", None) or getattr(blk, "geometry", None)
                        bt = getattr(blk, "type", None) or getattr(blk, "label", "paragraph")
                        blocks.append(_make_block(str(bt), str(txt), list(bbox) if bbox else None, ro))
                        ro += 1
            if blocks:
                return {"blocks": blocks}
        return default_single

    return default_single
