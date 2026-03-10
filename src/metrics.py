"""
Métriques d'évaluation OCR.

Références :
    CER/WER : Fiscus et al. (1997) - NIST Speech Recognition Scoring
    TEDS    : Zhong et al. (2020) - Image-based Table Recognition (ECCV)
    Layout F1: Antonacopoulos et al. (2009) - PRIMA Layout Analysis Evaluation
"""
from __future__ import annotations

import json
import math
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

try:
    from jiwer import cer as jiwer_cer
    from jiwer import wer as jiwer_wer
except ImportError:
    jiwer_cer = None
    jiwer_wer = None

try:
    from apted import APTED
    from apted.helpers import Tree
except ImportError:
    APTED = None
    Tree = None


def compute_cer(hypothesis: str, reference: str) -> float:
    """
    Character Error Rate = (S + D + I) / N.
    S=substitutions, D=deletions, I=insertions, N=nb caractères GT.
    Normalisation : min(CER, 1.0).
    """
    if reference is None or (isinstance(reference, str) and not reference.strip()):
        return float("nan")
    if hypothesis is None:
        hypothesis = ""
    if not isinstance(hypothesis, str):
        hypothesis = str(hypothesis)
    if not isinstance(reference, str):
        reference = str(reference)
    if jiwer_cer is None:
        return float("nan")
    try:
        c = jiwer_cer(reference, hypothesis)
        return min(float(c), 1.0)
    except Exception:
        return float("nan")


def compute_wer(hypothesis: str, reference: str) -> float:
    """Word Error Rate — niveau mot."""
    if reference is None or (isinstance(reference, str) and not reference.strip()):
        return float("nan")
    if hypothesis is None:
        hypothesis = ""
    if not isinstance(hypothesis, str):
        hypothesis = str(hypothesis)
    if not isinstance(reference, str):
        reference = str(reference)
    if jiwer_wer is None:
        return float("nan")
    try:
        w = jiwer_wer(reference, hypothesis)
        return min(float(w), 1.0)
    except Exception:
        return float("nan")


class _TagListParser(HTMLParser):
    """Extrait la liste des balises ouvrantes (ordre de parcours) pour proxy TED."""

    def __init__(self):
        super().__init__()
        self.tags: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)


def _html_to_tag_sequence(html: str) -> list[str]:
    if not html or not html.strip():
        return []
    p = _TagListParser()
    try:
        p.feed(html.strip())
        return p.tags
    except Exception:
        return []


def _tree_edit_distance_similarity(seq_a: list[str], seq_b: list[str]) -> float:
    """Similarité basée sur la distance d'édition de séquences (proxy pour TEDS)."""
    if not seq_a and not seq_b:
        return 1.0
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return 0.0
    # Levenshtein
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ted = dp[n][m]
    return 1.0 - ted / max(n, m)


def compute_teds(pred_html: str, gt_html: str) -> float:
    """
    Tree Edit Distance Similarity pour tableaux HTML.
    TEDS = 1 - TED(T_pred, T_gt) / max(|T_pred|, |T_gt|).
    Retourne 0.0 si l'un est vide ou non parseable.
    Référence : Zhong et al. (2020).
    """
    if pred_html is None:
        pred_html = ""
    if gt_html is None:
        gt_html = ""
    pred_html = (pred_html or "").strip()
    gt_html = (gt_html or "").strip()
    if not pred_html or not gt_html:
        return 0.0
    seq_pred = _html_to_tag_sequence(pred_html)
    seq_gt = _html_to_tag_sequence(gt_html)
    return _tree_edit_distance_similarity(seq_pred, seq_gt)


def _iou(box1: list[float], box2: list[float]) -> float:
    """IoU de deux bbox [x1, y1, x2, y2]."""
    if not box1 or not box2 or len(box1) < 4 or len(box2) < 4:
        return 0.0
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_layout_f1(
    pred_blocks: list[dict],
    gt_blocks: list[dict],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """
    F1-score pour la détection de blocs de layout.
    Un bloc prédit est un vrai positif si IoU >= iou_threshold et pred_type == gt_type.
    Référence : Antonacopoulos et al. (2009).
    """
    if pred_blocks is None:
        pred_blocks = []
    if gt_blocks is None:
        gt_blocks = []
    pred_blocks = list(pred_blocks)
    gt_blocks = list(gt_blocks)

    def get_bbox(b: dict) -> list[float] | None:
        bbox = b.get("bbox")
        if bbox is None or not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            return None
        return [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]

    def get_type(b: dict) -> str:
        t = b.get("type") or b.get("block_type") or "paragraph"
        return str(t).lower()

    gt_used = [False] * len(gt_blocks)
    tp = 0
    for pred in pred_blocks:
        pbox = get_bbox(pred)
        ptype = get_type(pred)
        best_iou = 0.0
        best_j = -1
        for j, gt in enumerate(gt_blocks):
            if gt_used[j]:
                continue
            gbox = get_bbox(gt)
            gtype = get_type(gt)
            if ptype != gtype:
                continue
            iou = _iou(pbox or [0, 0, 0, 0], gbox or [0, 0, 0, 0])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            tp += 1
            gt_used[best_j] = True

    precision = tp / len(pred_blocks) if pred_blocks else 0.0
    recall = tp / len(gt_blocks) if gt_blocks else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def load_ground_truth(gt_dir: Path) -> dict[str, Any]:
    """
    Charge la vérité terrain depuis gt_dir/ :
    - text.txt → str
    - structure.json → dict
    - tables.html → list[str] (une entrée par tableau)
    Retourne {'text': str, 'structure': dict, 'tables': list}.
    """
    gt_dir = Path(gt_dir)
    result: dict[str, Any] = {"text": "", "structure": {"blocks": []}, "tables": []}

    text_file = gt_dir / "text.txt"
    if text_file.exists():
        try:
            result["text"] = text_file.read_text(encoding="utf-8").strip()
        except Exception:
            result["text"] = ""

    struct_file = gt_dir / "structure.json"
    if struct_file.exists():
        try:
            result["structure"] = json.loads(struct_file.read_text(encoding="utf-8"))
            if "blocks" not in result["structure"]:
                result["structure"]["blocks"] = []
        except Exception:
            result["structure"] = {"blocks": []}

    tables_file = gt_dir / "tables.html"
    if tables_file.exists():
        try:
            content = tables_file.read_text(encoding="utf-8").strip()
            result["tables"] = [content] if content else []
        except Exception:
            result["tables"] = []
    return result


def validate_ground_truth(gt: dict) -> list[str]:
    """
    Valide l'intégrité de la GT.
    Retourne la liste des problèmes détectés (vide si OK).
    """
    issues: list[str] = []
    if not gt:
        return ["GT vide"]
    if "text" not in gt:
        issues.append("Champ 'text' absent")
    if "structure" not in gt:
        issues.append("Champ 'structure' absent")
    else:
        struct = gt["structure"]
        if not isinstance(struct, dict):
            issues.append("'structure' doit être un dict")
        elif "blocks" in struct and isinstance(struct["blocks"], list):
            for i, blk in enumerate(struct["blocks"]):
                if not isinstance(blk, dict):
                    issues.append(f"Bloc {i} non-dict")
                else:
                    if "reading_order" in blk and not isinstance(blk["reading_order"], (int, float)):
                        issues.append(f"Bloc {i}: reading_order invalide")
                    if "bbox" in blk and blk["bbox"] is not None:
                        b = blk["bbox"]
                        if not isinstance(b, (list, tuple)) or len(b) < 4:
                            issues.append(f"Bloc {i}: bbox invalide")
    return issues


def compute_all_metrics(
    hypothesis_text: str,
    gt_text: str | None,
    pred_structure: dict | None = None,
    gt_structure: dict | None = None,
    pred_tables_html: list | None = None,
    gt_tables_html: list | None = None,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """
    Calcule toutes les métriques disponibles.
    Retourne un dict plat : cer, wer, teds, layout_f1, layout_precision, layout_recall.
    Métriques non calculables (GT absente) = NaN. Phase 1 : gt_text/gt_structure
    absents → métriques à NaN.
    """
    out: dict[str, float] = {
        "cer": float("nan"),
        "wer": float("nan"),
        "teds": float("nan"),
        "layout_f1": float("nan"),
        "layout_precision": float("nan"),
        "layout_recall": float("nan"),
    }

    if gt_text is not None and str(gt_text).strip():
        out["cer"] = compute_cer(hypothesis_text or "", gt_text)
        out["wer"] = compute_wer(hypothesis_text or "", gt_text)

    pred_blocks = (pred_structure or {}).get("blocks") if pred_structure else []
    gt_blocks = (gt_structure or {}).get("blocks") if gt_structure else []
    if pred_blocks is not None and gt_blocks is not None and len(gt_blocks) > 0:
        lf = compute_layout_f1(pred_blocks, gt_blocks, iou_threshold=iou_threshold)
        out["layout_f1"] = lf["f1"]
        out["layout_precision"] = lf["precision"]
        out["layout_recall"] = lf["recall"]

    if gt_tables_html and pred_tables_html is not None and len(gt_tables_html) > 0:
        teds_list = []
        for i, gt_html in enumerate(gt_tables_html):
            pred_html = pred_tables_html[i] if i < len(pred_tables_html) else ""
            teds_list.append(compute_teds(pred_html or "", gt_html or ""))
        out["teds"] = float(sum(teds_list) / len(teds_list)) if teds_list else float("nan")

    return out
