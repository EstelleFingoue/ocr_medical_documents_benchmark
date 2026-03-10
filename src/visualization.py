"""
Graphiques reproductibles pour le benchmark OCR.
Charte visuelle cohérente.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from PIL import Image
except ImportError:
    Image = None

PALETTE = {
    "tesseract": "#E63946",
    "easyocr": "#457B9D",
    "doctr": "#2A9D8F",
    "docling": "#264653",
    "granite_docling": "#1B4332",
}


def plot_corpus_grid(
    doc_paths: list[Path],
    ncols: int = 4,
    labels: dict[str, str] | None = None,
) -> plt.Figure:
    """Grille de thumbnails des documents avec annotations (nom fichier, optionnellement type/qualité)."""
    doc_paths = [Path(p) for p in doc_paths]
    n = len(doc_paths)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows))
    if n == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes.reshape(1, -1)
    labels = labels or {}

    for idx, doc_path in enumerate(doc_paths):
        ax = axes.flat[idx]
        ax.set_axis_off()
        if idx >= n:
            continue
        try:
            if doc_path.suffix.lower() == ".pdf":
                try:
                    import fitz
                    doc = fitz.open(doc_path)
                    page = doc[0]
                    mat = fitz.Matrix(0.5, 0.5)
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                    ax.imshow(arr)
                    doc.close()
                except Exception:
                    ax.text(0.5, 0.5, "PDF", ha="center", va="center")
            else:
                if Image is not None:
                    img = Image.open(doc_path)
                    ax.imshow(np.array(img))
                else:
                    ax.text(0.5, 0.5, doc_path.name, ha="center", va="center")
        except Exception:
            ax.text(0.5, 0.5, doc_path.name or "?", ha="center", va="center")
        title = labels.get(doc_path.stem, doc_path.name)
        ax.set_title(title[:40] + "..." if len(title) > 40 else title, fontsize=9)
    for j in range(n, len(axes.flat)):
        axes.flat[j].set_axis_off()
    fig.tight_layout()
    return fig


def plot_metrics_barplot(
    df: pd.DataFrame,
    metric: str,
    title: str = "",
    tool_col: str = "tool",
) -> plt.Figure:
    """Barplot comparatif d'une métrique pour tous les outils."""
    if metric not in df.columns or tool_col not in df.columns:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.set_title(title or metric)
        return fig
    agg = df.groupby(tool_col)[metric].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    x = range(len(agg))
    colors = [PALETTE.get(t, "#333") for t in agg[tool_col]]
    ax.bar(x, agg["mean"], yerr=agg["std"].fillna(0), color=colors, capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(agg[tool_col], rotation=45, ha="right")
    ax.set_ylabel(metric)
    ax.set_title(title or f"{metric} par outil")
    fig.tight_layout()
    return fig


def plot_friedman_heatmap(nemenyi_df: pd.DataFrame, title: str = "", alpha: float = 0.05) -> plt.Figure:
    """Heatmap des p-values post-hoc Nemenyi avec seuil 0.05 annoté."""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        nemenyi_df.astype(float),
        annot=True,
        fmt=".3f",
        cmap="RdYlGn_r",
        vmin=0,
        vmax=1,
        ax=ax,
        cbar_kws={"label": "p-value"},
        linewidths=0.5,
    )
    ax.set_title(title or "Post-hoc Nemenyi (p-values)")
    # Marquer les cellules significatives
    for i in range(len(nemenyi_df)):
        for j in range(len(nemenyi_df.columns)):
            try:
                v = float(nemenyi_df.iloc[i, j])
                if 0 < v < alpha:
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="black", lw=2))
            except (ValueError, TypeError):
                pass
    fig.tight_layout()
    return fig


def plot_error_heatmap(
    df_agg: pd.DataFrame,
    metric: str = "cer",
    tool_col: str = "tool",
    doc_col: str = "doc_id",
    title: str | None = None,
) -> plt.Figure:
    """Heatmap outil × document pour une métrique donnée."""
    if metric not in df_agg.columns or tool_col not in df_agg.columns or doc_col not in df_agg.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        return fig
    pivot = df_agg.pivot(index=tool_col, columns=doc_col, values=metric)
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn_r",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": metric},
    )
    ax.set_title(title or f"{metric} par outil × document")
    fig.tight_layout()
    return fig


def plot_side_by_side(
    img_path: Path,
    text_outputs: dict[str, str],
    doc_id: str = "",
) -> plt.Figure:
    """
    Image à gauche, sorties texte par outil à droite (pour comparaison visuelle).
    text_outputs : { "tesseract": "...", "easyocr": "...", ... }
    """
    n_tools = len(text_outputs)
    if n_tools == 0:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Aucune sortie", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(14, max(6, n_tools * 0.5)))
    ax_img, ax_txt = axes[0], axes[1]
    ax_img.set_axis_off()
    ax_txt.set_axis_off()

    # Image
    img_path = Path(img_path)
    try:
        if img_path.suffix.lower() == ".pdf":
            import fitz
            doc = fitz.open(img_path)
            page = doc[0]
            mat = fitz.Matrix(1, 1)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            ax_img.imshow(arr)
            doc.close()
        else:
            if Image is not None:
                ax_img.imshow(np.array(Image.open(img_path)))
            else:
                ax_img.text(0.5, 0.5, img_path.name, ha="center", va="center")
    except Exception:
        ax_img.text(0.5, 0.5, "Image non chargée", ha="center", va="center")
    ax_img.set_title(f"Document: {doc_id or img_path.stem}")

    # Textes (concaténation avec en-têtes par outil)
    lines = []
    for tool, text in text_outputs.items():
        lines.append(f"--- {tool} ---")
        excerpt = (text or "")[:800]
        if len((text or "")) > 800:
            excerpt += "\n..."
        lines.append(excerpt)
        lines.append("")
    ax_txt.text(0.02, 0.98, "\n".join(lines), transform=ax_txt.transAxes, fontsize=8,
                verticalalignment="top", family="monospace")
    ax_txt.set_title("Sorties OCR")
    fig.tight_layout()
    return fig
