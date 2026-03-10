"""
Preprocessing pipeline robuste pour documents médicaux scannés.

Objectif métier
---------------
Ce module prépare des documents médicaux (PDF scannés ou images) avant OCR.

Cas couverts :
- images simples : PNG, JPG, JPEG, TIFF, BMP
- PDF texte ou PDF scannés
- PDF multi-pages

Stratégie globale
-----------------
1. Charger le document
2. Si PDF : rasteriser chaque page en image à 300 DPI
3. Calculer des métriques de qualité page par page
4. Corriger l'inclinaison (deskew) si nécessaire
5. Débruiter si la qualité est faible
6. Binariser pour améliorer l'OCR
7. Sauvegarder chaque étape dans un dossier de sortie structuré

Convention de sortie
--------------------
Pour un document multi-pages, les fichiers sont enregistrés ainsi :

output_dir/
    page_000/
        original.png
        deskewed.png
        denoised.png      (si appliqué)
        binarized.png
    page_001/
        original.png
        deskewed.png
        binarized.png
    ...

Important
---------
- On ne modifie jamais les documents sources.
- On travaille uniquement dans output_dir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from skimage.filters import threshold_sauvola
except ImportError:
    threshold_sauvola = None


# =====================================================================
# CONSTANTES
# =====================================================================

# Extensions image considérées comme des fichiers image natifs
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}

# DPI recommandé pour rasteriser les PDF scannés avant OCR
DEFAULT_DPI = 300

# Seuil à partir duquel on considère qu'une inclinaison mérite correction
DEFAULT_DESKEW_THRESHOLD_DEG = 0.5


# =====================================================================
# OUTILS GÉNÉRIQUES
# =====================================================================

def _is_pdf(doc_path: Path) -> bool:
    """Retourne True si le document est un PDF."""
    return Path(doc_path).suffix.lower() == ".pdf"


def _is_image(doc_path: Path) -> bool:
    """Retourne True si le document est une image supportée."""
    return Path(doc_path).suffix.lower() in IMAGE_SUFFIXES


def _ensure_fitz_available() -> None:
    """Vérifie que PyMuPDF est disponible avant traitement PDF."""
    if fitz is None:
        raise ImportError(
            "PyMuPDF (fitz) est requis pour traiter les PDF. "
            "Installe-le avec : pip install pymupdf"
        )


def _open_image_as_rgb(image_path: Path) -> np.ndarray:
    """
    Ouvre une image disque et la convertit en tableau NumPy RGB.

    Pourquoi RGB ?
    --------------
    Cela homogénéise le format de travail pour toutes les étapes suivantes.
    """
    return np.array(Image.open(image_path).convert("RGB"))


def _save_array_as_png(image: np.ndarray, out_path: Path) -> None:
    """
    Sauvegarde un tableau NumPy en PNG.

    Remarque :
    ----------
    - si image est 2D -> image niveaux de gris / binaire
    - si image est 3D -> image couleur RGB
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out_path)


# =====================================================================
# MÉTADONNÉES DOCUMENT
# =====================================================================

def get_document_metadata(doc_path: Path) -> dict[str, Any]:
    """
    Extrait des métadonnées simples sur un document.

    Retour :
    --------
    dict avec :
    - doc_id
    - format
    - file_size_mb
    - nb_pages
    - dpi
    - width_px
    - height_px
    """
    doc_path = Path(doc_path)
    suffix = doc_path.suffix.lower()
    size_mb = doc_path.stat().st_size / (1024 * 1024)

    meta: dict[str, Any] = {
        "doc_id": doc_path.stem,
        "format": suffix.lstrip("."),
        "file_size_mb": round(size_mb, 3),
        "nb_pages": 1,
        "dpi": None,
        "width_px": None,
        "height_px": None,
    }

    # -----------------------------------------------------------------
    # Cas 1 : document PDF
    # -----------------------------------------------------------------
    if _is_pdf(doc_path):
        _ensure_fitz_available()

        with fitz.open(doc_path) as doc:
            meta["nb_pages"] = len(doc)

            # On regarde la première page pour donner un aperçu de dimensions
            if len(doc) > 0:
                page = doc[0]
                rect = page.rect

                # rect est exprimé dans l'espace PDF (base 72 DPI)
                meta["width_px"] = int(rect.width)
                meta["height_px"] = int(rect.height)
                meta["dpi"] = 72

        return meta

    # -----------------------------------------------------------------
    # Cas 2 : document image
    # -----------------------------------------------------------------
    if _is_image(doc_path):
        with Image.open(doc_path) as img:
            meta["width_px"], meta["height_px"] = img.size

            dpi = img.info.get("dpi")
            if dpi and len(dpi) >= 1 and isinstance(dpi[0], (int, float)):
                meta["dpi"] = int(dpi[0])

        return meta

    return meta


# =====================================================================
# CHARGEMENT / RASTERISATION
# =====================================================================

def pdf_to_images(pdf_path: Path, dpi: int = DEFAULT_DPI) -> list[np.ndarray]:
    """
    Convertit chaque page d'un PDF en image RGB NumPy.

    Pourquoi cette étape est indispensable ?
    ----------------------------------------
    Un PDF scanné n'est pas une image au sens "extension .png/.jpg",
    mais son contenu est bien constitué d'images. Pour faire de l'OCR
    sur un PDF scanné, il faut d'abord rasteriser chaque page.

    Paramètres
    ----------
    pdf_path : Path
        Chemin vers le PDF.
    dpi : int
        Résolution de rasterisation. 300 DPI est un bon standard OCR.

    Retour
    ------
    list[np.ndarray]
        Une image RGB par page.
    """
    _ensure_fitz_available()

    pdf_path = Path(pdf_path)
    pages_as_images: list[np.ndarray] = []

    with fitz.open(pdf_path) as doc:
        for page_index in range(len(doc)):
            # Matrice de zoom pour passer de l'unité PDF (72 DPI)
            # vers la résolution cible (ex: 300 DPI)
            zoom = dpi / 72
            matrix = fitz.Matrix(zoom, zoom)

            # Rasterisation de la page
            pix = doc[page_index].get_pixmap(matrix=matrix, alpha=False)

            # Conversion du buffer brut en tableau H x W x 3
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )

            # PyMuPDF renvoie déjà du RGB ici
            pages_as_images.append(arr.copy())

    return pages_as_images


def load_document_pages(doc_path: Path, dpi: int = DEFAULT_DPI) -> list[np.ndarray]:
    """
    Charge un document sous forme de liste de pages image RGB.

    Cas gérés :
    - image native -> liste de longueur 1
    - PDF -> une image par page

    C'est la fonction d'entrée standard pour le pipeline.
    """
    doc_path = Path(doc_path)

    if _is_pdf(doc_path):
        return pdf_to_images(doc_path, dpi=dpi)

    if _is_image(doc_path):
        return [_open_image_as_rgb(doc_path)]

    raise ValueError(f"Format non supporté : {doc_path.suffix.lower()}")


def _image_from_path(
    doc_path: Path,
    page_index: int = 0,
    dpi: int = DEFAULT_DPI,
) -> np.ndarray:
    """
    Retourne UNE seule page du document sous forme d'image RGB.

    Objectif métier
    ----------------
    Cette fonction sert surtout aux métriques rapides de qualité.
    Pour un PDF, il est donc essentiel de ne rasteriser qu'une seule page,
    et non l'ensemble du document, afin d'éviter un coût trop élevé.

    Paramètres
    ----------
    doc_path : Path
        Chemin du document source.
    page_index : int
        Index de la page à charger.
    dpi : int
        Résolution de rasterisation si le document est un PDF.

    Retour
    ------
    np.ndarray
        Image RGB correspondant à la page demandée.
    """
    doc_path = Path(doc_path)

    # -----------------------------------------------------------------
    # Cas 1 : document PDF
    # -----------------------------------------------------------------
    if _is_pdf(doc_path):
        _ensure_fitz_available()

        with fitz.open(doc_path) as doc:
            # Vérification de l'index demandé
            if page_index < 0 or page_index >= len(doc):
                raise IndexError(
                    f"page_index={page_index} invalide pour un document de {len(doc)} page(s)."
                )

            # Conversion de la résolution cible en facteur de zoom
            zoom = dpi / 72
            matrix = fitz.Matrix(zoom, zoom)

            # Rasterisation de la seule page demandée
            page = doc[page_index]
            pix = page.get_pixmap(matrix=matrix, alpha=False)

            # Conversion du buffer PyMuPDF en tableau NumPy RGB
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height,
                pix.width,
                3,
            )

            return arr.copy()

    # -----------------------------------------------------------------
    # Cas 2 : document image
    # -----------------------------------------------------------------
    if _is_image(doc_path):
        return _open_image_as_rgb(doc_path)

    # -----------------------------------------------------------------
    # Cas 3 : format non supporté
    # -----------------------------------------------------------------
    raise ValueError(f"Format non supporté : {doc_path.suffix.lower()}")

# =====================================================================
# MÉTRIQUES DE QUALITÉ
# =====================================================================

def _estimate_skew_angle(gray: np.ndarray) -> float:
    """
    Estime l'angle d'inclinaison principal d'une image.

    Méthode :
    ---------
    - détection de bords (Canny)
    - détection de segments (Hough probabiliste)
    - calcul des angles des lignes dominantes
    - médiane des angles

    Retour
    ------
    float
        Angle estimé en degrés.
    """
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=100,
        minLineLength=100,
        maxLineGap=10,
    )

    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []

    for line in lines[:, 0]:
        x1, y1, x2, y2 = line

        # On évite la division par zéro pour les segments verticaux parfaits
        if x2 != x1:
            angle = np.degrees(np.arctan((y2 - y1) / (x2 - x1)))
            angles.append(float(angle))

    if not angles:
        return 0.0

    return float(np.median(angles))


def compute_scan_quality_metrics(
    doc_path: Path,
    dpi: int = 150,
    page_index: int = 0,
) -> dict[str, Any]:
    """
    Calcule des métriques de qualité pour une seule page du document.

    Important :
    -----------
    Pour les PDF, on ne rasterise qu'une seule page (par défaut la première),
    afin d'éviter un coût trop important sur de gros volumes.
    """
    img = _image_from_path(doc_path, page_index=page_index, dpi=dpi)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(np.var(laplacian))
    contrast = float(np.std(gray))
    skew_angle = _estimate_skew_angle(gray)
    noise_level = float(np.median(np.abs(laplacian - np.median(laplacian))))

    score = 3.0

    if sharpness > 500:
        score += 0.5
    elif sharpness < 100:
        score -= 1.0

    if contrast > 60:
        score += 0.3
    elif contrast < 30:
        score -= 0.5

    if abs(skew_angle) < 0.5:
        score += 0.2
    elif abs(skew_angle) > 2:
        score -= 0.5

    quality_score = int(max(1, min(5, round(score))))

    return {
        "doc_id": Path(doc_path).stem,
        "page_index": page_index,
        "sharpness": round(sharpness, 2),
        "contrast": round(contrast, 2),
        "skew_angle": round(skew_angle, 4),
        "noise_level": round(noise_level, 2),
        "quality_score": quality_score,
    }


# =====================================================================
# PRÉTRAITEMENTS IMAGE
# =====================================================================

def deskew(
    image: np.ndarray,
    max_angle: float = DEFAULT_DESKEW_THRESHOLD_DEG,
    detected_angle: float | None = None,
) -> tuple[np.ndarray, float]:
    """
    Corrige l'inclinaison d'une image si elle dépasse un seuil.

    Paramètres
    ----------
    image : np.ndarray
        Image RGB ou niveaux de gris.
    max_angle : float
        Seuil minimal en degrés à partir duquel on applique une rotation.
    detected_angle : float | None
        Angle déjà calculé en amont. Si fourni, on le réutilise pour garder
        la cohérence entre métriques et correction.

    Retour
    ------
    tuple[np.ndarray, float]
        (image_corrigée, angle_utilisé)
    """
    # Si l'angle n'est pas fourni, on le ré-estime ici
    if detected_angle is None:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        angle = _estimate_skew_angle(gray)
    else:
        angle = float(detected_angle)

    # Si l'angle est négligeable, on ne touche pas à l'image
    if abs(angle) <= max_angle:
        return image.copy(), angle

    h, w = image.shape[:2]

    # Centre de rotation : centre de l'image
    center = (w / 2, h / 2)

    # OpenCV interprète l'angle positif comme une rotation anti-horaire
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    corrected = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return corrected, angle


def denoise(image: np.ndarray) -> np.ndarray:
    """
    Débruitage de l'image.

    Stratégie :
    -----------
    - image couleur -> fastNlMeansDenoisingColored
    - image niveaux de gris -> fastNlMeansDenoising

    Objectif :
    ----------
    Réduire le bruit de scan tout en préservant au mieux les contours du texte.
    """
    if image.ndim == 3:
        return cv2.fastNlMeansDenoisingColored(
            image,
            None,
            6,   # h pour la luminance
            6,   # h pour la chrominance
            7,   # taille patch
            21,  # fenêtre de recherche
        )

    return cv2.fastNlMeansDenoising(
        image,
        None,
        10,
        7,
        21,
    )


def binarize(
    image: np.ndarray,
    method: str = "auto",
    quality_score: int | None = None,
) -> np.ndarray:
    """
    Binarise l'image pour améliorer l'OCR.

    Modes :
    -------
    - "otsu"    : seuillage global
    - "sauvola" : seuillage local, utile si fond non homogène
    - "auto"    : choisit Sauvola pour faible qualité, Otsu sinon
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image

    # Sélection automatique de la méthode selon la qualité estimée
    if method == "auto":
        method = "sauvola" if (quality_score is not None and quality_score < 3) else "otsu"

    # -----------------------------------------------------------------
    # Sauvola : plus robuste sur scans inégaux / ombrés
    # -----------------------------------------------------------------
    if method == "sauvola" and threshold_sauvola is not None:
        # Taille de fenêtre impaire adaptée à la taille de l'image
        window = min(51, max(15, (min(gray.shape[:2]) // 10) * 2 + 1))

        thresh = threshold_sauvola(gray, window_size=window)

        # Texte sombre sur fond clair => pixels > seuil deviennent blancs
        binary = (gray > thresh).astype(np.uint8) * 255
        return binary

    # -----------------------------------------------------------------
    # Otsu : fallback simple et rapide
    # -----------------------------------------------------------------
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return binary


# =====================================================================
# PIPELINE PAGE PAR PAGE
# =====================================================================

def preprocess_single_page(
    image: np.ndarray,
    output_dir: Path,
    page_metrics: dict[str, Any] | None = None,
    apply_denoise_if_quality_below: int = 2,
    deskew_threshold_deg: float = DEFAULT_DESKEW_THRESHOLD_DEG,
) -> dict[str, Any]:
    """
    Prétraite une page unique déjà chargée en mémoire.

    Étapes :
    --------
    1. sauvegarde de l'original
    2. deskew
    3. denoise conditionnel
    4. binarize

    Retour :
    --------
    dict avec les chemins des fichiers produits + métadonnées utiles.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {}

    # --------------------------------------------------------------
    # 1. Sauvegarde de l'image originale
    # --------------------------------------------------------------
    original_path = output_dir / "original.png"
    _save_array_as_png(image, original_path)
    result["original"] = original_path

    # --------------------------------------------------------------
    # 2. Récupération / calcul de la qualité
    # --------------------------------------------------------------
    if page_metrics is None:
        # Si aucune métrique n'est fournie, on en déduit une estimation simple
        gray_tmp = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        skew_tmp = _estimate_skew_angle(gray_tmp)
        lap_tmp = cv2.Laplacian(gray_tmp, cv2.CV_64F)
        page_metrics = {
            "sharpness": round(float(np.var(lap_tmp)), 2),
            "contrast": round(float(np.std(gray_tmp)), 2),
            "skew_angle": round(skew_tmp, 4),
            "noise_level": round(float(np.median(np.abs(lap_tmp - np.median(lap_tmp)))), 2),
            "quality_score": 3,
        }

    qscore = int(page_metrics.get("quality_score", 3))
    skew_angle = float(page_metrics.get("skew_angle", 0.0))

    result["metrics"] = page_metrics

    # --------------------------------------------------------------
    # 3. Correction d'inclinaison
    # --------------------------------------------------------------
    deskewed_img, used_angle = deskew(
        image=image,
        max_angle=deskew_threshold_deg,
        detected_angle=skew_angle,
    )

    deskewed_path = output_dir / "deskewed.png"
    _save_array_as_png(deskewed_img, deskewed_path)

    result["deskewed"] = deskewed_path
    result["deskew_angle_used"] = round(float(used_angle), 4)

    current_img = deskewed_img

    # --------------------------------------------------------------
    # 4. Débruitage conditionnel
    # --------------------------------------------------------------
    # On ne débruite que si la qualité est suffisamment mauvaise,
    # afin d'éviter de lisser inutilement une image déjà correcte.
    if qscore < apply_denoise_if_quality_below:
        current_img = denoise(current_img)

        denoised_path = output_dir / "denoised.png"
        _save_array_as_png(current_img, denoised_path)

        result["denoised"] = denoised_path

    # --------------------------------------------------------------
    # 5. Binarisation finale pour l'OCR
    # --------------------------------------------------------------
    binary_img = binarize(
        current_img,
        method="auto",
        quality_score=qscore,
    )

    binarized_path = output_dir / "binarized.png"
    _save_array_as_png(binary_img, binarized_path)

    result["binarized"] = binarized_path

    return result


# =====================================================================
# PIPELINE DOCUMENT COMPLET
# =====================================================================

def preprocessing_pipeline(
    doc_path: Path,
    output_dir: Path,
    dpi: int = DEFAULT_DPI,
    seed: int = 42,
    apply_denoise_if_quality_below: int = 2,
    deskew_threshold_deg: float = DEFAULT_DESKEW_THRESHOLD_DEG,
) -> dict[str, Any]:
    """
    Pipeline complet de prétraitement pour un document entier.

    Ce pipeline est robuste pour :
    - image simple
    - PDF scanné
    - PDF multi-pages

    Structure du résultat
    ---------------------
    {
        "doc_path": ...,
        "doc_type": "pdf" ou "image",
        "nb_pages": N,
        "pages": [
            {
                "page_index": 0,
                "original": ...,
                "deskewed": ...,
                "denoised": ... (optionnel),
                "binarized": ...,
                "metrics": {...}
            },
            ...
        ],
        "ocr_input": <chemin du meilleur input pour OCR de la première page>,
        "original": <alias première page>,
        "deskewed": <alias première page>,
        "binarized": <alias première page>,
    }

    Pourquoi garder ces alias de première page ?
    --------------------------------------------
    Pour rester compatible avec le pipeline actuel, qui attend souvent :
    - result["original"]
    - result["deskewed"]
    - result["binarized"]

    Mais le vrai contenu complet est dans result["pages"].
    """
    np.random.seed(seed)

    doc_path = Path(doc_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------
    # 1. Chargement du document sous forme de pages image
    # --------------------------------------------------------------
    pages = load_document_pages(doc_path, dpi=dpi)

    result: dict[str, Any] = {
        "doc_path": doc_path,
        "doc_type": "pdf" if _is_pdf(doc_path) else "image",
        "nb_pages": len(pages),
        "pages": [],
    }

    # --------------------------------------------------------------
    # 2. Prétraitement page par page
    # --------------------------------------------------------------
    for page_index, page_image in enumerate(pages):
        # Sous-dossier dédié à la page pour garder une structure propre
        page_dir = output_dir / f"page_{page_index:03d}"

        # On calcule les métriques sur la page actuelle
        gray = cv2.cvtColor(page_image, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)

        page_metrics = {
            "doc_id": doc_path.stem,
            "page_index": page_index,
            "sharpness": round(float(np.var(lap)), 2),
            "contrast": round(float(np.std(gray)), 2),
            "skew_angle": round(_estimate_skew_angle(gray), 4),
            "noise_level": round(float(np.median(np.abs(lap - np.median(lap)))), 2),
            "quality_score": 3,
        }

        # Petite logique heuristique pour renseigner quality_score
        score = 3.0

        if page_metrics["sharpness"] > 500:
            score += 0.5
        elif page_metrics["sharpness"] < 100:
            score -= 1.0

        if page_metrics["contrast"] > 60:
            score += 0.3
        elif page_metrics["contrast"] < 30:
            score -= 0.5

        if abs(page_metrics["skew_angle"]) < 0.5:
            score += 0.2
        elif abs(page_metrics["skew_angle"]) > 2:
            score -= 0.5

        page_metrics["quality_score"] = int(max(1, min(5, round(score))))

        # Prétraitement effectif de la page
        page_result = preprocess_single_page(
            image=page_image,
            output_dir=page_dir,
            page_metrics=page_metrics,
            apply_denoise_if_quality_below=apply_denoise_if_quality_below,
            deskew_threshold_deg=deskew_threshold_deg,
        )

        page_result["page_index"] = page_index
        result["pages"].append(page_result)

    # --------------------------------------------------------------
    # 3. Alias de compatibilité avec le reste de le pipeline
    # --------------------------------------------------------------
    
    # On garde donc, par compatibilité, la première page comme alias principal.
    first_page = result["pages"][0]

    result["original"] = first_page.get("original")
    result["deskewed"] = first_page.get("deskewed")
    result["denoised"] = first_page.get("denoised")
    result["binarized"] = first_page.get("binarized")

    # Pour l'OCR, la meilleure entrée standard est généralement l'image binarisée
    # sinon deskewed, sinon original.
    result["ocr_input"] = (
        first_page.get("binarized")
        or first_page.get("deskewed")
        or first_page.get("original")
    )

    return result