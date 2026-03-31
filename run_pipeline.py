#!/usr/bin/env python3
"""
Pipeline complet : inventaire → filtre qualité → deskew → extraction PDF directe → OCR → rapport.

Étapes :
  1. Inventaire des documents dans data (PDF et images), log des effectifs par type
  2. Métriques de qualité : exclure les documents avec quality_score <= 2, rapport des exclus
  3. Deskew des documents inclus avec skew_angle != 0, log avant/après
  4. Extraction PDF directe (3 méthodes) : sauver la méthode fiable la plus longue en {nom}_{méthode}.md
  5. OCR (méthodes sélectionnables) pour images + PDF sans extraction fiable, sortie {nom}_{outil}.md
  6. Rapport synthétique
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.pdf_extraction import try_pdf_extraction
from src.preprocessing import compute_scan_quality_metrics, preprocessing_pipeline
from src.runners import RUN_FN, OCR_TOOLS
from src.exporters import normalize_to_markdown

from dotenv import load_dotenv
load_dotenv()


# Config (surchargeable par CLI)
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
PREPROCESSED_DIR = ROOT / "preprocessed"
DPI = 300
SEED = 42
MIN_CHARS = 100
MIN_ALPHA_RATIO = 0.5
QUALITY_THRESHOLD = 2  # documents avec quality_score <= QUALITY_THRESHOLD sont exclus
SKEW_EPSILON = 0.01  # seuil pour considérer skew != 0


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def build_doc_id(doc_path: Path, data_dir: Path) -> str:
    """
    Construit un identifiant unique pour chaque document.

    Contexte :
    Les documents sont organisés dans data/<patient_id>/fichier.pdf.
    Si deux patients possèdent un fichier avec le même nom (ex : rcp_003.pdf),
    l'utilisation du simple nom de fichier provoquerait une collision
    dans les résultats du pipeline (OCR, extraction, etc.).

    Solution :
    On construit un identifiant unique basé sur :
        patient_id + nom du fichier

    Exemple :
        data/11087/rcp_003.pdf
        -> 11087__rcp_003

    Paramètres
    ----------
    doc_path : Path
        Chemin complet du document.
    data_dir : Path
        Dossier racine contenant les sous-dossiers patients.

    Retour
    ------
    str
        Identifiant unique du document.
    """

    # chemin relatif du fichier par rapport au dossier data/
    rel = doc_path.relative_to(data_dir)

    # exemple : ('11087', 'rcp_003.pdf')
    parts = list(rel.parts)

    # si le fichier est bien dans un dossier patient
    if len(parts) >= 2:

        # premier élément = patient_id
        patient_id = parts[0]

        # nom du fichier sans extension
        stem = Path(parts[-1]).stem

        # identifiant final
        return f"{patient_id}__{stem}"

    # fallback : si le fichier est directement dans data/
    return doc_path.stem



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline: inventaire → qualité → deskew → extraction PDF → OCR → rapport."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help=f"Répertoire des données (défaut: {DATA_DIR})",
    )

    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=OUTPUTS_DIR,
        help=f"Répertoire de sortie (défaut: {OUTPUTS_DIR})",
    )

    parser.add_argument(
        "--ocr-methods",
        nargs="*",
        default=None,
        help="Méthodes OCR à exécuter (défaut: toutes). Ex: --ocr-methods tesseract ",
    )

    parser.add_argument(
        "--max-patients",
        type=int,
        default=None,
        help="Nombre maximum de dossiers patients à traiter (utile pour les tests).",
    )

    return parser.parse_args()


def validate_ocr_methods(methods: list[str] | None) -> list[str]:
    if methods is None or len(methods) == 0:
        return list(OCR_TOOLS)
    invalid = [m for m in methods if m not in OCR_TOOLS]
    if invalid:
        print(
            f"Erreur: méthode(s) non reconnue(s): {invalid}. Méthodes valides: {OCR_TOOLS}",
            file=sys.stderr,
        )
        sys.exit(1)
    return methods


# --- Étape 1 : Inventaire ---
def step1_inventory(
    data_dir: Path,
    max_patients: int | None = None,
) -> tuple[list[Path], list[Path], list[Path]]:
    """
    Liste récursivement les fichiers dans data/, en respectant l'organisation
    par dossiers patients.

    Paramètres
    ----------
    data_dir : Path
        Dossier racine contenant les sous-dossiers patients.
    max_patients : int | None
        Nombre maximum de dossiers patients à traiter.
        Si None, tous les dossiers patients sont parcourus.

    Retour
    ------
    tuple[list[Path], list[Path], list[Path]]
        - tous les documents
        - les PDF
        - les images natives
    """
    data_dir = Path(data_dir)

    # Récupération des sous-dossiers patients uniquement
    patient_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])

    # Limitation optionnelle à un sous-ensemble de patients
    if max_patients is not None:
        patient_dirs = patient_dirs[:max_patients]

    docs: list[Path] = []

    # Parcours des dossiers patients sélectionnés
    for patient_dir in patient_dirs:
        docs.extend(
            [
                p for p in patient_dir.rglob("*")
                if p.is_file() and p.suffix and p.name != ".DS_Store"
            ]
        )

    docs = sorted(docs)

    docs_pdf = [p for p in docs if p.suffix.lower() == ".pdf"]
    docs_images = [
        p for p in docs
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp")
    ]

    print(
        f"[Inventaire] Patients: {len(patient_dirs)} | "
        f"Total docs: {len(docs)} | PDF: {len(docs_pdf)} | Images: {len(docs_images)}"
    )

    return docs, docs_pdf, docs_images



# --- Étape 2 : Qualité et exclusion ---
def step2_quality_filter(
    docs: list[Path],
    outputs_dir: Path,
    dpi: int = 150,
) -> tuple[list[Path], list[Path], dict[Path, dict]]:
    """
    Cette étape sert à éliminer les documents de trop mauvaise qualité
    avant de lancer des traitements plus coûteux comme le deskew ou l'OCR.

    Principe de fonctionnement
    --------------------------
    Pour rester rapide sur de gros volumes :
    - on n'analyse qu'une seule page par document (par défaut : la première),
    - on utilise une résolution plus faible que celle de l'OCR final,
      car ici on cherche seulement un signal global de qualité.

    Paramètres
    ----------
    docs : list[Path]
        Liste complète des documents à évaluer.
    outputs_dir : Path
        Répertoire dans lequel sera écrit le rapport des documents exclus.
    dpi : int
        Résolution utilisée pour l'évaluation qualité.
        On recommande 150 DPI ici pour accélérer fortement le pipeline.
        Le 300 DPI doit être réservé au preprocess / OCR final.

    Retour
    ------
    tuple[list[Path], list[Path], dict[Path, dict]]
        - included : documents conservés
        - excluded : documents exclus
        - metrics_by_path : métriques calculées pour chaque document
    """

    # Normalisation du chemin de sortie
    outputs_dir = Path(outputs_dir)

    # Création du dossier de sortie s'il n'existe pas encore
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Dictionnaire contenant les métriques calculées par document
    metrics_by_path: dict[Path, dict] = {}

    # Liste des documents retenus après contrôle qualité
    included: list[Path] = []

    # Liste des documents exclus pour qualité insuffisante
    excluded: list[Path] = []

    # ------------------------------------------------------------------
    # Boucle principale sur tous les documents
    # ------------------------------------------------------------------
    for i, doc_path in enumerate(docs, 1):

        # Log de progression toutes les 100 itérations
        if i % 100 == 0:
            print(f"[Qualité] {i}/{len(docs)} documents analysés")

        try:
            # Calcul des métriques de qualité sur UNE seule page.
            # Point clé de performance :
            # on force page_index=0 pour éviter de traiter tout le PDF.
            m = compute_scan_quality_metrics(
                doc_path,
                dpi=dpi,
                page_index=0,
            )

            # On conserve les métriques du document dans le dictionnaire central
            metrics_by_path[doc_path] = m

            # Règle d'exclusion :
            # si le score qualité est inférieur ou égal au seuil, le document
            # est écarté du reste du pipeline.
            if m["quality_score"] <= QUALITY_THRESHOLD:
                excluded.append(doc_path)
            else:
                included.append(doc_path)

        except Exception as e:
            # En cas d'erreur de lecture / rendu / calcul métrique,
            # on log l'erreur et on exclut le document par sécurité.
            print(f"[Qualité] Erreur pour {doc_path.name}: {e}", file=sys.stderr)
            excluded.append(doc_path)

    # ------------------------------------------------------------------
    # Génération du rapport texte des documents exclus
    # ------------------------------------------------------------------
    report_path = outputs_dir / "rapport_exclus_qualite.txt"

    lines = [
        f"Documents exclus (quality_score <= {QUALITY_THRESHOLD})",
        "=" * 50,
    ]

    # Pour chaque document exclu, on essaye de reporter au moins son score
    # lorsqu'il a pu être calculé.
    for doc_path in excluded:
        m = metrics_by_path.get(doc_path, {})
        score = m.get("quality_score", "?")
        lines.append(f"  {doc_path.name}  score={score}")

    # Ligne vide pour lisibilité
    lines.append("")

    # Nombre total de documents exclus
    lines.append(f"Total exclus: {len(excluded)}")

    # Écriture du rapport sur disque.
    # write_text écrase le fichier s'il existe déjà.
    report_path.write_text("\n".join(lines), encoding="utf-8")

    # Log console de synthèse
    print(f"[Qualité] Exclus: {len(excluded)} (rapport: {report_path})")

    return included, excluded, metrics_by_path


# --- Étape 3 : Deskew ---
def step3_deskew(
    included: list[Path],
    metrics_by_path: dict[Path, dict],
    preprocessed_dir: Path,
    outputs_dir: Path,
    data_dir: Path,
    dpi: int = DPI,
    seed: int = SEED,
) -> set[str]:
    """
    Étape 3 du pipeline : redressement des documents inclinés (deskew).

    Objectif :
    Certains documents scannés peuvent être légèrement inclinés.
    Un texte incliné dégrade fortement les performances OCR.
    Cette étape détecte les documents inclinés et applique un redressement.

    Principe :
    - on utilise la métrique 'skew_angle' calculée précédemment
    - si l'angle dépasse un seuil (SKEW_EPSILON), on applique le deskew
    - on sauvegarde la version redressée dans le dossier preprocessed/

    Paramètres
    ----------
    included : list[Path]
        Liste des documents retenus après le filtrage qualité.
    metrics_by_path : dict
        Métriques calculées pour chaque document.
    preprocessed_dir : Path
        Dossier de sortie des images prétraitées.
    outputs_dir : Path
        Dossier contenant les rapports.
    data_dir : Path
        Racine du dataset (data/).
    """

    preprocessed_dir = Path(preprocessed_dir)
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    deskewed_doc_ids: set[str] = set()

    log_lines: list[str] = [
        "Deskew: doc_id | skew_avant | skew_après"
    ]

    for doc_path in included:

        # récupération de l'angle estimé
        m = metrics_by_path.get(doc_path, {})
        skew_before = m.get("skew_angle", 0.0)

        # si l'angle est faible → pas besoin de deskew
        if abs(skew_before) <= SKEW_EPSILON:
            continue

        # identifiant unique du document
        doc_id = build_doc_id(doc_path, data_dir)

        # dossier de sortie pour ce document
        out_dir = preprocessed_dir / doc_id

        try:
            # pipeline de prétraitement (deskew + normalisation)
            result = preprocessing_pipeline(
                doc_path,
                output_dir=out_dir,
                dpi=dpi,
                seed=seed,
            )

            deskewed_path = result.get("deskewed")

            # recalcul de l'angle après redressement
            skew_after = 0.0

            if deskewed_path and deskewed_path.exists():

                m_after = compute_scan_quality_metrics(
                    deskewed_path,
                    dpi=dpi,
                )

                skew_after = m_after.get("skew_angle", 0.0)

            deskewed_doc_ids.add(doc_id)

            log_lines.append(
                f"  {doc_id} | {skew_before} | {skew_after}"
            )

        except Exception as e:

            print(
                f"[Deskew] Erreur pour {doc_id}: {e}",
                file=sys.stderr
            )

    # sauvegarde du rapport
    if log_lines:

        log_path = Path(outputs_dir) / "rapport_deskew.txt"

        log_path.write_text(
            "\n".join(log_lines),
            encoding="utf-8"
        )

    print(f"[Deskew] Documents deskewés: {len(deskewed_doc_ids)}")

    return deskewed_doc_ids


# --- Étape 4 : Extraction PDF directe ---
def step4_pdf_extraction(
    included_pdf: list[Path],
    outputs_dir: Path,
    data_dir: Path,
    min_chars: int = MIN_CHARS,
    min_alpha_ratio: float = MIN_ALPHA_RATIO,
) -> tuple[list[Path], int]:
    """
    Étape 4 : tentative d'extraction directe du texte des PDF.

    Contexte :
    Certains PDF contiennent déjà du texte numérique.
    Dans ce cas, il est inutile d'utiliser un OCR (plus lent et moins précis).

    Stratégie :
    - tenter une extraction avec plusieurs méthodes
    - vérifier si le texte est fiable (longueur + ratio alphabetique)
    - si fiable → sauvegarder directement le texte
    - sinon → envoyer le PDF à l'OCR

    Paramètres
    ----------
    included_pdf : list[Path]
        Liste des PDF à analyser.
    outputs_dir : Path
        Dossier des résultats texte.
    data_dir : Path
        Racine du dataset.
    """

    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    pdfs_need_ocr: list[Path] = []

    nb_reliable = 0

    for pdf_path in included_pdf:

        # identifiant unique du document
        doc_id = build_doc_id(pdf_path, data_dir)

        # tentative d'extraction texte
        results, _ = try_pdf_extraction(
            pdf_path,
            min_chars=min_chars,
            min_alpha_ratio=min_alpha_ratio,
        )

        # filtrage des extractions fiables
        reliable_with_length = [
            (name, (text or "").strip())
            for name, (text, reliable) in results.items()
            if reliable and (text or "").strip()
        ]

        # aucune extraction fiable → OCR
        if not reliable_with_length:
            pdfs_need_ocr.append(pdf_path)
            continue

        nb_reliable += 1

        # sélection de la meilleure extraction
        best_name = max(
            reliable_with_length,
            key=lambda x: len(x[1])
        )[0]

        best_text = next(
            t for n, t in reliable_with_length
            if n == best_name
        )

        # sauvegarde du texte extrait
        
        
        
        out_path = outputs_dir / f"{doc_id}_{best_name}.md"

        out_path.write_text(
            best_text,
            encoding="utf-8"
        )

    print(
        f"[PDF direct] Avec extraction fiable: {nb_reliable} | "
        f"À envoyer en OCR: {len(pdfs_need_ocr)}"
    )

    return pdfs_need_ocr, nb_reliable



# --- Étape 5 : OCR ---

def step5_ocr(
    ocr_list: list[tuple[str, Path]],
    ocr_methods: list[str],
    preprocessed_dir: Path,
    outputs_dir: Path,
    dpi: int = DPI,
    seed: int = SEED,
) -> None:
    """
    Étape 5 du pipeline : prétraitement puis OCR.

    Objectif métier
    ----------------
    Cette étape prend les documents à envoyer en OCR :
    - images natives (.png, .jpg, ...)
    - PDF scannés sans extraction texte fiable

    puis :
    1. applique le prétraitement complet via preprocessing_pipeline
    2. récupère, pour chaque page, la meilleure image d'entrée pour l'OCR
    3. exécute chaque moteur OCR demandé
    4. concatène les résultats page par page dans un unique fichier Markdown
       par document et par moteur

    Correction importante par rapport à l'ancienne version
    ------------------------------------------------------
    L'ancienne implémentation n'utilisait qu'une seule image ("ocr_input"),
    donc en pratique uniquement la première page du document.

    Cette nouvelle version :
    - gère correctement les documents multi-pages
    - traite chaque page séparément pour les moteurs image
    - conserve un mode direct pour certains moteurs capables de lire le PDF
      nativement (docling, granite_docling)

    Paramètres
    ----------
    ocr_list : list[tuple[str, Path]]
        Liste des documents à OCRiser sous la forme :
        [(doc_id, doc_path), ...]
    ocr_methods : list[str]
        Liste des moteurs OCR à exécuter.
    preprocessed_dir : Path
        Répertoire où seront enregistrées les images prétraitées.
    outputs_dir : Path
        Répertoire des fichiers Markdown finaux.
    dpi : int
        Résolution de rasterisation / preprocessing pour les PDF.
    seed : int
        Graine aléatoire pour reproductibilité.

    Sorties
    -------
    Écrit dans outputs_dir des fichiers :
        {doc_id}_{ocr_method}.md
    """

    # ------------------------------------------------------------------
    # 1. Normalisation / création des répertoires
    # ------------------------------------------------------------------
    preprocessed_dir = Path(preprocessed_dir)
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Dictionnaire des documents correctement prétraités.
    # Clé   : doc_id
    # Valeur: résultat complet de preprocessing_pipeline(...)
    processed_docs: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 2. Prétraitement de tous les documents à envoyer en OCR
    # ------------------------------------------------------------------
    for doc_id, doc_path in ocr_list:

        # Sous-dossier dédié à ce document dans preprocessed/
        out_dir = preprocessed_dir / doc_id

        try:
            # Prétraitement complet du document.
            # Avec la version robuste du preprocess :
            # - un PDF scanné est converti en images
            # - toutes les pages sont traitées
            # - result["pages"] contient le détail page par page
            result = preprocessing_pipeline(
                doc_path,
                output_dir=out_dir,
                dpi=dpi,
                seed=seed,
            )

            # On garde explicitement le chemin source du document,
            # utile notamment pour docling / granite_docling.
            result["doc_path"] = doc_path

            # Sécurité : on s'assure d'avoir toujours une liste de pages.
            # Si le preprocess a bien été écrit, "pages" doit toujours exister.
            if "pages" not in result or not result["pages"]:
                raise ValueError("Aucune page prétraitée n'a été produite.")

            # Pour chaque page, on choisit explicitement la meilleure image
            # d'entrée pour l'OCR :
            # 1. binarisée
            # 2. deskewed
            # 3. originale
            for page_result in result["pages"]:
                page_result["ocr_input"] = (
                    page_result.get("binarized")
                    or page_result.get("deskewed")
                    or page_result.get("original")
                )

            processed_docs[doc_id] = result

        except Exception as e:
            print(f"[Preprocessing] {doc_id}: {e}", file=sys.stderr)

    # ------------------------------------------------------------------
    # 3. OCR document par document, méthode par méthode
    # ------------------------------------------------------------------
    for tool in ocr_methods:

        # Fonction OCR associée au moteur courant
        run_fn = RUN_FN[tool]

        for doc_id, result in processed_docs.items():

            # Chemin source du document original
            doc_path = result.get("doc_path")

            # Liste des résultats page par page produits par le preprocess
            pages = result.get("pages", [])

            # Liste des blocs texte qui seront concaténés dans le .md final
            markdown_parts: list[str] = []

            # ----------------------------------------------------------
            # Cas A : moteurs capables de travailler directement sur PDF
            # ----------------------------------------------------------
            # Pour docling / granite_docling :
            # - si le document source est un PDF, on privilégie un appel direct
            #   sur le PDF natif
            # - cela évite parfois de perdre de la structure documentaire
            #   (paragraphes, tableaux, etc.)
            if tool in ("docling", "granite_docling", "surya") and doc_path is not None and doc_path.suffix.lower() == ".pdf":
                try:
                    raw = run_fn(doc_path)
                    md = normalize_to_markdown(raw, tool) if raw is not None else ""
                except Exception as e:
                    print(f"[OCR] {tool} {doc_id}: {e}", file=sys.stderr)
                    md = ""

                out_path = outputs_dir / f"{doc_id}_{tool}.md"
                out_path.write_text(md, encoding="utf-8")
                continue

            # ---------------------------------------------------------- 
            # Cas B : moteurs OCR image -> traitement page par page
            # ----------------------------------------------------------
            # C'est le cas standard pour tesseract,  doctr, etc.
            for page_idx, page_result in enumerate(pages, start=1):

                # Meilleure image prétraitée disponible pour cette page
                img_path = page_result.get("ocr_input") or page_result.get("original")

                # Si aucune image n'est disponible, on log l'erreur et on passe
                if img_path is None:
                    print(
                        f"[OCR] {tool} {doc_id} page {page_idx}: aucune image OCR disponible.",
                        file=sys.stderr,
                    )
                    page_md = ""
                else:
                    try:
                        # Appel OCR sur l'image de la page
                        raw = run_fn(img_path)

                        # Normalisation du retour OCR au format Markdown texte
                        page_md = normalize_to_markdown(raw, tool) if raw is not None else ""

                    except Exception as e:
                        print(f"[OCR] {tool} {doc_id} page {page_idx}: {e}", file=sys.stderr)
                        page_md = ""

                # ------------------------------------------------------
                # Construction d'un bloc par page dans le Markdown final
                # ------------------------------------------------------
                # On ajoute un séparateur de page explicite.
                # C'est très utile pour :
                # - le debug
                # - l'évaluation OCR
                # - la relecture métier
                markdown_parts.append(f"\n\n---\n\n# Page {page_idx}\n\n{page_md.strip()}")

            # Concaténation finale de toutes les pages du document
            final_md = "".join(markdown_parts).strip()

            # Sauvegarde du résultat OCR du document complet
            out_path = outputs_dir / f"{doc_id}_{tool}.md"

            if out_path.exists():
                continue

            out_path.write_text(final_md, encoding="utf-8")

    # ------------------------------------------------------------------
    # 4. Log final
    # ------------------------------------------------------------------
    print(f"[OCR] Terminé pour {len(processed_docs)} documents, méthodes: {ocr_methods}")

# --- Étape 6 : Rapport synthétique ---
def step6_report(
    docs: list[Path],
    docs_pdf: list[Path],
    docs_images: list[Path],
    excluded: list[Path],
    included: list[Path],
    deskewed_count: int,
    pdf_reliable_count: int,
    pdfs_need_ocr: list[Path],
    ocr_list_count: int,
    ocr_methods: list[str],
    outputs_dir: Path,
) -> None:
    """Écrit le rapport synthétique dans outputs_dir et l'affiche."""
    outputs_dir = Path(outputs_dir)
    lines = [
        "Rapport synthétique du pipeline",
        "=" * 50,
        f"Effectifs initiaux: total={len(docs)}, PDF={len(docs_pdf)}, Images={len(docs_images)}",
        f"Documents exclus (qualité <= {QUALITY_THRESHOLD}): {len(excluded)}",
        f"Documents inclus: {len(included)}",
        f"Documents deskewés: {deskewed_count}",
        f"PDF avec extraction fiable: {pdf_reliable_count}",
        f"PDF envoyés en OCR: {len(pdfs_need_ocr)}",
        f"Documents passés en OCR: {ocr_list_count}",
        f"Méthodes OCR utilisées: {ocr_methods}",
        f"Répertoire de sortie: {outputs_dir.resolve()}",
        "Format de sortie: <doc_id>_<methode>.md (PDF direct ou OCR)",
    ]
    text = "\n".join(lines)
    report_path = outputs_dir / "rapport_synthetique.txt"
    report_path.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\nRapport enregistré: {report_path}")


def run_full_pipeline(
    data_dir: Path,
    outputs_dir: Path,
    ocr_methods: list[str],
    preprocessed_dir: Path | None = None,
    dpi: int = DPI,
    seed: int = SEED,
    min_chars: int = MIN_CHARS,
    min_alpha_ratio: float = MIN_ALPHA_RATIO,
    max_patients: int | None = None,
) -> None:
    """Enchaîne les étapes 1 à 7 du pipeline complet."""

    # Normalisation des chemins
    preprocessed_dir = preprocessed_dir or (ROOT / "preprocessed")
    data_dir = Path(data_dir)
    outputs_dir = Path(outputs_dir)
    preprocessed_dir = Path(preprocessed_dir)

    # Création des dossiers de sortie s'ils n'existent pas
    outputs_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Inventaire des documents
    # ------------------------------------------------------------------
    docs, docs_pdf, docs_images = step1_inventory(
        data_dir,
        max_patients=max_patients,
    )

    if not docs:
        print("Aucun document dans data/. Fin.")
        return

    # ------------------------------------------------------------------
    # 2. Filtre qualité
    # ------------------------------------------------------------------
    included, excluded, metrics_by_path = step2_quality_filter(
        docs,
        outputs_dir,
        dpi=150,
    )

    docs_pdf_set = set(docs_pdf)
    docs_images_set = set(docs_images)

    included_pdf = [p for p in included if p in docs_pdf_set]
    included_images = [p for p in included if p in docs_images_set]

    # ------------------------------------------------------------------
    # 3. Deskew
    # ------------------------------------------------------------------
    deskewed_ids = step3_deskew(
        included,
        metrics_by_path,
        preprocessed_dir,
        outputs_dir,
        data_dir,
        dpi=dpi,
        seed=seed,
    )

    # ------------------------------------------------------------------
    # 4. Extraction PDF directe
    # ------------------------------------------------------------------
    pdfs_need_ocr, pdf_reliable_count = step4_pdf_extraction(
        included_pdf,
        outputs_dir,
        data_dir,
        min_chars=min_chars,
        min_alpha_ratio=min_alpha_ratio,
    )

    # ------------------------------------------------------------------
    # 5. Construction de la liste OCR
    # ------------------------------------------------------------------
    ocr_list: list[tuple[str, Path]] = []

    for p in included_images:
        ocr_list.append((build_doc_id(p, data_dir), p))

    for p in pdfs_need_ocr:
        ocr_list.append((build_doc_id(p, data_dir), p))

    # ------------------------------------------------------------------
    # 6. OCR
    # ------------------------------------------------------------------
    if ocr_list:
        step5_ocr(
            ocr_list=ocr_list,
            ocr_methods=ocr_methods,
            preprocessed_dir=preprocessed_dir,
            outputs_dir=outputs_dir,
            dpi=dpi,
            seed=seed,
        )

    # ------------------------------------------------------------------
    # 7. Rapport synthétique
    # ------------------------------------------------------------------
    step6_report(
        docs=docs,
        docs_pdf=docs_pdf,
        docs_images=docs_images,
        excluded=excluded,
        included=included,
        deskewed_count=len(deskewed_ids),
        pdf_reliable_count=pdf_reliable_count,
        pdfs_need_ocr=pdfs_need_ocr,
        ocr_list_count=len(ocr_list),
        ocr_methods=ocr_methods,
        outputs_dir=outputs_dir,
    )

if __name__ == "__main__":
    args = parse_args()
    ocr_methods = validate_ocr_methods(args.ocr_methods)

    run_full_pipeline(
        data_dir=args.data_dir,
        outputs_dir=args.outputs_dir,
        ocr_methods=ocr_methods,
        max_patients=args.max_patients,
    )