# OCR Benchmark — Extraction Structurée de Documents Médicaux

## Présentation

Ce dépôt contient un **pipeline de traitement documentaire** ainsi qu’un **benchmark scientifique** pour l’extraction de texte et de structure à partir de **documents médicaux numérisés**.

Le projet évalue plusieurs **moteurs OCR open source** afin d’identifier les méthodes les plus fiables pour transformer des documents médicaux non structurés en **données textuelles exploitables**.

Ce travail s’inscrit dans le cadre :

- d’un **projet de structuration documentaire appliqué à des documents médicaux**
- d’un **mémoire de Master en Data Science (ENSAI)**

L’objectif est de développer une approche **reproductible et comparative** permettant d’identifier les méthodes les plus adaptées au traitement automatique de documents médicaux.

---

# Approche générale

Le pipeline suit une approche hybride combinant :

1. **Extraction directe du texte des PDF** lorsque celui-ci est disponible  
2. **Reconnaissance optique de caractères (OCR)** pour les documents scannés  

---

## Schéma du pipeline

```mermaid
flowchart TD
    A[Documents médicaux en entrée<br/>PDF natifs / PDF scannés / images] --> B[Inventaire des documents]
    B --> C[Analyse de la qualité des scans]
    C --> D[Prétraitement<br/>deskew / normalisation]

    D --> E{Texte natif exploitable<br/>dans le PDF ?}

    E -- Oui --> F[Extraction directe PDF]
    F --> F1[PyPDF2]
    F --> F2[pymupdf4llm]
    F --> F3[markitdown]
    F1 --> G[Comparaison des extractions]
    F2 --> G
    F3 --> G
    G --> H[Sélection de la meilleure extraction]

    E -- Non --> I[Pipeline OCR]
    I --> I1[Tesseract]
    I --> I2[EasyOCR]
    I --> I3[docTR]
    I --> I4[Docling]
    I --> I5[Granite-Docling]
    I1 --> J[Normalisation des sorties]
    I2 --> J
    I3 --> J
    I4 --> J
    I5 --> J

    H --> K[Export unifié en Markdown]
    J --> K

    K --> L[Évaluation quantitative]
    L --> L1[CER]
    L --> L2[WER]
    L --> L3[TEDS]
    L --> L4[Layout F1]

    K --> M[Résultats finaux]
    M --> M1[outputs/]
    M --> M2[results/]
```

Ce schéma résume la logique du pipeline : les documents sont d’abord analysés et prétraités, puis orientés soit vers une extraction directe du texte des PDF, soit vers une étape OCR lorsque le texte n’est pas exploitable. Les sorties sont ensuite normalisées, exportées dans un format homogène, puis évaluées quantitativement.

---

# Extraction directe de PDF

Trois méthodes sont utilisées pour extraire directement le texte des PDF :

- **PyPDF2**
- **pymupdf4llm**
- **markitdown**

Pour chaque document, les extractions sont comparées et la méthode produisant l’extraction **la plus fiable et la plus complète** est retenue.

---

# Moteurs OCR évalués

Lorsque les documents ne contiennent pas de texte exploitable, les moteurs OCR suivants sont utilisés :

- **Tesseract**
- **EasyOCR**
- **docTR**
- **Docling**
- **Granite-Docling**

Les résultats sont normalisés et exportés en **Markdown**, ce qui permet une comparaison homogène entre les différentes méthodes.

---

# Contraintes et principes du projet

## Exécution locale

Le pipeline fonctionne **entièrement en local** :

- aucune API externe
- aucune transmission de documents
- aucun stockage cloud

Cette architecture permet une utilisation dans des environnements manipulant des **données sensibles**, notamment dans le domaine de la santé.

---

## Reproductibilité

Le projet vise une **reproductibilité complète des expériences** :

- dépendances gérées avec **Poetry**
- versions figées via `poetry.lock`
- pipeline automatisé
- seed globale pour les expérimentations

---

# Prérequis matériels

| Ressource | Minimum | Recommandé |
|-----------|--------|-------------|
| CPU | 4 cœurs | 8+ cœurs |
| RAM | 16 GB | 32 GB |
| GPU | Optionnel | NVIDIA 8 GB VRAM ou plus |
| Stockage | 10 GB | 20 GB |

Un GPU n’est pas nécessaire mais peut accélérer certains moteurs OCR.

---

# Installation

## 1. Cloner le dépôt

```bash
git clone <repo_url>
cd ocr_icb
```

---

## 2. Installer Poetry

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

---

## 3. Installer les dépendances

```bash
poetry install
```

Le projet nécessite **Python 3.11 ou supérieur**.

Un fichier `requirements.txt` est également fourni pour une installation avec `pip` :

```bash
pip install -r requirements.txt
```

---

# Installation de Tesseract

Tesseract doit être installé **au niveau du système**.

## macOS (Homebrew)

```bash
brew install tesseract
brew install tesseract-lang
```

## Linux (Ubuntu / Debian)

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-fra
```

---

## Vérification de l’installation

```bash
tesseract --version
tesseract --list-langs
```

---

# Lancer le pipeline

Depuis la racine du projet :

```bash
poetry run python run_pipeline.py
```

Le pipeline exécute les étapes suivantes :

- Inventaire des documents  
- Analyse de la qualité des scans  
- Correction d’orientation des documents (deskew)  
- Extraction directe du texte des PDF  
- OCR des documents scannés  
- Génération d’un rapport synthétique  

Les résultats sont enregistrés dans le dossier **outputs/**.

---

# Arguments optionnels

```bash
poetry run python run_pipeline.py \
    --data-dir data \
    --outputs-dir outputs \
    --ocr-methods tesseract easyocr
```

### Options disponibles

- `--data-dir` : répertoire contenant les documents  
- `--outputs-dir` : répertoire de sortie  
- `--ocr-methods` : moteurs OCR à utiliser  

---

# Structure du projet

```
ocr_icb/
│
├── data/                 # Documents sources (non versionnés)
├── preprocessed/         # Documents préparés pour l’OCR
├── outputs/              # Résultats du pipeline
│
├── results/              # Résultats du benchmark
│   ├── pdf_direct_extraction/
│   └── ocr_extraction/
│
├── ground_truth/         # Vérités terrain pour l’évaluation
│
├── src/
│   ├── preprocessing.py
│   ├── pdf_extraction.py
│   ├── runners.py
│   ├── metrics.py
│   ├── exporters.py
│   └── visualization.py
│
├── run_pipeline.py
├── benchmark.ipynb
├── pyproject.toml
├── poetry.lock
└── README.md
```

---

# Vérité terrain (Ground Truth)

Pour l’évaluation quantitative, une vérité terrain peut être définie pour chaque document :

```
ground_truth/{doc_id}/
```

Contenant :

- `text.txt` : transcription brute du document  
- `structure.json` : annotation des blocs de texte  
- `tables.html` : structure des tableaux (optionnel)

Ces annotations permettent de calculer :

- **CER (Character Error Rate)**
- **WER (Word Error Rate)**
- **TEDS** (structure des tableaux)
- **Layout F1**

---

# Résolution des problèmes courants

## Incompatibilité numpy / scikit-image

Erreur :

```
ValueError: numpy.dtype size changed
```

Solution :

```bash
poetry run pip install --force-reinstall --no-cache-dir scikit-image
```

---

## Tesseract introuvable

Vérifier l’installation système :

```bash
tesseract --version
```

---

## Conflits de dépendances

Mettre à jour les contraintes dans `pyproject.toml` :

```toml
markitdown[pdf] = "^0.1.0"
numpy = ">=1.26,<3"
```

---

# Reproductibilité

Les expériences sont reproductibles grâce à :

- une **seed globale** (`GLOBAL_SEED = 42`)
- un **environnement figé** via `poetry.lock`
- un **pipeline automatisé**

---

# Usage prévu

Ce dépôt est destiné à :

- la reproduction d’un pipeline d’extraction documentaire en local
- l’évaluation comparative de moteurs OCR open source
- l’expérimentation méthodologique sur des documents non publics
- la documentation d’un travail académique et appliqué

Il n’a pas vocation à fournir un **jeu de données médicales ouvert**.

---

# Données non incluses dans le dépôt

Ce dépôt public diffuse exclusivement :

- le code source
- la méthodologie expérimentale
- la structure du pipeline
- les scripts d’évaluation
- la documentation du projet

Les éléments suivants **ne sont pas inclus** :

- documents médicaux réels
- scans ou PDF de patients
- annotations issues de dossiers cliniques
- sorties OCR contenant du texte clinique
- exports intermédiaires
- fichiers de configuration locaux ou secrets

Les répertoires suivants sont exclus du versionnement Git :

- `data/`
- `ground_truth/`
- `preprocessed/`
- `outputs/`
- `results/`

---

# Confidentialité des données et RGPD

Le projet est conçu pour être exécuté exclusivement sur des données **locales**, dans un environnement maîtrisé.

Aucune donnée médicale réelle n’est distribuée dans ce dépôt.

Les éventuels exemples associés au projet doivent être :

- soit **synthétiques**
- soit **vides**
- soit **anonymisés de manière irréversible**

Avant toute diffusion publique d’un dérivé du projet, il convient de vérifier que :

- aucun fichier ne contient de donnée de santé identifiable
- aucun notebook ne conserve de sortie sensible
- aucun export OCR ne contient de texte issu de documents réels
- aucun chemin interne ou secret technique n’est exposé

Ce dépôt a vocation à partager une **méthodologie reproductible**, et non des données cliniques.

---

# Avertissement

Ce projet ne constitue pas, à lui seul, une garantie de conformité réglementaire.

Son utilisation doit s’inscrire dans le cadre des politiques de sécurité, de gouvernance des données et de conformité applicables à l’organisation concernée.

---

# Licence

La licence du projet est à définir.

---

# Citation

Si vous utilisez ce projet dans un travail académique :

```bibtex
@misc{ocr-benchmark-medical,
  title = {OCR Benchmark — Extraction structurée de documents médicaux},
  year = {2025},
  author = {Estelle Danielle Fingoue}
}
```