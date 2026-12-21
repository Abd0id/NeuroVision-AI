# NeuroVision AI

Intelligent brain MRI classification with Grad-CAM visual explainability, served as a Streamlit application.

## Overview

**NeuroVision AI** is a deep-learning project that classifies brain MRI scans into four categories and shows *where* the model is looking, using Grad-CAM heatmaps. It is built to assist research and learning around brain-tumor detection from axial, coronal, and sagittal MRI scans.

### Classes

| Class | Label | Description |
|---|---|---|
| Glioma | `glioma` | Primary intra-axial brain tumor arising from glial support cells |
| Meningioma | `meningioma` | Extra-axial dural-based tumor arising from arachnoid meninges |
| Pituitary tumor | `pituitary` | Adenoma located in the sellar / suprasellar space |
| No tumor | `notumor` | Normal brain parenchyma |

## Tech stack

- **Python ≥ 3.13**, managed with [uv](https://docs.astral.sh/uv/)
- **TensorFlow / Keras** — CNN model training and inference
- **Streamlit** — interactive web application (`app.py`)
- **OpenCV, Pillow, NumPy** — image ingestion and processing
- **Pandas, Matplotlib, Seaborn, scikit-learn** — exploration and evaluation in notebooks
- **JupyterLab** — EDA, preprocessing, and training notebooks

## Project structure

```
.
├── app.py                        # Streamlit application (UI, inference, Grad-CAM, reports)
├── src/
│   └── neurovision_ai/
│       └── model_utils.py        # Model discovery/loading, preprocessing, inference, Grad-CAM
├── notebooks/
│   ├── EDA.ipynb                 # Exploratory data analysis
│   ├── preprocessing.ipynb       # Image preprocessing pipeline
│   └── model_training.ipynb      # CNN training
├── models/
│   ├── best_model.keras          # Trained model (also as SavedModel directory)
│   ├── model.keras
│   └── baseline_model.keras      # Baseline architecture for pipeline testing
├── data/
│   ├── raw/                      # Original MRI images
│   └── processed/                # Preprocessed images / sample gallery
├── pyproject.toml
└── uv.lock
```

## Getting started

### 1. Install dependencies

```bash
uv sync
```

or with pip:

```bash
pip install -e .
```

### 2. Models

The application scans the `models/` folder for serialized models (`.keras`, `.h5`, `.hdf5`, or TensorFlow SavedModel directories), e.g. `models/best_model.keras`. When several models are present, a sidebar dropdown lets you switch between them dynamically. A baseline architecture initializer (`create_and_save_baseline_model`) is included so the full pipeline can be tested before training completes.

### 3. Launch the app

```bash
uv run streamlit run app.py
```

or directly:

```bash
streamlit run app.py
```

The dashboard is then available at `http://localhost:8501`.

## Application features

1. **Model hub & hot-swapping** — automatically detects, inspects, and loads serialized models from `models/`; displays parameter metadata, file size, and architecture status.
2. **MRI ingestion** — drag-and-drop upload of MRI scans (`.png`, `.jpg`, `.jpeg`), plus a built-in sample gallery from `data/processed` and `data/raw` for one-click testing.
3. **Radiological image controls** — brightness/contrast adjustment, dark/light inversion, and Sobel edge & contour detection.
4. **Explainable AI (Grad-CAM)** — activation heatmaps showing where the network concentrated its attention, with selectable colormaps (Jet, Turbo, Viridis, Inferno), an adjustable opacity overlay, and side-by-side raw / heatmap / superimposed comparison.
5. **Diagnostic findings** — primary predicted class with confidence, probability distribution across all four classes, and a medical monograph (pathophysiology, MRI characteristics, symptoms, clinical next steps).
6. **Report export** — download assessment reports in Markdown (`.md`) or structured JSON.

## Notebooks

The modelling workflow lives in `notebooks/`: exploratory analysis (`EDA.ipynb`), image preprocessing (`preprocessing.ipynb`), and CNN training (`model_training.ipynb`), which produces the serialized models in `models/`.

## ⚠️ Medical disclaimer

*NeuroVision AI is developed for research and educational purposes only. It is not an FDA/CE-cleared diagnostic device and should never replace consultation with a board-certified radiologist or medical oncologist.*
