# 🛰️ AeroSeg — Aerial Land Cover Segmentation Pipeline

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-FF4B4B.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**AeroSeg** is an end-to-end deep learning pipeline that bridges the gap between machine learning and geospatial analysis. It performs **semantic segmentation on satellite and aerial imagery** to classify land surface types, and automatically exports the segmented regions as **GIS-ready vector polygons** (GeoJSON/Shapefile) complete with precise area measurements.

---

## 🎥 Project Demo

> **Note to recruiters and users:** Click the image below to watch a full video walkthrough of the AeroSeg platform in action, including the interactive dashboard and real-time segmentation.

[![AeroSeg Demo Video](https://img.youtube.com/vi/CMgZzurt0eM/maxresdefault.jpg)](https://www.youtube.com/watch?v=CMgZzurt0eM)

---

## 🎯 Why AeroSeg?

This project combines a trainable segmentation pipeline with an interactive dashboard and GIS export utilities. It includes:

1. **Applied Deep Learning**: Implements a highly effective **U-Net** architecture with a **ResNet34** encoder, utilizing pre-trained ImageNet weights for robust feature extraction.
2. **Geospatial Processing (GIS)**: Goes beyond standard computer vision by converting raw raster masks into georeferenced vector polygons (`rasterio.features.shapes`), calculating actual surface areas in square meters.
3. **MLOps & Pipeline Design**: Features a highly modular codebase with separate, scalable scripts for data preparation, training, evaluation, and inference.
4. **Interactive Dashboard**: Provides a sleek, modern UI built with **Streamlit** (featuring custom HTML/CSS dashboards) that allows non-technical users to upload images, tweak transparency, filter classes, and instantly download GIS data.
5. **Engineering Practices**: Includes regression tests, GitHub Actions checks, YAML-based configuration (`config.yaml`), and mixed-precision GPU training.

---

## 🧠 System Architecture

AeroSeg's pipeline is designed for scalability and clear separation of concerns.

![AeroSeg System Architecture](architecture-diagram.png)

---

## 🌍 Land Cover Classes

The model is trained to recognize the following distinct environmental and urban classes:

| Class | RGB in Mask | Index | Description |
|---|---|---|---|
| **Urban / Impervious** | `(0, 255, 255)` | 0 | Buildings, roads, parking lots, artificial structures |
| **Agriculture** | `(255, 255, 0)` | 1 | Farms, plantations, cultivated land |
| **Rangeland** | `(255, 0, 255)` | 2 | Open terrain, scrublands, non-forest vegetation |
| **Forest / Vegetation** | `(0, 255, 0)` | 3 | Dense tree canopies, woods, forests |
| **Water** | `(0, 0, 255)` | 4 | Rivers, lakes, oceans, pools |
| **Barren Land** | `(255, 255, 255)` | 5 | Exposed soil, sand, rocks, sparse vegetation |

---

## 🚀 Quickstart Guide

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/mohitgupta2006-create/aero-space-segmentation.git
cd aero-space-segmentation

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

This project natively supports the **DeepGlobe Land Cover Classification Challenge** dataset.
1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset).
2. Unzip it directly into the `data/raw/` directory.
3. Run the automated preparation script to resize, normalize, and split the data (80/10/10 Train/Val/Test):

```bash
python data_prep.py --config config.yaml
```

Preparation searches nested dataset folders and rejects duplicate sample names,
invalid split fractions, and datasets too small to populate all three splits.
It checks that each image and mask have matching dimensions before resizing.
To prepare again with a different split or seed, choose a new `data.processed_dir`
or move the previous processed dataset first. Existing split files are protected
to avoid mixing old training samples into validation or test data. Failed image
or mask writes produce a failing command instead of a misleading success report.

### 3. Model Training (Optional)

> **Model weights are not bundled.** Train a model using the steps below, or place a compatible AeroSeg checkpoint at `checkpoints/best.pth`. ImageNet encoder weights alone do not provide a trained land-cover classifier. Checkpoint inference runs without downloading encoder weights.

If you wish to train the U-Net model from scratch, the training script automatically utilizes CUDA mixed-precision training if a GPU is available, logging metrics to `logs/metrics.csv`.

```bash
python src/train.py --config config.yaml
```

### 4. Interactive Web Dashboard

Launch the Streamlit web application to test the model interactively. The app features sample image loading, dynamic overlay filtering, and direct vector downloads.

```bash
streamlit run app.py
```

---

## 💻 CLI Inference & GeoJSON Export

You can run predictions on standalone images programmatically without launching the web UI.

```bash
python src/predict.py --image path/to/image.jpg --checkpoint checkpoints/best.pth --config config.yaml --output outputs/ --geojson --resolution 0.5
```

**Generated Assets:**
- `*_mask.png`: The raw class index mask.
- `*_overlay.png`: A beautifully blended visualization.
- `*_areas.json`: Statistical breakdown of surface areas.
- `*.geojson`: Optional polygon vectors when `--geojson` is supplied.

### Coordinate systems and area estimates

Ordinary images have no geographic location. The dashboard and CLI export polygons
in **local metre coordinates**, with `coordinate_space: "local_meters"` and
`area_is_estimated: true` in the GeoJSON. Set the ground resolution in the sidebar
or with `--resolution` to match the original image. Areas depend on this assumption.
Dashboard and CLI image loading do not retain GeoTIFF georeferencing.

For a georeferenced raster, call `mask_to_geodataframe(mask, config, transform, crs)`
with its actual affine transform and CRS. Projected areas respect CRS units;
geographic areas use geodesic measurements. `mask_to_geojson` converts located
polygons to WGS84 for GeoJSON. Filtering uses source pixel counts, and area values
are calculated before geometry simplification. Simplification tolerance is in
source coordinate units (degrees for a geographic CRS).

The dashboard's opacity and class visibility controls update the displayed and
downloaded overlay immediately. Changing the image, checkpoint, or ground
resolution clears previous results; run segmentation again for the new input.

### Development checks

Python 3.12 is used in CI. Run the regression suite without a dataset or checkpoint:

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
```

Tests cover overlays, inference dimensions and counts, coordinate systems, area
calculations, checkpoint loading, and training with fewer images than a batch.
GitHub Actions runs the suite on pushes and pull requests. DataLoader workers
default to zero for Windows compatibility; increase `training.num_workers` for
your hardware if needed.

Normalization is stored in `model.mean` and `model.std`, so checkpoint inference
does not need model-hub metadata. The defaults match ResNet34 ImageNet weights;
update both values if you train with a different normalization scheme.

### Example GIS Output (GeoJSON)

```json
{
  "type": "FeatureCollection",
  "features": [
    {
      "type": "Feature",
      "properties": {
        "class_id": 3,
        "class_name": "Forest/Vegetation",
        "area_m2": 12543.75
      },
      "geometry": {
        "type": "Polygon",
        "coordinates": [[[10.5, 20.0], [15.0, 20.0], [15.0, 25.5], [10.5, 25.5], [10.5, 20.0]]]
      }
    }
  ]
}
```

---

## 📊 Evaluation & Metrics

The pipeline evaluates model performance using standard geospatial computer vision metrics. The automated evaluation script (`src/evaluate.py`) computes:

* **mIoU (Mean Intersection over Union)**: Primary metric evaluating the spatial overlap accuracy.
* **Dice Coefficient / F1 Score**: Measures harmonic mean of precision and recall.
* **Pixel Accuracy**: Overall pixel correctness across all classes.

Evaluation updates metrics one batch at a time, keeping fixed-size confusion
statistics instead of retaining every predicted mask in memory. Unknown pixels
are excluded, and an empty or entirely unlabeled split produces a clear error.

```bash
python src/evaluate.py --config config.yaml --split test --checkpoint checkpoints/best.pth --output outputs/evaluation.json
```

The optional JSON report includes the checkpoint path, evaluated split, sample
count, class names, and all per-class and aggregate metrics for comparing runs.

---

## 🗂️ Project Structure

```text
aeroseg/
├── data/
│   ├── raw/                 # Unzipped DeepGlobe dataset
│   ├── processed/           # Processed & split tiles (train/val/test)
│   └── samples/             # Sample imagery for dashboard demo
├── checkpoints/             # Saved PyTorch model weights (.pth)
├── src/
│   ├── dataset.py           # DeepGlobe PyTorch Dataset & Albumentations pipeline
│   ├── model.py             # U-Net architecture & initialization
│   ├── train.py             # Training loop, optimizer, and loss functions
│   ├── evaluate.py          # Metric calculation and reporting
│   ├── predict.py           # Single-image inference engine
│   └── gis_export.py        # Raster-to-Vector (GeoJSON) pipeline
├── app.py                   # Streamlit Dashboard UI
├── data_prep.py             # Dataset cleaning and splitting logic
├── config.yaml              # Centralized configuration variables
└── requirements.txt         # Project dependencies
```

---

## 🛠️ Technology Stack

| Category | Technologies Used |
|---|---|
| **Deep Learning** | PyTorch, segmentation-models-pytorch |
| **Computer Vision** | OpenCV, Albumentations |
| **Geospatial / GIS** | Rasterio, GeoPandas, Shapely, Folium |
| **Web Frontend** | Streamlit, Custom HTML/CSS |
| **Data Processing** | NumPy, Pandas |

---

## 📄 License

This project is open-sourced under the MIT License. See [LICENSE](LICENSE) for details.
