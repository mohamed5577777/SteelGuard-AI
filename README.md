# SteelGuard AI

An academic web application for six-class steel surface defect classification using a trained ResNet18 model and Grad-CAM visualization.

## Features
- Single-image and batch image upload
- ResNet18 inference and class probabilities
- Grad-CAM visual explanation
- Model report, confusion matrix and training curves
- CSV export of the current session's predictions

## Project structure
```text
SteelGuard-AI/
├── app.py
├── requirements.txt
├── README.md
└── outputs/
    ├── best_model.pt       # Add the trained checkpoint before deployment
    ├── classes.json
    ├── report.txt
    ├── confusion_matrix.png
    └── training_curves.png
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

The app expects the trained checkpoint at `outputs/best_model.pt`. The checkpoint is intentionally not included in this source bundle because GitHub's browser upload has a per-file size limit; add it using the separate large-file step in the deployment instructions.

## Model scope
The classifier predicts one of six labels: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches. It is an educational prototype, not a certified industrial inspection system.
