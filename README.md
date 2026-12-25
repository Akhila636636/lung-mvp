# Lung CT Nodule Risk Prototype

A research prototype that loads a lung CT scan (`.mhd` format), highlights dense regions that could be nodules, and gives a risk score from a small 3D neural network. It has a Streamlit interface with an interactive 3D view.

> **Not for clinical use.** This is a student/research prototype. Its model is small and its nodule detection is a simple intensity threshold. Do not use it to make medical decisions.

## What it does

1. **Loads a CT volume** with SimpleITK and clips intensities to the lung window (-1000 to 400 HU), then scales them to 0–1.
2. **Scores risk.** A 3D CNN (`model/model.py`) takes a 64×64×64 patch from the center of the scan and returns a probability. The app labels it *Low* (< 0.3), *Medium* (0.3–0.7), or *High* (≥ 0.7).
3. **Highlights candidate nodules** by thresholding dense voxels, then keeping connected regions above a minimum size (`inference/predict.py`).
4. **Shows the result** in a Streamlit app (`ui/app.py`) with a risk metric, an interactive 3D plot, and sliders for detection sensitivity and minimum nodule size.

## Project layout

```
inference/   prediction pipeline (predict.py) and tests
model/       3D CNN definition, training script, saved weights
preprocessing/  preprocessing code and annotations.csv
shared/      utility functions
ui/app.py    Streamlit web interface
```

## Setup

```bash
pip install -r requirements.txt
streamlit run ui/app.py
```

## Known limitations

- The prediction code currently reads a fixed file, `test_scan/scan.mhd`, instead of the file you upload in the interface. Fix this before relying on the uploaded scan.
- The model is a small network trained on a limited set of data. Its probabilities have not been validated for clinical use.
- Nodule detection is threshold-based, not a trained detector.

## Data

The project uses CT scans in `.mhd` format with annotations in `preprocessing/annotations.csv`. Check the dataset's license before reusing its data.
