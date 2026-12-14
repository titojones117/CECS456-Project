# FER-2013 Emotion Recognition

This project trains a convolutional neural network in PyTorch to classify
48x48 grayscale facial expressions from the FER-2013 dataset into seven
emotion categories.

## Classes

`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, and `surprise`

## Setup

Python 3.9 or newer is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Open `CECS456_Project.ipynb` and run the cells from top to bottom. The
notebook downloads FER-2013 through `kagglehub` and automatically selects
CUDA, Apple MPS, or CPU.

For an Apple Silicon MPS run, keep `pin_memory=False` or accept that PyTorch
may ignore it. The notebook uses deterministic seeds and a fixed stratified
train/validation split.

## Training Design

- 80/20 stratified training/validation split
- Random horizontal flip and small rotation/affine augmentation for training
- Non-augmented images for validation and testing
- Batch normalization and dropout
- Weighted cross-entropy for class imbalance
- Adam with validation-accuracy learning-rate reduction
- Early stopping and the best validation checkpoint
- Confusion matrix and per-class precision/recall/F1 reporting

The notebook saves `best_fercnn.pth` after training. Run the final test
evaluation only after the checkpoint has been loaded.

## Results

Run the notebook to generate final metrics. Do not use the old test result
from an untrained model as a project result.
