# FER-2013 Emotion Recognition

This project fine-tunes a pretrained ResNet-18 in PyTorch to classify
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
notebook downloads FER-2013 through `kagglehub` and pretrained ImageNet
weights through torchvision, and automatically selects CUDA, Apple MPS,
or CPU. ResNet-18 is more computationally demanding than the original CNN;
reduce the batch sizes if memory is insufficient.

For an Apple Silicon MPS run, keep `pin_memory=False` or accept that PyTorch
may ignore it. The notebook uses deterministic seeds and a fixed stratified
train/validation split.

## Training Design

- 80/20 stratified training/validation split
- Three-channel 224x224 inputs with ImageNet normalization
- Random horizontal flip and small rotation for training
- Non-augmented images for validation and testing
- Pretrained ResNet-18 with unweighted cross-entropy
- AdamW with separate backbone and classifier learning rates
- Validation-accuracy learning-rate reduction
- Early stopping and the best validation checkpoint
- Confusion matrix and per-class precision/recall/F1 reporting

The notebook saves `best_resnet18.pth` after training, leaving any previous
`best_fercnn.pth` checkpoint untouched. Run the final test
evaluation only after the checkpoint has been loaded.

## Results

Run the notebook to generate final metrics for the new model. A higher
accuracy is not guaranteed; compare experiments on the validation split.
