# VisionNet

A PyTorch Convolutional Neural Network (CNN) trained on **Fashion-MNIST** with data augmentation, validation loss monitoring, early stopping, and full classification metrics.

## Architecture (`model.py`)
- 3 Convolutional blocks (`Conv2d` → `BatchNorm2d` → `ReLU` → `MaxPool2d`, channels `16 → 32 → 64`)
- Fully connected head (`Flatten` → `Dropout` → `Linear(64)` → `ReLU` → `Dropout` → `Linear(10)`)

## Features (`train.py`)
- **Dataset:** Fashion-MNIST (`50,000` train / `10,000` validation / `10,000` test)
- **Data Augmentation:** Random horizontal flip, random rotation (`±10°`), and random zoom (`0.9x–1.1x`)
- **Training & Regularization:** Minimum 10 epochs (up to 12), validation loss monitoring, early stopping (`patience=3`), BatchNorm, and Dropout
- **Evaluation:** Saves `outputs/best_model.pt`, `outputs/classification_report.txt` (precision, recall, F1-score), and `outputs/confusion_matrix.png`

## Run
```bash
pip install -r requirements.txt
python train.py
```

## Results
- **Test Accuracy (10,000 images):** `90.43%` (Macro F1: `0.9036`, best validation epoch 11)
- See `outputs/classification_report.txt` and `outputs/confusion_matrix.png`.

![Confusion Matrix](outputs/confusion_matrix.png)
