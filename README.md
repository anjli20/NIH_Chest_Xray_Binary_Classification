# NIH Chest X-Ray Classification with TensorFlow

A transfer learning pipeline for binary classification of chest X-ray images using the
NIH ChestX-ray14 dataset. The model is configurable for any of the 14 pathology findings
in the dataset — demonstrated here for Cardiomegaly detection. Built in TensorFlow with
EfficientNetB0 as the backbone, trained and evaluated in Google Colab with GPU acceleration.

## Problem Statement

Given a frontal chest X-ray image, predict whether a specific pathological finding
(e.g. Cardiomegaly, Atelectasis, Effusion) is present or absent. The model is evaluated
using clinical-grade metrics: AUC, sensitivity, specificity, PPV, NPV, and calibration.

## Dataset

- Source: NIH ChestX-ray14 dataset via HuggingFace
- URL: https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset
- Total images: 147,119 chest X-ray PNG files across 12 zip archives (~45 GB)
- Labels: 14 pathology findings per image, stored in Data_Entry_2017_v2020.csv
- Task: Binary classification — finding present (1) vs No Finding (0)
- Balanced dataset: 2,776 positive + 2,776 negative = 5,552 total samples
- Unique patients: 3,817

The downloader includes resume support and automatic retry with exponential backoff
to handle large file downloads robustly in Colab.

## Pipeline Overview

1. Robust download of metadata CSVs and all 12 image archives with resume and retry logic
2. Zip integrity validation and extraction of all PNG images
3. Build a balanced binary dataset — positive class vs exact No Finding negatives
4. Patient-level train/validation split using GroupShuffleSplit (no patient leakage)
5. tf.data pipeline with per-image normalisation and light augmentation
6. Transfer learning — EfficientNetB0 frozen backbone + custom classification head
7. Initial training of the head (5 epochs)
8. Fine-tuning of the top 30% of backbone layers (5 epochs)
9. Threshold selection using Youden's J statistic on the ROC curve
10. Full clinical evaluation and calibration analysis
11. Single-image prediction helper function
12. Export and save trained model

## Model Architecture

```
Input: (224, 224, 3)
        |
EfficientNetB0 (pretrained on ImageNet, frozen in phase 1)
        |
GlobalAveragePooling2D
        |
Dropout (0.3)
        |
Dense (1 unit, Sigmoid, float32)
        |
Output: probability of finding present
```

## Tech Stack

| Library | Purpose |
|---|---|
| TensorFlow / Keras | Model building, training, and export |
| EfficientNetB0 | ImageNet pretrained backbone |
| scikit-learn | GroupShuffleSplit, ROC AUC, calibration, confusion matrix |
| pandas / numpy | Data loading and preprocessing |
| matplotlib / PIL | Visualisation and image display |
| requests | Robust dataset download with resume support |
