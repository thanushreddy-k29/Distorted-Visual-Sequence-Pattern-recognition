# Lightweight CAPTCHA Solver

A high-performance, efficient deep learning pipeline for solving 6-character alphanumeric CAPTCHAs. This project moves away from heavy transformer-based backbones (like DINOv2) in favor of a **custom lightweight CNN**, significantly reducing parameter count (~1.5M parameters) while maintaining accuracy and enabling faster training.

## Features
* **Custom CNN Architecture**: Implements a feature-extractor using `ConvBlock` modules with Global Average Pooling (GAP) for spatial reduction.
* **Multi-Head Classification**: Utilizes a `ModuleList` of MLP heads to perform character-wise classification in parallel.
* **Optimized Training**: Includes `AdamW` optimizer with a cosine decay learning rate scheduler and warm-up.
* **Data Augmentation**: Robust pipeline to handle noise, including random rotations, color jitter, and perspective transforms.
* **Early Stopping**: Automatically halts training to prevent overfitting.

## Project Structure
* `model.py`: The complete end-to-end training and inference script.
* `predict.py`: Standalone inference script for processing new images.
* `cig_ps/`: Directory containing your CAPTCHA images and labels.
* `checkpoints/`: Directory where the best model weights (`best_cnn_captcha.pt`) are saved.

## Requirements
To run this project, you will need `torch`, `torchvision`, `pandas`, and `pillow`.

```bash
pip install torch torchvision pandas pillow
