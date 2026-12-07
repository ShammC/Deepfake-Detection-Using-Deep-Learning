# Deepfake Detection Using Deep Learning

## MSc Artificial Intelligence Dissertation Project

**Research title:** A Comparative Analysis of Deep Learning Architectures for Deepfake Face Detection Using FaceForensics++.

## Overview

This repository contains the notebooks, supporting Python code and presentation materials for an MSc research project on deepfake face detection. The work compares convolutional, transformer-based and hybrid deep-learning architectures for distinguishing real and manipulated facial imagery.

## Architectures studied

- ResNet50
- XceptionNet
- EfficientNet-B4
- Vision Transformer (ViT)
- Swin Transformer
- Hybrid CNN-Transformer

## Workflow

1. Extract video frames and facial regions.
2. Preprocess and organise the image data.
3. Train and evaluate the selected architectures.
4. Compare classification and performance metrics.
5. Use Grad-CAM to visualise regions influencing predictions.

## Evaluation

The notebooks discuss metrics including accuracy, precision, recall, F1-score and ROC-AUC. Model size and inference time are also considered where measured.

Do not interpret performance figures in this README as independently reproduced results. Consult the notebooks and dissertation for the reported experimental details.

## Repository layout

```text
notebooks/       Main experiment and Grad-CAM notebooks
src/             Supporting Python scripts
presentations/   Dissertation defence presentations
results/         Reserved for approved evaluation outputs
thesis/          Dissertation publication information
```

## Dataset

The project uses FaceForensics++. The dataset is not included in this repository. Access it through the dataset provider's official process and comply with its terms of use.

## Environment and dependencies

The notebooks were developed for Google Colab. Install the packages listed in `requirements.txt`. A compatible PyTorch installation should be selected for the runtime's CPU/GPU and CUDA configuration; see the official PyTorch installation selector.

## Running the notebooks

1. Clone or download this repository.
2. Obtain the FaceForensics++ dataset separately.
3. Open `notebooks/Deepfake.ipynb` in Google Colab.
4. Configure the dataset and storage paths for your environment.
5. Run the notebook cells in order.
6. For Grad-CAM analysis, open `notebooks/Deepfake_GradCAM_Colab.ipynb` and provide the trained checkpoint expected by that notebook.

The Grad-CAM notebook requires a trained Xception checkpoint named `xception.pth`; model weights are not included here.

## Author

**Shamaan Chamal**  
MSc Artificial Intelligence, Dublin Business School

## Disclaimer

This is an academic research project. Deepfake detection models can make errors; their predictions should not be treated as definitive proof that media is authentic or manipulated.
