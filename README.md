# Crack-Segmenter: Self-Supervised Multi-Scale Transformer with Attention-Guided Fusion for Efficient Crack Detection

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.1016/j.conbuildmat.2025.141583-blue)](https://doi.org/10.1016/j.autcon.2025.106591)

Crack-Segmenter is a fully self-supervised segmentation framework for pavement crack detection. It integrates a Scale-Adaptive Embedder, Directional Attention Transformer, and Attention-Guided Fusion to capture multi-scale features, preserve linear crack continuity, and adaptively fuse representations. Trained with cross-scale consistency losses, it requires no annotations. Evaluated on ten public datasets, Crack-Segmenter outperforms thirteen supervised baselines on mIoU, Dice, XOR, and Hamming Distance, establishing a scalable annotation-free approach for automated pavement monitoring.


## 📋 Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Training](#training)
- [License](#license)

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- PyTorch 1.9+
- CUDA (for GPU training)

### Install Dependencies

```bash
# Clone the repository
git clone https://github.com/Blessing988/Crack-Segmenter.git
cd Crack-Segmenter

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### Requirements

```bash
pip install torch torchvision
pip install segmentation-models-pytorch
pip install albumentations
pip install opencv-python
pip install tqdm
pip install pyyaml
pip install einops
pip install scikit-image
```

## 🚀 Quick Start

### 1. Basic Training

```bash
# Train with default configuration
python train.py

To train with a custom configuration, modify the config.yaml file
```


### 2. Baseline Model Training

```bash
# Set baseline=True in config.yaml and specify architecture
python train.py
```

## ⚙️ Configuration

The framework uses YAML configuration files for easy parameter management. Key configuration options:

### Model Configuration

```yaml
model:
  num_classes: 1
  nChannel: 100
  backbone: resnet18
  pretrained: True
  architecture: Crack-Segmenter  # or UNet, FCN, DeepLabV3+
  use_dice: True
  use_bce: True
  baseline: False  # Set to True for baseline models
```

### Baseline Models
```yaml
- FCN
- Segformer
- PSPNet
- Linknet
- FPN
- PAN
- UPerNet
- MAnet
- Unet
- UnetPlusPlus
- DeepLabV3
- DeepLabV3Plus
- CrackFormer
```

### Training Configuration

```yaml
training:
  batch_size: 4
  num_epochs: 1000
  learning_rate: 0.0001
  weight_decay: 0.00001
  early_stopping_patience: 100
```

### Dataset Configuration

```yaml
data:
  image_size: 448
  root_dir: '/path/to/datasets'
  dataset_name: 'cracktree200'  # cracktree200, CFD, forest, GAPS_384, CRACK500, DeepCrack ,..
  num_workers: 4
  mask_ext: '.png'
```

## 🏗️ Architecture

### CrackSegmenter (Multi-Scale Transformer)

The proposed architecture consists of three main components:

1. **Scale-Adaptive Embedder (SAE)**: Multi-scale patch embeddings for capturing features at different resolutions
2. **Attention-Guided Fusion (AGF)**: Attention mechanism for intelligent feature fusion
3. **Directional Attention Transformer (DAT)**: Preserves elongated crack geometry

## 📊 Datasets

### Supported Datasets

The framework supports the following crack segmentation datasets:

- **CrackTree200**: Road crack dataset
- **CFD**: Crack Forest dataset
- **CRACK500**: Large-scale pavement crack dataset
- **Volker**: Concrete facade crack dataset
- **GAPS384**: German asphalt pavement dataset
- **Sylvie**: Pavement crack dataset
- **Rissbilder**: Architectural crack dataset
- **Forest**: Asphalt pavement crack dataset
- **Eugen_Miller**: Tunnel crack dataset
- **DeepCrack**: Pavement and stone crack dataset

#### Download and Preparation

- Download the datasets from the provided Google Drive link: [Google Drive](https://drive.google.com/file/d/1xrOqv0-3uMHjZyEUrerOYiYXW_E8SUMP/view).
- Extract them into the `datasets/` directory, using one subfolder per dataset (e.g., `datasets/cracktree200`, `datasets/CFD`, `datasets/forest`, `datasets/GAPS_384`). Ensure each dataset follows the structure shown below.

### Custom Dataset Format

```
dataset/
├── images/
│   ├── train/
│   ├── val/
│  
└── masks/
    ├── train/
    ├── val/
```

## 🎯 Training

### Training Modes

1. **Baseline Training**: Set `baseline: True` in config
2. **CrackSegmenter Training**: Set `baseline: False` and choose architecture
3. **Ablation Studies**: Use `train_ablation.py` for component analysis

### Training Commands

```bash
# Standard training
python train.py

# Ablation study
python train_ablation.py
```
---
## 📝 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{Crack_Segmenter,
title = {Self-supervised multi-scale transformer with Attention-Guided Fusion for efficient crack detection},
journal = {Automation in Construction},
volume = {181},
pages = {106591},
year = {2026},
issn = {0926-5805},
doi = {https://doi.org/10.1016/j.autcon.2025.106591},
url = {https://www.sciencedirect.com/science/article/pii/S0926580525006314},
author = {Blessing {Agyei Kyem} and Joshua Kofi Asamoah and Eugene Denteh and Andrews Danyo and Armstrong Aboah},
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
## 🙏 Acknowledgments

- [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch) for baseline implementations