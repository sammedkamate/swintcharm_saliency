# SwinT-ChARM: Transformer-Based Video Compression with Human Attention

This repository contains an implementation of SwinT-ChARM, a transformer-based video compression model that incorporates human visual attention (saliency maps) for improved compression efficiency.

## Overview

SwinT-ChARM is based on the SwinT-ChARM model published in "Transformer-Based Transform Coding" (ICLR 2022) by Y. Zhu, Y. Yang, and T. Cohen. This implementation extends the original work to support video compression with human attention guidance using saliency maps.


- **Transformer-based compression**: Uses Swin Transformer blocks for analysis and synthesis transforms
- **Human attention integration**: Incorporates saliency maps to guide the compression process
- **Rate-distortion optimization**: Implements learned entropy models with channel-wise autoregressive coding

## Requirements

- Python 3.8+
- TensorFlow 2.x
- TensorFlow Compression 2.x
- OpenCV (cv2)
- NumPy

Install dependencies:

```bash
pip install tensorflow tensorflow-compression opencv-python numpy absl-py
```

### Training

#### Training with Video Data and Saliency Maps

To train the model with video frames and corresponding saliency maps:

```bash
python zyc2022.py --verbose \
  --model_path ./models/my_model \
  train \
  --lambda 0.003 \
  --epochs 100 \
  --steps_per_epoch 1000 \
  --batchsize 8 \
  --train_path ./checkpoints \
  --train_glob "/path/to/training/data"
```

### Compression

To compress an image:

```bash
python zyc2022.py --verbose \
  --model_path ./models/my_model \
  compress \
  input_image.png \
  compressed_output.tfci
```

### Decompression

To decompress an image:

```bash
python zyc2022.py --verbose \
  --model_path ./models/my_model \
  decompress \
  compressed_output.tfci \
  reconstructed_image.png
```

## Evaluation

Use the evaluation script to test model performance:

```bash
python evaluate.py
```
