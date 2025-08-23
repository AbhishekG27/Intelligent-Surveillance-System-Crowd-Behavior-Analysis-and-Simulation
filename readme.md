# Intelligent-Surveillance-System-Crowd-Behavior-Analysis-and-Simulation

## Team Members
- Venkat Chaitanya Reddy
- Tanmayee KM
- Abhishek G

# Crowd Analysis Dashboard

A comprehensive web application for crowd density analysis, anomaly detection, and crowd pattern prediction using deep learning models.

## Overview

This project combines multiple deep learning models to analyze crowd patterns in images and videos. The system provides:
- Real-time crowd density classification
- Anomaly detection in crowd scenes
- Future crowd pattern prediction
- Synthetic crowd image generation

## Features

### 1. Crowd Density Classification
- Real-time classification into Low, Medium, and High density
- Support for image upload, video upload, and live camera feed
- Based on EfficientNet-B0 architecture
- Trained on 35,000 crowd and traffic images
- Real-time visualization of confidence scores

### 2. Anomaly Detection
- VAE-based crowd anomaly detection
- Interactive threshold adjustment
- Heatmap visualization of anomalous regions
- Latent space visualization
- Processing time metrics

### 3. LSTM-based Pattern Prediction
- Sequence-based crowd pattern prediction
- Processes 5 consecutive frames to predict the next frame
- Combined ResNet18 + LSTM architecture
- Confidence scoring for predictions

### 4. GAN Image Generation
- DCGAN architecture for synthetic crowd image generation
- Separate models for Low, Medium, and High density scenarios
- Controllable generation parameters (seed, number of images)
- Real-time preview of generated images

## Technical Architecture

### Models

#### 1. Density Classification (EfficientNet-B0)
- Pre-trained on ImageNet
- Modified classifier for 3-class output
- Input size: 224×224 pixels
- Training: 50 epochs with early stopping
- Optimizer: Adam with weight decay

#### 2. Anomaly Detection (VAE)
- Latent dimension: 128
- Input size: 128×128 pixels (RGB)
- Encoder: 4 convolutional layers
- Decoder: 4 transposed convolutional layers
- Anomaly scoring using reconstruction error

#### 3. Pattern Prediction (LSTM)
- Feature Extractor: ResNet18
- LSTM: 2 layers, 256 hidden units
- Sequence length: 5 frames
- Dropout rate: 0.5
- Input size: 224×224 pixels

#### 4. Image Generation (DCGAN)
- Generator: 17 layers with transposed convolutions
- Discriminator: 15 layers with conventional convolutions
- Output size: 128×128 pixels (RGB)
- Activation: ReLU (Generator), LeakyReLU (Discriminator)

## Installation

```bash
# Clone the repository
git clone [repository-url]

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Run the application
python app.py
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Flask
- OpenCV
- PIL
- NumPy
- Matplotlib
- transformers

## Model Weights

Download the pre-trained model weights:
- `efficinet.pth` - Crowd density classifier
- `vae_crowd.pth` - Anomaly detection VAE
- `best_lstm_traffic_model.pth` - LSTM prediction model
- `cgan_crowd_generator.pth` - Low density GAN
- `all_traffic_gan_epoch_720.pth` - Medium/High density GAN

Place them in the appropriate directories as specified in the code.

## Usage

1. Start the Flask server:
   ```bash
   python app.py
   ```

2. Access the web interface at `http://localhost:5000`

3. Available features:
   - Upload images for density classification
   - Use webcam for real-time analysis
   - Upload video files for continuous analysis
   - Generate synthetic crowd images
   - Predict future crowd patterns

## Dataset

The models were trained on a combined dataset of:
- Crowd scenes: Various density levels
- Traffic scenes: Different congestion patterns
- Total images: 35,000
- Split: 80% training, 20% validation

