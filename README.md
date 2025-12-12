# PCB Defect Detection System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8+-red.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO-green.svg)](https://ultralytics.com/)
[![Google Colab](https://img.shields.io/badge/Google-Colab-orange.svg)](https://colab.research.google.com/)

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Usage Examples](#usage-examples)
- [Model Configuration](#model-configuration)
- [Defect Detection Classes](#defect-detection-classes)
- [Performance Notes](#performance-notes)
- [Contributing](#contributing)
- [License](#license)

## Overview

This Google Colab-based project implements an advanced computer vision system for automated PCB (Printed Circuit Board) defect detection using multiple machine learning approaches. The system combines Convolutional Neural Networks (CNN) and YOLO (You Only Look Once) object detection models to identify various types of defects in both bare and mounted PCBs.

The system is designed to detect manufacturing defects, component misalignments, missing components, and other quality issues that can occur during PCB assembly processes, providing automated quality control for electronics manufacturing.

## Features

### Core Functionality
- **Multi-Model Detection**: Combines CNN and YOLO models for comprehensive defect detection
- **Dual PCB Support**: Handles both bare PCBs (unmounted) and mounted PCBs (with components)
- **Google Colab Ready**: Fully configured for cloud-based execution
- **Component Classification**: Identifies specific component types and their defect states
- **File Upload Integration**: Easy image upload through Colab interface

### Defect Detection Capabilities

#### CNN Model (Mounted PCB Components)
- Corrected components (BR, IC1, IC2, R7)
- Defected bridge connections
- Misaligned integrated circuits
- Missing resistors
- Shifted components
- Color variations

#### YOLO Bare PCB Detection
- Missing holes
- Mouse bite defects
- Open circuits
- Short circuits
- Spurious copper
- Spur defects

#### YOLO Mounted PCB Detection
- Correct component placement
- Glue-related issues
- Component misalignment
- Missing components
- Resistor shifts
- General component shifts
- Upside-down components

## Tech Stack

### Core Technologies
- **Python 3.8+**: Primary programming language
- **TensorFlow 2.x**: Deep learning framework for CNN models
- **PyTorch**: Deep learning framework with CUDA support
- **Ultralytics YOLO**: State-of-the-art object detection
- **OpenCV**: Computer vision and image processing
- **Keras**: High-level neural network API

### Google Colab Environment
- **Jupyter Notebook**: Interactive development and experimentation
- **Google Colab**: Cloud-based GPU execution environment
- **NumPy**: Numerical computing
- **Matplotlib**: Data visualization
- **Pillow**: Image processing library

### Additional Dependencies
- **keras-cv**: Computer vision utilities for Keras
- **localtunnel**: Network tunneling for Colab integration
- **tqdm**: Progress bars for batch processing

## Getting Started

### Running in Google Colab

1. **Open the Notebook**: Upload `new_pr.ipynb` to Google Colab or open directly if shared
2. **Enable GPU**: Go to Runtime → Change runtime type → Hardware accelerator → GPU
3. **Run Setup Cells**: Execute the installation cells in order

#### Installation Commands (Already in Notebook)
```python
# Install required packages
!pip install -q ultralytics keras-cv opencv-python-headless pillow

# Import PyTorch
import torch

# Clone YOLOv5 repository
!git clone https://github.com/ultralytics/yolov5
%cd yolov5
!pip install -r requirements.txt

# Install localtunnel for network access
!npm install -g localtunnel
```

#### Upload Your Images
```python
from google.colab import files

# Upload PCB images for analysis
uploaded = files.upload()
print(uploaded.keys())  # List of uploaded file names
```

#### Verify Installation
```python
import torch
import tensorflow as tf
from ultralytics import YOLO
import cv2
import numpy as np

print("Installation successful!")
print(f"TensorFlow version: {tf.__version__}")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
```

## Usage Examples

### Basic Defect Detection

#### Loading and Using CNN Model
```python
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
import numpy as np

# Load pre-trained CNN model (upload your model file first)
model = load_model('your_cnn_model.h5')

# Process uploaded image
for filename in uploaded.keys():
    # Prepare image for prediction
    img = load_img(filename, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    
    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = CNN_CLASS_NAMES[np.argmax(predictions)]
    confidence = np.max(predictions)
    
    print(f"Image: {filename}")
    print(f"Detected: {predicted_class} (Confidence: {confidence:.2f})")
```

#### Using YOLO for Object Detection
```python
from ultralytics import YOLO
import cv2

# Load YOLO model (upload your model file first)
model = YOLO('your_yolo_model.pt')

# Process uploaded images
for filename in uploaded.keys():
    results = model(filename)
    
    # Extract detections
    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                class_id = int(box.cls)
                confidence = float(box.conf)
                class_name = YOLO_MOUNTED_CLASS_NAMES[class_id]
                
                print(f"Image: {filename}")
                print(f"Detected: {class_name} (Confidence: {confidence:.2f})")
```

#### Processing Multiple Uploaded Images
```python
def process_uploaded_images(model, class_names):
    """Process all uploaded images"""
    results = []
    
    for filename in uploaded.keys():
        # Load and preprocess image
        img = load_img(filename, target_size=(224, 224))
        img_array = img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        prediction = model.predict(img_array, verbose=0)
        predicted_class = class_names[np.argmax(prediction)]
        confidence = np.max(prediction)
        
        results.append({
            'image': filename,
            'prediction': predicted_class,
            'confidence': confidence
        })
    
    return results

# Usage
results = process_uploaded_images(cnn_model, CNN_CLASS_NAMES)
for result in results:
    print(f"{result['image']}: {result['prediction']} ({result['confidence']:.2f})")
```

## Model Configuration

### Required Model Files
Upload your trained model files to Google Colab:
- **CNN Model**: `.h5`or `.keras` file for component classification
- **YOLO Models**: `.pt` files for object detection

### Data Augmentation Setup
```python
from keras.models import Sequential
from keras.layers import RandomFlip
from keras_cv.layers import RandomSharpness, RandomBrightness, Resizing

# Data augmentation pipeline (already configured in notebook)
augmentation_model = Sequential([
    Resizing(224, 224),
    RandomFlip("horizontal"),
    RandomBrightness(factor=0.2),
    RandomSharpness(factor=0.2)
])
```

## Defect Detection Classes

### CNN Model Classes (Mounted PCB Components)
```python
CNN_CLASS_NAMES = [
    'Corrected_BR',      # Correctly placed bridge rectifier
    'Corrected_IC2',     # Correctly placed IC2 component
    'Corrected_R7',      # Correctly placed R7 resistor
    'Corrected_iC1',     # Correctly placed IC1 component
    'defected_BR!',      # Defected bridge rectifier
    'miss_align_ic1',    # Misaligned IC1 component
    'miss_aligned_ic2',  # Misaligned IC2 component
    'missing_R7',        # Missing R7 resistor
    'shifted_R7',        # Shifted R7 resistor
    'white_R7'           # R7 resistor with color variation
]
```

### YOLO Bare PCB Classes
```python
YOLO_BARE_CLASS_NAMES = [
    'missing_hole',      # Missing drill holes
    'mouse_bite',        # Mouse bite defects
    'open_circuit',      # Open circuit defects
    'short',             # Short circuit defects
    'spur',              # Spur defects
    'spurious_copper'    # Spurious copper defects
]
```

### YOLO Mounted PCB Classes
```python
YOLO_MOUNTED_CLASS_NAMES = [
    'correct',           # Correctly placed components
    'glue',              # Glue-related issues
    'missalign',         # Misaligned components
    'missing',           # Missing components
    'r_shift',           # Resistor shift defects
    'shifted',           # General component shifts
    'upsidedown'         # Upside-down components
]
```

## Model Input/Output Specifications

### CNN Model Requirements
- **Input Format**: RGB images, 224x224 pixels
- **Preprocessing**: Normalized to [0, 1] range
- **Output**: Probability distribution over 10 defect classes
- **Supported Formats**: JPG, PNG, BMP

### YOLO Model Requirements  
- **Input Format**: RGB images (variable size, auto-resized)
- **Output**: Bounding boxes with class predictions and confidence scores
- **Supported Formats**: JPG, PNG, BMP

### Image Upload Guidelines
- Use high-quality PCB images for best results
- Ensure good lighting and minimal shadows
- Images should clearly show PCB components
- Multiple images can be uploaded simultaneously

## Performance Notes

### Google Colab Optimization
- **GPU Acceleration**: Enable GPU runtime for faster inference
- **Memory Management**: Colab provides up to 12GB RAM
- **Batch Processing**: Process multiple uploaded images efficiently
- **Model Loading**: Keep models loaded in memory for repeated use






---

**Note**: This is a Google Colab-based project designed for PCB defect detection research and development. The notebook contains all necessary setup and execution code for immediate use in the Colab environment.