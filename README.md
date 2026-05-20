# Pneumonia Classifier Web UI

A Flask web application for classifying chest X-ray images as Normal or Pneumonia using a ResNet18 deep learning model.

## Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

The application will start on `http://localhost:5000`

### 3. Usage
- Open your browser and navigate to `http://localhost:5000`
- Upload a chest X-ray image (PNG, JPG, GIF, or BMP format)
- Wait for the model to analyze the image
- View the classification result and probability scores

## Features
- **Drag & Drop Upload**: Simply drag an image onto the upload area
- **Real-time Classification**: Fast inference with ResNet18 model
- **Probability Visualization**: See confidence scores for both classes
- **Responsive Design**: Works on desktop, tablet, and mobile devices
- **Error Handling**: Clear error messages for invalid inputs

## Model Details
- **Architecture**: ResNet18 (pretrained on ImageNet)
- **Classes**: Normal, Pneumonia
- **Input Size**: 224×224 RGB images
- **Framework**: PyTorch
- **Device**: Automatically uses GPU if available, falls back to CPU

## Supported Image Formats
- PNG
- JPG/JPEG
- GIF
- BMP
- Maximum file size: 16MB

## Notes
- The model is loaded on startup from `model/Pneumonia_Classifier.pth`
- CUDA GPU support is automatic if PyTorch is built with CUDA
- For production use, consider using Gunicorn instead of the Flask development server
