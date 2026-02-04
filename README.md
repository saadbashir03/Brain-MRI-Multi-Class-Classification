# Brain MRI Tumor Classification using Deep Learning

A complete deep learning pipeline for multi-class classification of brain MRI images using Convolutional Neural Networks (CNN) with Transfer Learning.

## Project Overview

This project implements an automated brain tumor classification system that can identify and classify brain MRI scans into four categories:

- **Glioma** - A type of tumor that occurs in the brain and spinal cord
- **Meningioma** - A tumor that arises from the meninges (membranes surrounding the brain)
- **Pituitary Tumor** - Abnormal growths that develop in the pituitary gland
- **No Tumor** - Healthy brain scans with no detectable tumor

## Model Architecture

The model leverages **Transfer Learning** with pre-trained ImageNet weights for efficient feature extraction:

- **Base Model**: EfficientNetB0 (also supports ResNet50 and VGG16)
- **Input Size**: 224 x 224 x 3 (RGB images)
- **Architecture**:
  - Pre-trained EfficientNetB0 backbone (frozen weights)
  - Global Average Pooling
  - Dropout (0.3) for regularization
  - Dense layer (128 units, ReLU activation)
  - Dropout (0.3)
  - Output layer (4 units, Softmax activation)
- **Total Parameters**: ~4.2M (164K trainable)

## Dataset

The dataset consists of brain MRI images organized into Training and Testing sets:

| Split | Images | Purpose |
|-------|--------|---------|
| Training | 4,659 | Model training |
| Validation | 1,053 | Hyperparameter tuning |
| Testing | 1,311 | Final evaluation |
| **Total** | **7,023** | - |

### Data Distribution by Class

| Class | Training + Val | Testing |
|-------|---------------|---------|
| Glioma | ~1,321 | 300 |
| Meningioma | ~1,339 | 306 |
| No Tumor | ~1,595 | 405 |
| Pituitary | ~1,457 | 300 |

## Training Configuration

- **Optimizer**: Adam (initial learning rate: 1e-3)
- **Loss Function**: Categorical Cross-Entropy
- **Epochs**: 40
- **Batch Size**: 32
- **Learning Rate Schedule**: ReduceLROnPlateau (factor=0.5, patience=3)
- **Early Stopping**: Patience of 10 epochs

### Data Augmentation

Mild augmentation techniques applied during training:
- Random horizontal flip
- Random rotation (±5%)
- Random zoom (±5%)
- Random translation (±5%)
- Random contrast adjustment (±5%)

## Results

### Test Set Performance

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | **89%** |
| Macro Average F1 | 0.88 |
| Weighted Average F1 | 0.89 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Glioma | 0.95 | 0.77 | 0.85 | 300 |
| Meningioma | 0.82 | 0.77 | 0.79 | 306 |
| No Tumor | 0.98 | 0.99 | 0.98 | 405 |
| Pituitary | 0.81 | 1.00 | 0.90 | 300 |

### Key Observations

- **Excellent performance** on "No Tumor" class (98% precision, 99% recall)
- **High precision** for Glioma detection (95%)
- **Perfect recall** for Pituitary tumors (100%)
- Meningioma classification is the most challenging, likely due to visual similarities with other tumor types

## Project Structure

```
brain-mri-classification/
├── brain_mri_cnn_pipeline.ipynb   # Main Jupyter notebook with full pipeline
├── data/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
│       ├── glioma/
│       ├── meningioma/
│       ├── notumor/
│       └── pituitary/
├── best_model.keras               # Saved model weights (generated after training)
└── README.md
```

## Requirements

- Python 3.10+
- TensorFlow 2.20+
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Pillow

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/brain-mri-classification.git
cd brain-mri-classification
```

2. Create and activate a virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install tensorflow numpy matplotlib seaborn scikit-learn pillow
```

4. For Apple Silicon (M1/M2/M3) Macs:
```bash
pip install tensorflow-macos tensorflow-metal
```

## Usage

1. **Prepare your data**: Place your MRI images in the `data/Training/` and `data/Testing/` directories, organized by class.

2. **Run the notebook**: Open `brain_mri_cnn_pipeline.ipynb` in Jupyter Notebook or JupyterLab.

3. **Training**: Execute all cells to train the model. The best model weights will be saved as `best_model.keras`.

4. **Inference**: Load the saved model and use it for predictions:
```python
import tensorflow as tf

model = tf.keras.models.load_model('best_model.keras')
# Preprocess your image to 224x224 and normalize
prediction = model.predict(image)
```

## Future Improvements

- [ ] Fine-tune the base model layers for improved accuracy
- [ ] Implement Grad-CAM for model interpretability
- [ ] Add cross-validation for more robust evaluation
- [ ] Deploy as a web application using Flask/Streamlit
- [ ] Experiment with ensemble methods combining multiple architectures

## References

- Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) on Kaggle
- EfficientNet: [EfficientNet: Rethinking Model Scaling for CNNs](https://arxiv.org/abs/1905.11946)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- TensorFlow/Keras team for the deep learning framework
- The medical imaging community for making datasets available for research
