# Skin Cancer Detection AI - Complete Project Documentation

## 📋 Project Overview

**Project Name:** Skin Cancer Detection Using Deep Learning  
**GitHub Repository:** https://github.com/Shiom45Ghalme/Skin-Cancer-Detection-Using-AI  
**Development Date:** November 2025  
**Final Accuracy:** 71.38%

---

## 🎯 Project Goals

Build an AI-powered web application to classify skin lesions into 7 categories using deep learning and transfer learning.

---

## 📊 Dataset Information

- **Dataset:** HAM10000 (Human Against Machine with 10000 training images)
- **Total Images:** 10,015 dermatoscopic images
- **Training Set:** 7,007 images
- **Validation Set:** 1,502 images
- **Test Set:** 1,506 images

### Class Distribution:
1. **Melanocytic nevi** - Benign moles (6,705 images)
2. **Melanoma** - Malignant cancer (1,113 images)
3. **Benign keratosis** - Non-cancerous (1,099 images)
4. **Basal cell carcinoma** - Cancer (514 images)
5. **Actinic keratoses** - Pre-cancerous (327 images)
6. **Vascular lesions** - Benign (142 images)
7. **Dermatofibroma** - Benign fibrous nodule (115 images)

---

## 🏗️ Model Architecture

### Base Model: MobileNetV2
- **Pretrained on:** ImageNet
- **Input Shape:** 224x224x3
- **Weights:** Frozen during initial training

### Custom Layers:
```python
GlobalAveragePooling2D()
Dropout(0.5)
Dense(512, activation='relu')
BatchNormalization()
Dropout(0.5)
Dense(256, activation='relu')
BatchNormalization()
Dropout(0.3)
Dense(7, activation='softmax')
```

### Model Statistics:
- **Total Parameters:** 3,050,055
- **Trainable Parameters:** 790,535
- **Non-trainable Parameters:** 2,259,520

---

## 📈 Training Configuration

```python
Optimizer: Adam
Learning Rate: 0.0001
Loss Function: Categorical Crossentropy
Epochs: 30
Batch Size: 32

Callbacks:
- EarlyStopping (patience=10)
- ReduceLROnPlateau (patience=5, factor=0.5)
- ModelCheckpoint (save best model)
```

### Data Augmentation:
```python
- Rotation: ±20°
- Width/Height Shift: 20%
- Horizontal Flip: Yes
- Vertical Flip: Yes
- Zoom Range: 20%
- Brightness Range: 0.8-1.2
```

---

## 📊 Performance Metrics

### Test Set Results:
- **Accuracy:** 71.38%
- **Precision:** 85.77%
- **Recall:** 60.42%
- **Loss:** 0.7892

### Per-Class Performance:

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Actinic keratoses | 0.30 | 0.06 | 0.10 | 50 |
| Basal cell carcinoma | 0.39 | 0.58 | 0.47 | 78 |
| Benign keratosis | 0.40 | 0.30 | 0.34 | 165 |
| Dermatofibroma | 0.00 | 0.00 | 0.00 | 18 |
| Melanocytic nevi | 0.83 | 0.91 | 0.87 | 1006 |
| Melanoma | 0.37 | 0.33 | 0.35 | 167 |
| Vascular lesions | 0.80 | 0.55 | 0.65 | 22 |

---

## 🛠️ Technology Stack

### Backend:
- **Python:** 3.10+
- **TensorFlow/Keras:** 2.15.0
- **Flask:** 3.0.0
- **NumPy:** 1.24.3
- **Pandas:** 2.0.3

### Frontend:
- **HTML5/CSS3**
- **JavaScript (Vanilla)**
- **Responsive Design**

### Data Processing:
- **Pillow:** 10.0.0
- **Matplotlib:** 3.7.2
- **Seaborn:** 0.12.2
- **scikit-learn:** 1.3.0

---

## 📁 Project Structure

```
Project xx/
├── src/
│   ├── model.py                 # Model architecture
│   ├── train.py                 # Training script
│   ├── data_preprocessing.py    # Data loading & augmentation
│   ├── predict.py               # CLI prediction
│   ├── evaluate_model.py        # Model evaluation
│   ├── test_model.py           # Model testing
│   ├── organize_data.py        # Dataset organization
│   └── add_more_data.py        # Add new training data
├── templates/
│   └── index.html              # Web interface
├── models/
│   ├── best_model.h5           # Trained model
│   ├── confusion_matrix.png    # Confusion matrix
│   ├── test_results.json       # Test metrics
│   └── classification_report.json
├── data/
│   ├── raw/                    # Original HAM10000 data
│   ├── train/                  # Training images (7,007)
│   ├── validation/             # Validation images (1,502)
│   └── test/                   # Test images (1,506)
├── app.py                      # Flask web application
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore file
└── README.md                   # Project documentation
```

---

## 🚀 Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/Shiom45Ghalme/Skin-Cancer-Detection-Using-AI.git
cd Skin-Cancer-Detection-Using-AI
```

### 2. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset
Download HAM10000 from Kaggle and place in `data/raw/`

### 5. Organize Data
```bash
python src/organize_data.py
```

### 6. Train Model (Optional)
```bash
python src/train.py
```

### 7. Run Web App
```bash
python app.py
```
Open browser: http://localhost:5000

---

## 💻 Usage Examples

### Web Interface:
1. Open http://localhost:5000
2. Upload skin lesion image
3. Click "Analyze Skin Lesion"
4. View results and recommendations
5. Download report

### Command Line Prediction:
```bash
python src/predict.py --model models/best_model.h5 --image path/to/image.jpg
```

### Model Evaluation:
```bash
python src/evaluate_model.py
```

### Model Testing:
```bash
python src/test_model.py
```

---

## 🌐 Web Interface Features

### ✅ Implemented Features:
- Real-time image upload
- AI-powered prediction
- Confidence score display
- Probability distribution visualization
- Risk assessment (Malignant/Pre-cancerous/Benign)
- Color-coded results (Red/Yellow/Green)
- Medical recommendations
- Downloadable text reports
- Responsive design (mobile/desktop)
- Professional medical styling
- Medical disclaimer

### 🎨 Design Elements:
- Blue medical gradient theme
- Animated probability bars
- Loading spinner
- Image preview with zoom
- Clean, professional layout

---

## ⚠️ Important Notes

### Medical Disclaimer:
This tool is for **educational and screening purposes only**. The AI predictions should NOT replace professional medical diagnosis. Always consult a qualified dermatologist for accurate diagnosis and treatment.

### Model Limitations:
- 71.38% accuracy - not suitable for standalone diagnosis
- Poor performance on rare classes (Dermatofibroma: 0%)
- Moderate confidence on some predictions
- Trained on dermatoscopic images only
- May not generalize to all skin types

---

## 🔮 Future Improvements

### Planned Enhancements:
- [ ] Increase dataset size for better accuracy
- [ ] Implement ensemble models
- [ ] Add LIME/GRAD-CAM for explainability
- [ ] Fine-tune on unfrozen layers
- [ ] Handle class imbalance with weighted loss
- [ ] Deploy to cloud (AWS/Heroku/GCP)
- [ ] Add user authentication
- [ ] Implement prediction history
- [ ] Mobile app development
- [ ] Multi-language support
- [ ] Integration with DICOM medical imaging

---

## 📝 Development Timeline

1. **Data Collection & Preprocessing** ✅
   - Downloaded HAM10000 dataset
   - Organized into train/val/test splits
   - Implemented data augmentation

2. **Model Development** ✅
   - Built MobileNetV2 architecture
   - Implemented transfer learning
   - Created training pipeline

3. **Model Training** ✅
   - Trained for 30 epochs
   - Achieved 71.38% accuracy
   - Generated evaluation metrics

4. **Web Interface** ✅
   - Built Flask application
   - Created professional UI
   - Implemented real-time predictions

5. **Testing & Evaluation** ✅
   - Tested on web images
   - Generated confusion matrix
   - Created classification reports

6. **Documentation & Deployment** ✅
   - Created comprehensive README
   - Pushed to GitHub
   - Added medical disclaimers

---

## 🔧 Troubleshooting

### Common Issues:

**Issue:** Model file not found
```bash
Solution: Download or train model first
python src/train.py
```

**Issue:** Flask module not found
```bash
Solution: Install dependencies
pip install flask
```

**Issue:** Low prediction confidence
```bash
Solution: Normal for ambiguous images
Always consult medical professional
```

**Issue:** Out of memory during training
```bash
Solution: Reduce batch size in train.py
batch_size = 16  # instead of 32
```

---

## 📚 References & Resources

### Academic Papers:
1. Tschandl, P., Rosendahl, C. & Kittler, H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. Scientific Data 5, 180161 (2018).

2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. & Chen, L. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR (2018).

3. Esteva, A. et al. Dermatologist-level classification of skin cancer with deep neural networks. Nature 542, 115–118 (2017).

### Datasets:
- HAM10000: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000
- ISIC Archive: https://www.isic-archive.com/

### Libraries Documentation:
- TensorFlow: https://www.tensorflow.org/
- Keras: https://keras.io/
- Flask: https://flask.palletsprojects.com/

---

## 👨‍💻 Author Information

**Developer:** Shiom Ghalme  
**GitHub:** [@Shiom45Ghalme](https://github.com/Shiom45Ghalme)  
**Project Repository:** https://github.com/Shiom45Ghalme/Skin-Cancer-Detection-Using-AI  
**Contact:** [Add your email/LinkedIn]

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- HAM10000 dataset creators
- TensorFlow/Keras team
- Flask framework developers
- Open source community
- Kaggle for dataset hosting

---

## 📊 Project Statistics

- **Lines of Code:** ~2,000+
- **Development Time:** [Your timeframe]
- **Files Created:** 15+
- **GitHub Stars:** [Update after launch]
- **Model Size:** 18.92 MB
- **Dataset Size:** 10,015 images (~2GB)

---

**Last Updated:** November 1, 2025  
**Version:** 1.0.0  
**Status:** Production Ready ✅

---

*For questions, issues, or contributions, please visit the GitHub repository.*
