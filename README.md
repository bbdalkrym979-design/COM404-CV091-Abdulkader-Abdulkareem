# COM404 — CV-091: Pneumonia Detection with Hand-Crafted Texture Features

**Student:** Abdulkader Abdulkareem Yaseen Jassim (عبد القادر عبد الكريم ياسين جاسم) — Morning Study (الدراسة الصباحية)  
**Category:** Medical Imaging (Lectures L3 · L7 · L10)  
**Suggested GitHub Repository Name:** `COM404-CV091-Abdulqader-Abdulkareem`

---

## 1. Problem Description
**Can simple hand-crafted texture features compete with deep learning on chest X-rays?**

This project investigates whether classical computer vision descriptors—**Histogram of Oriented Gradients (HOG)**, **Local Binary Patterns (LBP)**, and **Intensity Histogram Statistics**—paired with classical machine learning classifiers (**RBF-kernel SVM** and **Random Forest**) can match or approach deep convolutional neural network (CNN) baselines on pediatric chest X-ray pneumonia classification.

---

## 2. Data & Source
- **Dataset:** **PneumoniaMNIST** from **MedMNIST v2**
- **Official Website:** [https://medmnist.com/](https://medmnist.com/)
- **Reference:** Yang et al., *"MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification"*, *Scientific Data*, 2023.
- **Official Split Used (`28×28` grayscale):**
  - **Train:** 4,708 images (74.2% pneumonia positive)
  - **Validation:** 524 images (74.2% pneumonia positive)
  - **Test:** 624 images (62.5% pneumonia positive: 390 pneumonia, 234 normal)

---

## 3. Method
1. **Hand-Crafted Feature Extraction (`src/features.py`):**
   - **HOG (324 dims):** 9 orientations, 7×7 pixel cells, 2×2 cell blocks, `L2-Hys` normalization.
   - **LBP (68 dims):** Uniform LBP (`method="uniform"`) combining global `(P=8, R=1)` (10 bins), a 2×2 spatial grid at `(P=8, R=1)` (40 bins), and global `(P=16, R=2)` (18 bins).
   - **Histogram Statistics (28 dims):** 16-bin normalized intensity histogram + 12 first-order statistics (mean, variance, std, skewness, kurtosis, Shannon entropy, energy, min, max, Q25, median, Q75).
   - **Combined (420 dims):** Concatenation of HOG, LBP, and Histogram Statistics.
2. **Classifiers (`src/models.py`):**
   - **SVM (RBF):** `StandardScaler` + `CalibratedClassifierCV(SVC(kernel="rbf", class_weight="balanced"))`, tuning regularization `C ∈ {0.1, 1.0, 5.0, 10.0}` on validation ROC-AUC.
   - **Random Forest:** 300 trees (`class_weight="balanced"`), tuning `max_depth ∈ {10, 20, None}` on validation ROC-AUC.
3. **ROC Analysis (`src/evaluation.py`):**
   - Compute test ROC curves and ROC-AUC for every feature set and classifier.
   - Identify the **best operating point for ≥ 95% recall** (lowest false-positive rate / highest specificity among thresholds achieving TPR ≥ 0.95).

---

## 4. How to Run
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline (downloads PneumoniaMNIST, trains models, saves results/)
python main.py
```

---

## 5. Results

### Test ROC-AUC by Feature Set & Classifier
| Classifier | Feature Set | Dim | Val AUC | Test AUC | Accuracy@0.5 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **Combined (HOG+LBP+Hist)** | 420 | 0.9941 | **0.9675** | 0.8526 |
| SVM (RBF) | HOG | 324 | 0.9901 | 0.9562 | 0.8622 |
| Random Forest | Combined (HOG+LBP+Hist) | 420 | 0.9877 | 0.9489 | 0.8365 |
| Random Forest | HOG | 324 | 0.9812 | 0.9173 | 0.7997 |
| SVM (RBF) | Histogram Stats | 28 | 0.9434 | 0.9080 | 0.8109 |
| Random Forest | Histogram Stats | 28 | 0.9461 | 0.9069 | 0.8189 |
| SVM (RBF) | LBP | 68 | 0.9477 | 0.8845 | 0.7885 |
| Random Forest | LBP | 68 | 0.9328 | 0.8688 | 0.7917 |

*MedMNIST v2 Official 28×28 Deep Learning Baselines:* **ResNet-18 AUC = 0.9440**, **ResNet-50 AUC = 0.9620**.

### Best Operating Point for ≥ 95% Recall (Test Set)
| Classifier | Feature Set | Threshold | Recall | Specificity | FPR | Precision | F1 | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF)** | **Combined (HOG+LBP+Hist)** | 0.9487 | **0.9513** | **0.8761** | **0.1239** | **0.9275** | **0.9392** | **0.9231** |
| SVM (RBF) | HOG | 0.8817 | 0.9513 | 0.8034 | 0.1966 | 0.8897 | 0.9195 | 0.8958 |
| Random Forest | Combined (HOG+LBP+Hist) | 0.5533 | 0.9513 | 0.6624 | 0.3376 | 0.8244 | 0.8833 | 0.8429 |
| Random Forest | HOG | 0.5600 | 0.9513 | 0.5983 | 0.4017 | 0.7978 | 0.8678 | 0.8189 |
| SVM (RBF) | Histogram Stats | 0.4645 | 0.9513 | 0.5513 | 0.4487 | 0.7794 | 0.8568 | 0.8013 |
| Random Forest | Histogram Stats | 0.3743 | 0.9513 | 0.5256 | 0.4744 | 0.7697 | 0.8509 | 0.7917 |
| SVM (RBF) | LBP | 0.3886 | 0.9538 | 0.4744 | 0.5256 | 0.7515 | 0.8407 | 0.7740 |
| Random Forest | LBP | 0.4133 | 0.9538 | 0.4145 | 0.5855 | 0.7308 | 0.8276 | 0.7516 |

### Figures
![ROC Curves](results/roc_curves.png)
![AUC Comparison](results/auc_comparison.png)
![Confusion Matrices at 95% Recall](results/confusion_matrices_95_recall.png)
![Sample Images and Features](results/sample_images_and_features.png)

---

## 6. Repository Structure
```
COM404-CV091-Abdulqader-Abdulkareem/
├── main.py                      # End-to-end training, evaluation, and plotting script
├── requirements.txt             # Python dependencies
├── README.md                    # Project documentation
├── COM404-CV091-Report.pdf      # 2-page PDF report
├── src/
│   ├── __init__.py
│   ├── data.py                  # PneumoniaMNIST official split loader
│   ├── features.py              # HOG, LBP, and Histogram Statistics extractors
│   ├── models.py                # SVM (RBF) and Random Forest training & tuning
│   └── evaluation.py            # ROC analysis, 95% recall operating point, figures
└── results/
    ├── results_summary.csv
    ├── operating_points_95_recall.csv
    ├── roc_curves.png
    ├── auc_comparison.png
    ├── confusion_matrices_95_recall.png
    └── sample_images_and_features.png
```

---

## 7. Acknowledgments & References
- **Dataset & Benchmarks:** MedMNIST v2 (`medmnist` Python package, https://medmnist.com/).
- **Feature Extraction & ML Libraries:** `scikit-image` (HOG, LBP), `scikit-learn` (SVM, Random Forest, ROC metrics), `scipy`, `matplotlib`.
- **AI Assistance Disclosure:** AI coding and writing assistance was used to structure the Python pipeline, generate visualizations, and format the 2-page PDF report; all code and experimental outputs were verified by running the pipeline directly.
