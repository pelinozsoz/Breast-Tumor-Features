# Breast Tumor Classification with Reduced Morphological Features

**Project ID:** A3 – Breast-Tumor-Features  
**Course:** Introduction to Data Science (IDS2026)  
**Institution:** University of Tartu  
**Authors:** Pelin Özsöz, Ipek Su Dede

## 1. Motivation

Machine learning models can use nuclear morphological measurements to distinguish between benign and malignant breast tumours. However, some morphological features are highly correlated and may contain redundant information.

Using fewer informative features could simplify classification models, reduce input dimensionality, and improve the interpretability of the selected measurements while maintaining predictive performance.

## 2. Research Objective and Hypothesis

Our objective is to investigate whether breast tumour classification can be performed using substantially fewer original morphological features without significantly compromising classification performance.

Our experimental success criteria are:

- At least 50% reduction in the number of original input features, from 30 to a maximum of 15.
- A malignant recall decrease of no more than 2 percentage points compared with the corresponding full-feature model.
- An F1-score decrease of no more than 2 percentage points.
- A minimum specificity of 90% as a constraint during decision threshold optimization.

## 3. Dataset

We use the Wisconsin Diagnostic Breast Cancer dataset, available through the scikit-learn library.

| Dataset characteristic | Value |
|---|---:|
| Total samples | 569 |
| Original numerical features | 30 |
| Benign samples | 357 |
| Malignant samples | 212 |
| Missing values | 0 |

The features describe ten nuclear morphological characteristics, including radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.

Each characteristic is represented by its mean, standard error, and worst value.

**Original data source:**  
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

## 4. Methodology

Our project follows the CRISP-DM methodology.

### 4.1. Exploratory Data Analysis

We investigated:

- Dataset structure and quality
- Class distribution
- Feature distributions and potential outliers
- Pearson correlation between morphological features
- Principal Component Analysis (PCA)

We identified 21 feature pairs with an absolute Pearson correlation of at least 0.90, suggesting potential redundancy among the original features.

### 4.2. Feature Selection and Dimensionality Reduction

We compared the following approaches:

- Full-feature reference using all 30 original features
- Mutual Information (MI)
- Correlation-aware Mutual Information (Corr+MI)
- Random Forest feature importance
- Principal Component Analysis (PCA)

PCA was included as a dimensionality reduction comparison. However, because calculating principal components still requires the original input features, it does not directly satisfy our original-feature reduction objective.

### 4.3. Classification Models

Four classification algorithms were investigated:

- Decision Tree (DT)
- Random Forest (RF)
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

We evaluated different feature subset sizes, hyperparameters, and applicable class-weighting configurations.

### 4.4. Ensemble Learning

We investigated three ensemble strategies:

1. Equal-weight soft voting
2. Recall-weighted soft voting
3. Recall-weighted soft voting with decision threshold optimization

The ensemble weights were determined using inner cross-validation malignant recall scores.

Decision threshold optimization prioritized the F2-score while imposing a minimum specificity constraint of 90% during inner validation.

### 4.5. Evaluation Strategy

We used repeated nested stratified cross-validation:

- 5 outer folds
- 2 repetitions
- 3 inner folds
- 10 outer evaluation folds in total

Feature selection, preprocessing, hyperparameter tuning, model weighting, and threshold optimization were performed using the training data within each outer fold.

The outer test folds were reserved for performance evaluation.

Our evaluation metrics included accuracy, malignant recall, specificity, precision, F1-score, ROC-AUC, false negative rate, and false positive rate.

Malignant recall was prioritized because incorrectly classifying a malignant tumour as benign represents a particularly important classification error.

## 5. Main Results

The following table presents the mean outer cross-validation results for the threshold-optimized ensemble configurations.

| Method | Mean inputs | Accuracy | Malignant recall | Specificity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Full features | 30 | 95.35% | 97.63% | 94.00% | 94.11% | 0.9934 |
| MI | 13.5 | 92.62% | 95.75% | 90.77% | 90.74% | 0.9858 |
| Corr+MI | 11 | 94.46% | 96.92% | 93.00% | 92.94% | 0.9916 |
| RF importance | 13.5 | 93.67% | 96.45% | 92.01% | 91.98% | 0.9863 |

The Corr+MI optimized ensemble provided a favorable balance between original-feature reduction and classification performance.

Compared with the full-feature ensemble, it achieved:

- **63.33% average feature reduction**
- **96.92% malignant recall**
- **0.71 percentage point recall loss**
- **1.17 percentage point F1-score loss**
- **93.00% mean specificity**
- **0.9916 ROC-AUC**

Both observed performance losses remained within our predefined experimental tolerance of 2 percentage points.

The exploratory 95% bootstrap interval for the malignant recall difference was −1.89 to +0.47 percentage points.

## 6. Final Model Prototype

After completing the cross-validation experiments, we trained a final Corr+MI ensemble prototype using the complete dataset.

The individual classifiers use overlapping feature subsets.

| Classifier | Selected features | Ensemble weight |
|---|---:|---:|
| Decision Tree | 3 | 24.23% |
| Random Forest | 10 | 25.13% |
| SVM | 15 | 25.89% |
| KNN | 10 | 24.74% |

The final ensemble requires only 15 unique original input features, representing a 50% reduction compared with the original dataset.

The final decision threshold is 0.30.

The trained ensemble was serialized using Joblib, and its predictions and malignant probability scores were verified after reloading the saved model.

The cross-validation performance estimates describe the model development strategy rather than an independent evaluation of this final fixed-feature prototype.

## 7. Repository Contents

| File | Description |
|---|---|
| `README.md` | Project overview, methodology, results, and reproduction instructions |
| `A3_and_HW07.ipynb` | Main project notebook containing exploratory analysis, feature selection, modeling, and evaluation |
| `comparison.csv` | Summary of model and feature selection comparisons |
| `metrics.csv` | Fold-level evaluation metrics |
| `statistics.csv` | Statistical comparisons and bootstrap intervals |
| `summary.csv` | Aggregated experimental results |
| `final_ensemble.joblib` | Trained 15-feature ensemble prototype |

## 8. Reproducing the Analysis

### Requirements

The project uses Python and the following libraries:

- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib
- Jupyter Notebook

### Installation

Clone the repository:

```bash
git clone https://github.com/pelinozsoz/Breast-Tumor-Features.git
cd Breast-Tumor-Features
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy joblib notebook
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the main project notebook and execute the cells in order.

Set `QUICK = False` to reproduce the complete nested cross-validation experiments. The quick mode is intended only for preliminary testing and debugging.

The dataset is loaded directly through scikit-learn, so no separate dataset download is required.

## 9. Limitations

The analysis is based on a single dataset containing 569 samples. Therefore, the findings may not generalize to other clinical settings or patient populations.

Repeated nested cross-validation provides internal validation but does not replace independent external validation.

The statistical comparisons are exploratory, and the final fixed-feature prototype has not been independently evaluated on an external dataset.

Furthermore, potential reductions in laboratory measurement time or diagnostic costs were not directly investigated.

The prototype is intended for educational and research purposes, not independent clinical diagnosis.

## 10. Conclusion

Our findings support the hypothesis that breast tumour classification performance can be largely maintained using substantially fewer original morphological features.

The Corr+MI optimized ensemble achieved an average feature reduction of 63.33% during cross-validation while preserving malignant recall and F1-score within the predefined experimental tolerance.

The final prototype requires only 15 original input features, demonstrating the feasibility of a classification system that operates with half of the original input dimensionality.

Further external validation is required to establish the generalizability and clinical applicability of this approach.
