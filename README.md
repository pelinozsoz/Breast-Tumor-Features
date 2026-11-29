# Breast Tumor Classification with Reduced Morphological Features

**Project ID:** A3 – Breast-Tumor-Features  
**Authors:** Pelin Özsöz, Ipek Su Dede  
**Course:** Introduction to Data Science (IDS2026)  
**Institution:** University of Tartu

## 1. Motivation and Research Goal

Machine learning models can use nuclear morphological measurements to distinguish between benign and malignant breast tumours. However, some morphological features are highly correlated and may contain redundant information.

Our motivation is to investigate whether a smaller set of informative morphological features can maintain comparable classification performance while reducing input dimensionality and improving the interpretability of the selected measurements.

Our research hypothesis is that breast tumour classification can be performed using at least 50% fewer original morphological features without substantially compromising predictive performance.

Our experimental success criteria are:

- Reduce the number of original input features from 30 to a maximum of 15.
- Maintain malignant recall within two percentage points of the corresponding full-feature model.
- Maintain F1-score within two percentage points of the corresponding full-feature model.
- Apply a minimum specificity constraint of 90% during inner-validation decision threshold optimization.

## 2. Dataset

We use the Wisconsin Diagnostic Breast Cancer dataset, available through the scikit-learn library.

| Dataset characteristic | Value |
|---|---:|
| Total samples | 569 |
| Original numerical features | 30 |
| Benign samples | 357 |
| Malignant samples | 212 |
| Missing values | 0 |

The dataset describes ten nuclear morphological characteristics: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.

Each characteristic is represented by its mean, standard error, and worst value.

**Original data source:**  
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

## 3. Methodology

Our project follows the CRISP-DM methodology and consists of the following stages.

### Exploratory Data Analysis

We examined dataset quality, class distribution, feature distributions, potential outliers, Pearson correlations, and Principal Component Analysis (PCA).

We identified 21 feature pairs with an absolute Pearson correlation of at least 0.90, suggesting substantial potential redundancy among the original morphological features.

### Feature Selection and Dimensionality Reduction

We compared five approaches:

- Full-feature reference using all 30 original features
- Mutual Information (MI)
- Correlation-aware Mutual Information (Corr+MI)
- Random Forest feature importance
- Principal Component Analysis (PCA)

PCA was included as a comparison method but does not directly satisfy our original-feature reduction objective because calculating principal components still requires all original input features.

### Classification and Ensemble Learning

We investigated four classification algorithms:

- Decision Tree (DT)
- Random Forest (RF)
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

We evaluated different feature subset sizes, optimized hyperparameters using GridSearchCV, and investigated class weighting where applicable.

We also compared three ensemble strategies:

- Equal-weight soft voting
- Recall-weighted soft voting
- Recall-weighted soft voting with decision threshold optimization

The optimized ensemble uses model-specific, overlapping feature subsets to limit the total number of unique original inputs.

### Evaluation Strategy

We used repeated nested stratified cross-validation with five outer folds, two repetitions, and three inner folds, resulting in ten outer evaluation folds.

Feature selection, preprocessing, hyperparameter tuning, ensemble weighting, and threshold optimization were performed within the training data of each outer fold. The outer test folds were reserved for performance evaluation.

Malignant recall was prioritized because incorrectly classifying a malignant tumour as benign represents a particularly important classification error.

Additional evaluation metrics included accuracy, specificity, precision, F1-score, ROC-AUC, false negative rate, and false positive rate.

## 4. Main Results

The following table summarizes the mean outer cross-validation performance of the threshold-optimized ensemble configurations.

| Method | Mean inputs | Accuracy | Malignant recall | Specificity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Full features | 30 | 95.35% | 97.63% | 94.00% | 94.11% | 0.9934 |
| MI | 13.5 | 92.62% | 95.75% | 90.77% | 90.74% | 0.9858 |
| Corr+MI | 11 | 94.46% | 96.92% | 93.00% | 92.94% | 0.9916 |
| RF importance | 13.5 | 93.67% | 96.45% | 92.01% | 91.98% | 0.9863 |

The Corr+MI optimized ensemble provided a favorable balance between feature reduction and classification performance.

Compared with the full-feature ensemble, it achieved:

- **63.33% average feature reduction**
- **96.92% malignant recall**
- **0.71 percentage point recall loss**
- **1.17 percentage point F1-score loss**
- **93.00% mean specificity**
- **0.9916 ROC-AUC**

Both observed performance losses remained within our predefined experimental tolerance of two percentage points.

The exploratory 95% bootstrap interval for the malignant recall difference was −1.89 to +0.47 percentage points.

## 5. Final Model Prototype

After completing the cross-validation experiments, we trained a final Corr+MI ensemble prototype using the complete dataset.

| Classifier | Selected features | Ensemble weight |
|---|---:|---:|
| Decision Tree | 3 | 24.23% |
| Random Forest | 10 | 25.13% |
| SVM | 15 | 25.89% |
| KNN | 10 | 24.74% |

Because the selected feature subsets overlap, the final ensemble requires only 15 unique original input features, representing a **50% reduction** compared with the original dataset.

The final decision threshold is 0.30.

The trained model was serialized using Joblib, and its predictions and malignant probability scores were verified after reloading the saved model.

## 6. Repository Contents

The repository contains the project notebook, experimental results, documentation, and final model prototype.

| File / Directory | Description |
|---|---|
| `README.md` | Project motivation, research objectives, methodology, results, and reproduction instructions |
| `Project_Files/Dataset/breast+cancer+wisconsin+diagnostic/` | Original Wisconsin Diagnostic Breast Cancer dataset (`wdbc.data`) and dataset documentation (`wdbc.names`) |
| `Project_Files/Pipeline/` | Documentation of the project's analytical pipeline |
| `Project_Files/A3_Pelin_Ipek_.ipynb` | Main project notebook containing data preparation, exploratory analysis, feature selection, model development, ensemble learning, and evaluation |
| `Project_Files/final_results/` | Complete experimental results, cross-validation metrics, predictions, feature selection frequencies, statistical comparisons, visualizations, and the final trained ensemble model |
| `Project_Files/Figure1_Correlation_Heatmap.svg` | Correlation heatmap illustrating potential redundancy among morphological features |
| `Project_Files/Figure2_Feature_Usage.svg` | Model-specific feature selection and overlapping feature subsets in the final ensemble prototype |
| `Project_Files/Figure3_Feature_Reduction_Performance.svg` | Comparison of feature reduction and classification performance |

## 7. How to Reproduce the Analysis

### Step 1 – Clone the repository

```bash
git clone https://github.com/pelinozsoz/Breast-Tumor-Features.git
cd Breast-Tumor-Features
```

### Step 2 – Install the required Python libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy joblib notebook
```

### Step 3 – Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 4 – Open the main project notebook

Open `A3_Pelin_Ipek_.ipynb`.

The Wisconsin Diagnostic Breast Cancer dataset is loaded directly through scikit-learn, so no additional dataset download is required.

### Step 5 – Select the experimental configuration

Set the following parameter in the notebook:

```python
QUICK = False
```

This configuration reproduces the complete repeated nested cross-validation experiments.

Alternatively, `QUICK = True` can be used for preliminary testing and debugging, but its results should not be used as the final experimental findings.

### Step 6 – Run the complete analysis

Execute all notebook cells sequentially to reproduce the following:

1. Dataset loading and data quality assessment
2. Exploratory data analysis and correlation analysis
3. PCA and original-feature selection
4. Classification model training and hyperparameter optimization
5. Ensemble construction and threshold optimization
6. Repeated nested cross-validation
7. Performance evaluation and statistical comparisons
8. Final model training and serialization
9. Export of experimental results

The complete experiments may require additional computation time because of repeated nested cross-validation and hyperparameter optimization.

## 8. Conclusion and Limitations

Our findings support the hypothesis that breast tumour classification performance can be largely maintained using substantially fewer original morphological features.

The Corr+MI optimized ensemble achieved an average feature reduction of 63.33% during cross-validation while preserving malignant recall and F1-score within the predefined experimental tolerance.

The final prototype requires only 15 unique original features, demonstrating the feasibility of a classification system that operates with half of the original input dimensionality.

However, the analysis is based on a single dataset containing 569 samples. Repeated nested cross-validation provides internal validation but does not replace independent external validation.

The reported cross-validation performance describes the model development strategy rather than an independent evaluation of the final fixed-feature prototype.

Potential reductions in laboratory measurement time and diagnostic costs were not directly investigated.

Therefore, the prototype is intended for educational and research purposes rather than independent clinical diagnosis.

## Project Repository

https://github.com/pelinozsoz/Breast-Tumor-Features
