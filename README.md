# Breast Tumor Classification with Reduced Morphological Features

**Project ID:** A3 – Breast-Tumor-Features  
**Authors:** Pelin Özsöz, Ipek Su Dede  
**Course:** Introduction to Data Science (IDS2026)  
**Institution:** University of Tartu  

---

## 1. Motivation and Research Goal

Machine learning models can use nuclear morphological measurements to
distinguish between benign and malignant breast tumours. However, some
morphological features are highly correlated and may contain redundant
information.

Our motivation is to investigate whether a smaller set of informative
morphological features can maintain comparable classification performance
while reducing input dimensionality and improving the interpretability
of the selected measurements.

Our research hypothesis is that breast tumour classification can be
performed using at least 50% fewer original morphological features
without substantially compromising predictive performance.

Our experimental success criteria are:

- Reduce the number of original input features from 30 to a maximum of 15.
- Limit the malignant recall decrease to two percentage points compared
  with the corresponding full-feature model.
- Limit the F1-score decrease to two percentage points.
- Apply a minimum specificity constraint of 90% during inner-validation
  decision threshold optimization.

---

## 2. Dataset

We use the Wisconsin Diagnostic Breast Cancer dataset, available through
the scikit-learn library.

| Dataset characteristic | Value |
|---|---:|
| Total samples | 569 |
| Original numerical features | 30 |
| Benign samples | 357 |
| Malignant samples | 212 |
| Missing values | 0 |

The dataset describes ten nuclear morphological characteristics:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Concave points
- Symmetry
- Fractal dimension

Each characteristic is represented by its mean, standard error,
and worst value, resulting in 30 numerical features.

The target variable represents the tumour diagnosis:

- Malignant
- Benign

The original dataset and its documentation are available in the
[Dataset directory](Project_Files/Dataset/).

**Original data source:**

[Wisconsin Diagnostic Breast Cancer Dataset – UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

---

## 3. Methodology

Our project follows the CRISP-DM methodology, including business
understanding, data understanding, data preparation, modeling,
evaluation, and deployment in the form of a research prototype.

### 3.1. Exploratory Data Analysis

We investigated:

- Dataset structure and quality
- Missing values and duplicate observations
- Class distribution
- Feature distributions
- Potential outliers
- Pearson correlations between morphological features
- Principal Component Analysis (PCA)

Potential outliers were retained because they may represent genuine
biological variability rather than measurement errors.

We identified 21 feature pairs with an absolute Pearson correlation
of at least 0.90, suggesting substantial potential redundancy among
the original morphological features.

### Figure 1 – Correlation Between Morphological Features

![Correlation Heatmap](Project_Files/Figure1_Correlation_Heatmap.svg)

**Interpretation:** The identification of 21 highly correlated feature
pairs reveals potential redundancy among nuclear morphological
measurements, providing motivation for correlation-aware feature
selection.

### 3.2. Feature Selection and Dimensionality Reduction

We compared the following approaches:

| Method | Description |
|---|---|
| Full features | Reference models using all 30 original features |
| Mutual Information (MI) | Feature ranking based on information shared with the target variable |
| Correlation + MI (Corr+MI) | Mutual Information ranking combined with correlation-aware feature selection |
| Random Forest Importance | Feature selection based on Random Forest feature importance |
| PCA | Feature extraction through principal components |

The Corr+MI approach prioritizes informative features while reducing
potential redundancy between highly correlated variables.

PCA was included as a dimensionality reduction comparison. However,
calculating principal components still requires all original input
features. Therefore, PCA does not directly satisfy our original-feature
reduction objective.

For the original-feature selection methods, we investigated candidate
feature subset sizes of 3, 5, 10, and 15.

### 3.3. Classification Models

Four classification algorithms were investigated:

| Algorithm | Abbreviation |
|---|---|
| Decision Tree | DT |
| Random Forest | RF |
| Support Vector Machine | SVM |
| K-Nearest Neighbors | KNN |

We evaluated different feature subset sizes, optimized model
hyperparameters using GridSearchCV, and investigated class weighting
where applicable.

Feature scaling was applied where required by the classification
algorithm.

A majority class classifier was also included as a simple baseline.

### 3.4. Ensemble Learning

We investigated three ensemble strategies:

1. Equal-weight soft voting
2. Recall-weighted soft voting
3. Recall-weighted soft voting with decision threshold optimization

The ensemble weights were determined using malignant recall scores
obtained during inner cross-validation.

The reduced ensemble uses model-specific, overlapping feature subsets
to limit the total number of unique original input features.

Decision threshold optimization prioritizes the F2-score while applying
a minimum specificity constraint of 90% during inner validation.

This approach places greater emphasis on correctly identifying malignant
samples while maintaining a balance between false negative and false
positive predictions.

### 3.5. Evaluation Strategy

We used repeated nested stratified cross-validation:

| Cross-validation setting | Value |
|---|---:|
| Outer folds | 5 |
| Repetitions | 2 |
| Inner folds | 3 |
| Total outer evaluation folds | 10 |

Feature selection, preprocessing, hyperparameter tuning, ensemble
weighting, and threshold optimization were performed using the training
data within each outer fold.

The outer test folds were reserved for performance evaluation.

Our evaluation metrics included:

- Accuracy
- Malignant recall
- Specificity
- Precision
- F1-score
- ROC-AUC
- False negative rate
- False positive rate

Malignant recall was prioritized because incorrectly classifying a
malignant tumour as benign represents a particularly important
classification error.

Additional statistical comparisons and exploratory bootstrap intervals
were calculated to investigate differences between experimental
configurations.

Further information about the analytical pipeline is available in the
[Pipeline directory](Project_Files/Pipeline/).

---

## 4. Main Results

### 4.1. Baseline Performance

The majority class classifier achieved an accuracy of 62.74% but a
malignant recall of 0%, as it classified every sample as benign.

This demonstrates why accuracy alone is not sufficient for evaluating
breast tumour classification performance.

### 4.2. Optimized Ensemble Performance

The following table summarizes the mean outer cross-validation
performance of the threshold-optimized ensemble configurations.

| Method | Mean inputs | Accuracy | Malignant recall | Specificity | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Full features | 30 | 95.35% | 97.63% | 94.00% | 94.11% | 0.9934 |
| MI | 13.5 | 92.62% | 95.75% | 90.77% | 90.74% | 0.9858 |
| **Corr+MI** | **11** | **94.46%** | **96.92%** | **93.00%** | **92.94%** | **0.9916** |
| RF importance | 13.5 | 93.67% | 96.45% | 92.01% | 91.98% | 0.9863 |

Among the investigated reduced threshold-optimized ensemble
configurations, the Corr+MI approach provided the most favorable
balance between original-feature reduction and malignant recall.

### 4.3. Full vs. Reduced Ensemble

| Evaluation metric | Full ensemble | Reduced Corr+MI ensemble | Difference |
|---|---:|---:|---:|
| Mean original inputs | 30 | 11 | -19 |
| Accuracy | 95.35% | 94.46% | -0.89 pp |
| Malignant recall | 97.63% | 96.92% | -0.71 pp |
| Specificity | 94.00% | 93.00% | -1.00 pp |
| F1-score | 94.11% | 92.94% | -1.17 pp |
| ROC-AUC | 0.9934 | 0.9916 | -0.0018 |
| False negative rate | 2.37% | 3.08% | +0.71 pp |
| False positive rate | 6.00% | 7.00% | +1.00 pp |

*pp = percentage points*

Compared with the full-feature ensemble, the reduced Corr+MI ensemble
achieved:

- **63.33% average feature reduction**
- **96.92% malignant recall**
- **0.71 percentage point recall loss**
- **1.17 percentage point F1-score loss**
- **93.00% mean specificity**
- **0.9916 ROC-AUC**

Both observed performance losses remained within our predefined
experimental tolerance of two percentage points.

The 90% specificity constraint was applied during inner-validation
threshold selection. Although the mean outer-validation specificity
exceeded 90%, this constraint was not satisfied in every outer fold.

### 4.4. Statistical Evaluation

The exploratory 95% bootstrap interval for the malignant recall
difference between the reduced and full optimized ensembles was:

**−1.89 to +0.47 percentage points**

The lower bound remained above our predefined tolerance of −2
percentage points.

This provides additional exploratory evidence supporting recall
preservation after feature reduction. However, overlapping training
sets in repeated cross-validation and the absence of independent
external validation limit the strength of the statistical conclusion.

---

## 5. Final Model Prototype

After completing the cross-validation experiments, we trained a final
Corr+MI ensemble prototype using the complete dataset.

The individual classifiers use overlapping feature subsets.

| Classifier | Selected features | Ensemble weight |
|---|---:|---:|
| Decision Tree | 3 | 24.23% |
| Random Forest | 10 | 25.13% |
| SVM | 15 | 25.89% |
| KNN | 10 | 24.74% |

Because the selected feature subsets overlap, the final ensemble
requires only 15 unique original input features.

This represents a **50% reduction** compared with the original
30-feature dataset.

The final decision threshold is **0.30**.

### Figure 2 – Model-Specific Feature Selection

![Model-Specific Feature Usage](Project_Files/Figure2_Feature_Usage.svg)

**Interpretation:** Decision Tree, Random Forest, SVM, and KNN use
3, 10, 15, and 10 features, respectively, while their overlapping
feature subsets allow the final ensemble prototype to operate with
only 15 unique original inputs.

### Figure 3 – Feature Reduction and Classification Performance

![Feature Reduction and Performance](Project_Files/Figure3_Feature_Reduction_Performance.svg)

**Interpretation:** The Corr+MI optimized ensemble achieved an average
feature reduction of 63.33% during repeated nested cross-validation
while maintaining 96.92% malignant recall and 92.94% F1-score.

Both performance losses remained within our experimental tolerance
of two percentage points.

### 5.1. Final Model Export

The trained ensemble was serialized using Joblib.

The saved model is available at:

[final_ensemble.joblib](Project_Files/final_results/final_ensemble.joblib)

The serialized model includes:

- Trained classification models
- Model-specific feature subsets
- Ensemble weights
- Optimized decision threshold
- Required original input features

The predictions and malignant probability scores were verified after
reloading the saved model.

It is important to distinguish between:

- The reduced modeling strategy, which used an average of 11 original
  features during cross-validation.
- The final fixed-feature prototype, which requires exactly 15 unique
  original input features.

The reported cross-validation performance estimates describe the
model development strategy rather than an independent evaluation
of the final fixed-feature prototype.

---

## 6. Repository Contents

The repository contains the original dataset, project documentation,
main analysis notebook, complete experimental results, scientific
visualizations, and the final trained ensemble model.

### 6.1. Main Project Files

| File / Directory | Description |
|---|---|
| `README.md` | Project motivation, research objectives, methodology, results, and reproduction instructions |
| [Dataset/](Project_Files/Dataset/) | Original Wisconsin Diagnostic Breast Cancer dataset and dataset documentation |
| [Pipeline/](Project_Files/Pipeline/) | Documentation of the project's analytical pipeline |
| [A3_Pelin_Ipek_.ipynb](Project_Files/A3_Pelin_Ipek_.ipynb) | Main project notebook containing data preparation, exploratory analysis, feature selection, model development, ensemble learning, and evaluation |
| [final_results/](Project_Files/final_results/) | Complete experimental outputs generated with `QUICK = False` |
| [Figure1_Correlation_Heatmap.svg](Project_Files/Figure1_Correlation_Heatmap.svg) | Correlation heatmap illustrating potential redundancy among morphological features |
| [Figure2_Feature_Usage.svg](Project_Files/Figure2_Feature_Usage.svg) | Model-specific feature selection and overlapping feature subsets in the final ensemble |
| [Figure3_Feature_Reduction_Performance.svg](Project_Files/Figure3_Feature_Reduction_Performance.svg) | Comparison of feature reduction and classification performance |

### 6.2. Dataset Files

The original dataset is located in:

`Project_Files/Dataset/breast+cancer+wisconsin+diagnostic/`

| File | Description |
|---|---|
| `wdbc.data` | Original Wisconsin Diagnostic Breast Cancer dataset |
| `wdbc.names` | Dataset documentation, attribute descriptions, and original data source information |

### 6.3. Final Experimental Outputs

The `Project_Files/final_results/` directory contains the outputs
generated from the complete experiments.

| File | Description |
|---|---|
| [choices.csv](Project_Files/final_results/choices.csv) | Selected model and feature configurations |
| [comparison.csv](Project_Files/final_results/comparison.csv) | Performance comparisons across classification models and feature selection methods |
| [metrics.csv](Project_Files/final_results/metrics.csv) | Performance metrics for individual outer cross-validation folds |
| [predictions.csv](Project_Files/final_results/predictions.csv) | Cross-validation predictions |
| [ensembles.csv](Project_Files/final_results/ensembles.csv) | Ensemble-related experimental results |
| [curves.csv](Project_Files/final_results/curves.csv) | Data used to generate performance curves |
| [statistics.csv](Project_Files/final_results/statistics.csv) | Statistical comparisons and exploratory bootstrap intervals |
| [summary.csv](Project_Files/final_results/summary.csv) | Aggregated experimental results |
| [mi_frequency.csv](Project_Files/final_results/mi_frequency.csv) | Mutual Information feature selection frequencies |
| [corr_mi_frequency.csv](Project_Files/final_results/corr_mi_frequency.csv) | Correlation-aware Mutual Information feature selection frequencies |
| [rf_frequency.csv](Project_Files/final_results/rf_frequency.csv) | Random Forest feature selection frequencies |
| [correlation.svg](Project_Files/final_results/correlation.svg) | Feature correlation heatmap |
| [pca.svg](Project_Files/final_results/pca.svg) | Principal Component Analysis visualization |
| [roc.svg](Project_Files/final_results/roc.svg) | Receiver Operating Characteristic curves |
| [DT_curve.svg](Project_Files/final_results/DT_curve.svg) | Decision Tree performance curves |
| [RF_curve.svg](Project_Files/final_results/RF_curve.svg) | Random Forest performance curves |
| [SVM_curve.svg](Project_Files/final_results/SVM_curve.svg) | Support Vector Machine performance curves |
| [KNN_curve.svg](Project_Files/final_results/KNN_curve.svg) | K-Nearest Neighbors performance curves |
| [final_ensemble.joblib](Project_Files/final_results/final_ensemble.joblib) | Serialized final ensemble prototype requiring 15 original input features |

Preliminary smoke-test results are not included in the repository
because they were generated only for pipeline verification and
debugging.

### 6.4. Repository Structure

```text
Breast-Tumor-Features/
│
├── README.md
│
└── Project_Files/
    │
    ├── Dataset/
    │   └── breast+cancer+wisconsin+diagnostic/
    │       ├── wdbc.data
    │       └── wdbc.names
    │
    ├── Pipeline/
    │
    ├── A3_Pelin_Ipek_.ipynb
    │
    ├── Figure1_Correlation_Heatmap.svg
    ├── Figure2_Feature_Usage.svg
    ├── Figure3_Feature_Reduction_Performance.svg
    │
    └── final_results/
        ├── choices.csv
        ├── comparison.csv
        ├── corr_mi_frequency.csv
        ├── correlation.svg
        ├── curves.csv
        ├── DT_curve.svg
        ├── ensembles.csv
        ├── final_ensemble.joblib
        ├── KNN_curve.svg
        ├── metrics.csv
        ├── mi_frequency.csv
        ├── pca.svg
        ├── predictions.csv
        ├── RF_curve.svg
        ├── rf_frequency.csv
        ├── roc.svg
        ├── statistics.csv
        ├── summary.csv
        └── SVM_curve.svg
```

---

## 7. How to Reproduce the Analysis

### 7.1. Requirements

The project uses Python and the following libraries:

| Library | Purpose |
|---|---|
| NumPy | Numerical operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Scientific visualizations |
| Seaborn | Statistical visualizations |
| Scikit-learn | Machine learning, feature selection, preprocessing, and evaluation |
| SciPy | Statistical analysis |
| Joblib | Model serialization |
| Jupyter Notebook | Interactive execution of the project notebook |

### Step 1 – Clone the Repository

Open a terminal and execute:

```bash
git clone https://github.com/pelinozsoz/Breast-Tumor-Features.git
cd Breast-Tumor-Features
```

Repository access is required if the repository is private.

### Step 2 – Create a Python Environment

Creating a separate Python environment is recommended.

```bash
python3 -m venv .venv
```

Activate the environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### Step 3 – Install the Required Python Libraries

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn scipy joblib notebook
```

### Step 4 – Navigate to the Project Directory

```bash
cd Project_Files
```

### Step 5 – Launch the Main Project Notebook

```bash
jupyter notebook A3_Pelin_Ipek_.ipynb
```

Alternatively, launch Jupyter Notebook and manually open:

`Project_Files/A3_Pelin_Ipek_.ipynb`

The Wisconsin Diagnostic Breast Cancer dataset is loaded through
scikit-learn, so no additional dataset download is required.

The original dataset and its documentation are also available in
the `Dataset/` directory.

### Step 6 – Select the Experimental Configuration

The project includes two experimental modes.

#### Quick Testing Mode

```python
QUICK = True
```

This mode is intended for preliminary testing, debugging, and
pipeline verification.

It uses a smaller cross-validation configuration to reduce
computation time.

The outputs generated in this mode should not be used as the
final experimental findings.

#### Complete Experimental Mode

```python
QUICK = False
```

This mode runs the complete repeated nested stratified
cross-validation experiments.

It uses:

- 5 outer folds
- 2 repetitions
- 3 inner folds

This is the configuration used to generate the final experimental
results reported in this README.

### Step 7 – Run the Complete Analysis

Execute all notebook cells sequentially to reproduce:

1. Dataset loading and data quality assessment
2. Exploratory data analysis
3. Feature distribution and correlation analysis
4. Principal Component Analysis
5. Original-feature selection
6. Classification model training
7. Hyperparameter optimization
8. Class-weighting experiments
9. Ensemble construction and weighting
10. Decision threshold optimization
11. Repeated nested cross-validation
12. Performance evaluation
13. Statistical comparisons
14. Feature selection frequency analysis
15. Final model training and serialization
16. Export of experimental results

The complete experiments may require additional computation time
because of repeated nested cross-validation and hyperparameter
optimization.

### Step 8 – Review the Experimental Results

The complete experimental outputs are stored in:

```text
Project_Files/final_results/
```

The main model comparison can be examined in:

```text
comparison.csv
```

Individual outer cross-validation fold results are available in:

```text
metrics.csv
```

Statistical comparisons are available in:

```text
statistics.csv
```

The final trained ensemble is stored as:

```text
final_ensemble.joblib
```

The existing outputs can be inspected without repeating the
computationally intensive model training process.

The three main SVG visualizations are also available directly
in the `Project_Files/` directory.

---

## 8. Practical Interpretation

Our results suggest that a substantially smaller set of informative
nuclear morphological features can be used to distinguish benign
and malignant breast tumours while maintaining comparable
classification performance within the investigated dataset.

The reduced Corr+MI ensemble achieved a malignant recall of 96.92%
while using an average of only 11 original features during
cross-validation.

From a practical perspective, this approach could:

- Reduce the number of required original input variables.
- Reduce potential redundancy between morphological features.
- Simplify the input structure of classification models.
- Improve the interpretability of selected morphological measurements.
- Support further research into feature-efficient classification systems.

The final prototype demonstrates that the ensemble can operate
using only 15 unique original input features.

However, potential reductions in laboratory measurement time
or diagnostic costs were not directly investigated and would
require additional research.

---

## 9. Limitations

The main limitations of this project are:

- The analysis is based on a single dataset containing 569 samples.
- The dataset may not fully represent different clinical settings
  and patient populations.
- Repeated nested cross-validation provides internal validation
  but does not replace independent external validation.
- Feature selection and classification performance may differ
  when applied to independent datasets.
- The statistical comparisons and bootstrap intervals are exploratory.
- The final fixed-feature prototype has not been independently
  evaluated on an external dataset.
- Potential reductions in laboratory measurement time and
  diagnostic costs were not directly investigated.
- Exact numerical reproducibility may depend on the Python
  environment and library versions.

Therefore, the final ensemble prototype is intended for
educational and research purposes rather than independent
clinical diagnosis.

---

## 10. Conclusion

Our findings support the hypothesis that breast tumour classification
performance can be largely maintained using substantially fewer
original morphological features.

The Corr+MI optimized ensemble achieved:

| Main outcome | Result |
|---|---:|
| Original features | 30 |
| Mean reduced inputs during cross-validation | 11 |
| Mean cross-validation feature reduction | 63.33% |
| Malignant recall | 96.92% |
| F1-score | 92.94% |
| Specificity | 93.00% |
| ROC-AUC | 0.9916 |
| Malignant recall loss | 0.71 pp |
| F1-score loss | 1.17 pp |
| Final prototype inputs | 15 |
| Final prototype feature reduction | 50% |

Both observed performance losses remained within our predefined
experimental tolerance of two percentage points.

The final ensemble prototype requires only 15 unique original
features, demonstrating the feasibility of a classification system
that operates with half of the original input dimensionality.

Further external validation is required to establish the
generalizability and clinical applicability of this approach.

---

## 11. Authors and Project Information

**Authors:**

- Pelin Özsöz
- Ipek Su Dede

**Project ID:** A3 – Breast-Tumor-Features

**Course:** Introduction to Data Science (IDS2026)

**Institution:** University of Tartu

**Project repository:**

https://github.com/pelinozsoz/Breast-Tumor-Features
