# Breast-Tumor-Fatures Project Codes
## Data Loading & Preparation
### Data Loading, Imports and Analysis Setup

This section imports the required Python libraries, loads the Breast Cancer Wisconsin dataset, and initializes the analysis environment for subsequent exploratory data analysis and machine learning workflows.
- **Library imports:** Imports essential libraries for data manipulation (Pandas, NumPy), visualization (Matplotlib), machine learning (Scikit-learn), statistical analysis (SciPy), and model persistence (Joblib).
- **Analysis configuration:** Defines the analysis mode (QUICK or FULL), random seed (42), and parameters for subsequent model evaluation.
- **Output directory:** Creates a dedicated directory (smoke_results or final_results) to store analysis outputs.
- **Dataset loading:** Loads the Breast Cancer Wisconsin dataset if it has not already been initialized.
- **Feature and target separation:** Separates the 30 predictor features (X) from the target variable (y).
- **Data validation:** Checks that the dataset contains exactly 30 features and that the target variable contains only the two expected classes (0 and 1).
- **Initial inspection:** Displays the analysis mode, dataset dimensions, and first five observations.

**Purpose:** To establish a reproducible analysis environment, prepare the dataset, and configure the parameters required for subsequent exploratory analysis, feature selection, model development, and performance evaluation.

 ```py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tempfile import TemporaryDirectory
from joblib import Memory, dump
from IPython.display import display
from sklearn.datasets import load_breast_cancer
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import recall_score, precision_score, f1_score, fbeta_score, accuracy_score, roc_auc_score, make_scorer, confusion_matrix, roc_curve
from scipy.stats import binomtest
from sklearn.calibration import CalibratedClassifierCV
QUICK = False
SEED=42
KS=[5,15] if QUICK else [3,5,10,15]
TOL=.02
MIN_SPEC=.90
OUT=Path('smoke_results' if QUICK else 'final_results'); OUT.mkdir(exist_ok=True)

if 'df' not in globals():
    df = load_breast_cancer(as_frame=True).frame.copy()
X = df.drop(columns=['target'])
y = df['target'].to_numpy()
assert X.shape[1] == 30
assert set(y) == {0, 1}
print('Analysis mode:', 'QUICK' if QUICK else 'FULL')
print('Samples, features:', X.shape)
display(df.head())
```

## Exploratory Data Analysis (EDA)
### Target Variable Distribution

This section examines the distribution of diagnostic classes in the Breast Cancer Wisconsin dataset.
- **Class counting:** Calculates the number of samples belonging to each diagnosis using value_counts().
- **Class labeling:** Replaces numerical target labels with descriptive names (Malignant and Benign).
- **Bar plot visualization:** Creates a bar chart to compare the number of samples in each diagnostic class.
- **Summary table:** Displays the exact number of observations for each class in a Pandas DataFrame.

***Output:*** A bar plot and a summary table showing the distribution of malignant and benign samples.

**Purpose:** To understand the distribution of the target variable and identify potential class imbalance before developing machine learning models.

```py
counts = df.target.value_counts().sort_index()
counts.index = ['Malignant', 'Benign']
ax = counts.plot.bar(rot=0, title='Diagnosis distribution')
ax.set_ylabel('Number of samples')
plt.show()
display(counts.to_frame('Count'))
```

### Create a Data Dictionary for Dataset Features

This code generates a data dictionary to describe the variables in the Breast Cancer Wisconsin dataset, providing information about each feature and its role in the analysis.
- **Feature descriptions:** Defines the biological meaning of the 10 original measurement features, including radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.
- **Variable classification:** Identifies each variable as a mean measurement, worst measurement, or standard error.
- **Target description:** Defines the target variable as diagnosis (0 = malignant, 1 = benign).
- **Data types:** Reports the data type of each variable.
- **Value ranges:** Calculates the minimum and maximum values for each feature.
- **Missing values:** Checks the number of missing observations in each column.
- **Variable roles:** Distinguishes the target variable from candidate predictor features.

***Output:*** Creates a structured Pandas DataFrame (data_dictionary) containing the descriptions and characteristics of all dataset variables.

**Purpose:** To improve dataset interpretability, document feature definitions, and support subsequent exploratory data analysis (EDA) and machine learning workflows.

```py
import pandas as pd

feature_meanings = {
    "radius": "Distance from center to perimeter",
    "texture": "Standard deviation of grayscale values",
    "perimeter": "Nuclear perimeter",
    "area": "Nuclear area",
    "smoothness": "Local variation in radius lengths",
    "compactness": "Perimeter squared / area - 1",
    "concavity": "Severity of concave contour portions",
    "concave points": "Number of concave contour portions",
    "symmetry": "Nuclear symmetry",
    "fractal dimension": "Coastline approximation - 1"
}

rows = []

for col in df.columns:

    if col == "target":
        rows.append({
            "Variable": col,
            "Meaning": "Diagnosis (0 = malignant, 1 = benign)",
            "Type": "Categorical (integer-coded)",
            "Values / Range": "0, 1",
            "Missing": df[col].isna().sum(),
            "Role": "Target"
        })
        continue

    if col.startswith("mean "):
        measurement = "Mean"
        feature = col.replace("mean ", "")

    elif col.startswith("worst "):
        measurement = "Worst"
        feature = col.replace("worst ", "")

    else:
        measurement = "Standard error"
        feature = col.replace(" error", "")

    rows.append({
        "Variable": col,
        "Meaning": measurement + " - " + feature_meanings[feature],
        "Type": str(df[col].dtype),
        "Values / Range": f"{df[col].min():.4f} - {df[col].max():.4f}",
        "Missing": int(df[col].isna().sum()),
        "Role": "Candidate predictor"
    })

data_dictionary = pd.DataFrame(rows)

display(data_dictionary)
```

### Exploratory Data Analysis: Feature Distributions and Correlation Analysis

This code performs exploratory data analysis (EDA) on the Breast Cancer Wisconsin dataset using boxplots and a correlation heatmap to investigate relationships between morphological features and diagnosis.
- **Class separation:** Splits the dataset into benign and malignant samples based on the target variable (1 = benign, 0 = malignant).
- **Feature selection:** Extracts all 30 predictor features, excluding the target variable.
- **Boxplot visualization:** Generates a grid of 30 boxplots (6 × 5) to compare feature distributions between benign and malignant samples.
- **Distribution analysis:** Allows visual inspection of differences in medians, variability, spread, and potential outliers between the two diagnosis groups.
- **Correlation analysis:** Calculates pairwise Pearson correlations between all 30 predictor features.
- **Correlation heatmap:** Visualizes feature correlations using a diverging color map, ranging from -1 (perfect negative correlation) to +1 (perfect positive correlation).

***Output:***
1. A figure containing 30 boxplots comparing benign and malignant samples.
2. A correlation heatmap showing relationships between all predictor features.

**Purpose:** To identify features that may distinguish benign from malignant tumors, explore relationships between morphological measurements, and detect potential multicollinearity before developing machine learning models.

```py
import matplotlib.pyplot as plt
import seaborn as sns

# Separate benign and malignant samples
benign = df[df["target"] == 1]
malignant = df[df["target"] == 0]

# All 30 predictor features
all_features = [col for col in df.columns if col != "target"]

# --- Figure 1: Boxplots for all 30 features ---
fig, axes = plt.subplots(6, 5, figsize=(20, 24))
axes = axes.flatten()

for i, feature in enumerate(all_features):
    axes[i].boxplot(
        [benign[feature], malignant[feature]],
        tick_labels=["Benign", "Malignant"]
    )
    axes[i].set_title(feature, fontsize=9)
    axes[i].tick_params(axis="x", labelsize=7)
    axes[i].tick_params(axis="y", labelsize=7)

fig.suptitle("Distribution of All 30 Morphological Features by Diagnosis", fontsize=16)
plt.tight_layout()
plt.show()

# --- Figure 2: Correlation heatmap for all 30 features ---
features_only = df.drop(columns=["target"])

plt.figure(figsize=(12, 10))
sns.heatmap(
    features_only.corr(),
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)
plt.title("Correlation Between Nuclear Morphological Features")
plt.tight_layout()
plt.show()
```

### Highly Correlated Feature Pairs Analysis

This section extends the correlation heatmap analysis by identifying and visualizing pairs of predictor features with strong linear correlations.
- **Correlation calculation:** Computes the Pearson correlation matrix for all 30 predictor features.
- **Unique pair selection:** Extracts only the upper triangle of the correlation matrix to avoid duplicate feature pairs and self-correlations.
- **High correlation filtering:** Identifies feature pairs with an absolute Pearson correlation coefficient of 0.90 or higher.
- **Ranking:** Sorts the identified pairs by the absolute strength of their correlations, from highest to lowest.
- **Visualization:** Generates a horizontal bar chart displaying highly correlated feature pairs and their correlation values.

***Output:***
1. A table listing feature pairs with absolute Pearson correlations ≥ 0.90.
2. A horizontal bar chart ranking these pairs by correlation strength.

**Purpose:** To identify strongly correlated predictor features, investigate potential multicollinearity, and provide additional information for subsequent feature selection and model development.

```py
corr = X.corr()
pairs = corr.where(np.triu(np.ones(corr.shape),k=1).astype(bool)).stack()
pairs = pairs[pairs.abs() >= .90].sort_values(key=abs, ascending=False)
display(pairs.to_frame('Pearson correlation'))
pairs.rename(index=lambda x:x).set_axis([' / '.join(i) for i in pairs.index]).sort_values().plot.barh(figsize=(9,7),title='Highly correlated pairs')
plt.tight_layout()
plt.show()
```

### Data Quality Assessment and Outlier Detection

This code performs a data quality assessment of the Breast Cancer Wisconsin dataset to identify missing values, duplicate records, invalid entries, and potential outliers before further analysis and model development.
- **Missing values:** Calculates the total number of missing values across the dataset.
- **Duplicate detection:** Identifies duplicated rows to check for repeated observations.
- **Target validation:** Checks whether the target variable contains only valid labels (0 = malignant, 1 = benign).
- **Non-finite values:** Detects infinite and non-finite numerical values (NaN values are also included in this check).
- **Negative values:** Counts negative values across all predictor features.
- **Outlier detection:** Applies the Interquartile Range (IQR) method to identify potential outliers in each feature. Values below Q1 − 1.5 × IQR or above Q3 + 1.5 × IQR are flagged.
- **Sample-level assessment:** Counts the number of samples containing at least one potential outlier.

***Output:*** Creates a summary DataFrame (quality_summary) presenting the results of each data quality check.

**Purpose:** To evaluate dataset reliability, identify potential data quality issues, and assess unusual observations before proceeding with statistical analysis and machine learning.

```py

import pandas as pd
import numpy as np

features = df.drop(columns=["target"])

# Missing values and duplicates
missing = int(df.isna().sum().sum())
duplicates = int(df.duplicated().sum())

# Invalid values
invalid_targets = int((~df["target"].isin([0, 1])).sum())
nonfinite = int((~np.isfinite(features.to_numpy())).sum())
negative = int((features < 0).sum().sum())

# Detect potential outliers using the IQR rule
Q1 = features.quantile(0.25)
Q3 = features.quantile(0.75)
IQR = Q3 - Q1

outliers = (
    (features < Q1 - 1.5 * IQR) |
    (features > Q3 + 1.5 * IQR)
)

# Summary table
quality_summary = pd.DataFrame({
    "Check": [
        "Missing values",
        "Duplicate rows",
        "Invalid target labels",
        "Non-finite feature values",
        "Negative feature values",
        "Potential outlier cells (IQR)",
        "Samples with at least one IQR outlier"
    ],
    "Result": [
        missing,
        duplicates,
        invalid_targets,
        nonfinite,
        negative,
        int(outliers.sum().sum()),
        int(outliers.any(axis=1).sum())
    ]
})

display(quality_summary)
```

### Potential Outlier Analysis Using the IQR Method

This analysis identifies potential outliers across numerical features using the Interquartile Range (IQR) method, applying the conventional 1.5 × IQR threshold. It examines both feature-level outlier counts and the prevalence of samples containing at least one potential outlier across malignant and benign diagnostic groups.

- **IQR-based detection:** Calculates Q1, Q3, and the IQR for each feature and flags observations outside the lower and upper fences.
- **Feature-level analysis:** Counts flagged values for each feature and visualizes their distribution using a horizontal bar chart.
- **Sample-level comparison:** Examines how many samples in each diagnostic group contain at least one flagged value.
- **Outlier prevalence:** Calculates the percentage of samples with at least one potential outlier within each diagnostic group and visualizes the proportions.

**Outputs:**
- A horizontal bar chart displaying potential outlier counts by feature.
- A contingency table comparing diagnostic groups and outlier presence.
- A percentage-based table and bar chart illustrating outlier prevalence by diagnosis.

**Purpose:** To explore the prevalence and distribution of potentially unusual observations across features and diagnostic groups, providing additional insight into the dataset before model development.

```py
q1, q3 = X.quantile(.25), X.quantile(.75)
iqr = q3-q1
flags = (X < q1-1.5*iqr) | (X > q3+1.5*iqr)
counts = flags.sum().sort_values()
counts.plot.barh(figsize=(8,9), title='Potential IQR outliers by feature')
plt.xlabel('Flagged values')
plt.tight_layout()
plt.show()
display(pd.crosstab(df.target.map({0:'Malignant',1:'Benign'}), flags.any(axis=1)))
# Percentage of samples containing potential outliers

outlier_rates = pd.crosstab(
    df["target"].map({
        0: "Malignant",
        1: "Benign"
    }),
    flags.any(axis=1),
    normalize="index"
) * 100

outlier_rates.columns = [
    "No outlier",
    "At least one outlier"
]

display(outlier_rates.round(2))

outlier_rates["At least one outlier"].plot(
    kind="bar",
    figsize=(6, 4),
    color=["steelblue", "indianred"],
    rot=0
)

plt.ylabel("Percentage of samples (%)")
plt.title("Potential Outliers by Diagnosis")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()
```

### Exploratory PCA and Feature Loading Analysis

This section applies Principal Component Analysis (PCA) to the standardized dataset to explore its dimensional structure, visualize class separation, and investigate the contribution of individual features to the first two principal components.

- **Data standardization:** Scales all features using `StandardScaler` before PCA, ensuring that differences in measurement scales do not dominate the analysis.
- **PCA transformation:** Fits PCA to the standardized data and transforms the original features into principal component space.
- **Class visualization:** Plots malignant and benign samples using the first two principal components, with their explained variance percentages displayed on the axes.
- **Feature loadings:** Extracts the loadings of the original features for PC1 and PC2 and displays them in a table.
- **Loading visualization:** Creates separate horizontal bar charts to examine how individual features contribute to the first two principal components.

**Outputs:**
- A two-dimensional PCA scatter plot showing the distribution of malignant and benign samples.
- A feature loading table for PC1 and PC2, ordered by the absolute PC1 loading.
- Separate bar charts illustrating feature loadings for the first two principal components.

**Purpose:** To explore patterns in the dataset, assess the degree of class separation in a reduced-dimensional space, and identify which original features contribute most strongly to the principal components.

```py
Zs = StandardScaler().fit_transform(X)
pca = PCA().fit(Zs)
Z = pca.transform(Zs)
for label, name in [(0,'Malignant'),(1,'Benign')]:
    plt.scatter(Z[y==label,0],Z[y==label,1],label=name,alpha=.6)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
plt.legend()
plt.title('Exploratory PCA')
plt.show()

loadings = pd.DataFrame(
    pca.components_[:2].T,
    index=X.columns,
    columns=['PC1', 'PC2']
)

display(
    loadings.reindex(
        loadings['PC1'].abs().sort_values(ascending=False).index
    )
)

fig, axes = plt.subplots(1, 2, figsize=(16, 9))

for ax, component in zip(axes, ['PC1', 'PC2']):
    loadings[component].sort_values().plot.barh(ax=ax)
    ax.set_title(f'{component} Feature Loadings')
    ax.set_xlabel('Loading')

plt.tight_layout()
plt.show()
```

### Cumulative Explained Variance Analysis

This section evaluates how much of the dataset's total variance is retained as additional principal components are included.

- **Cumulative variance calculation:** Computes the cumulative sum of the explained variance ratios across all principal components.
- **Variance visualization:** Plots cumulative explained variance against the number of principal components.
- **95% variance threshold:** Adds a reference line at 95% to identify how many components are needed to retain this proportion of the original variance.
- **Component selection:** Determines the minimum number of principal components required to reach the 95% threshold.

**Outputs:**
- A cumulative explained variance plot with a 95% reference line.
- The number of principal components required to explain at least 95% of the total variance.

**Purpose:** To assess the dimensionality-reduction potential of PCA and estimate how many components can represent most of the information contained in the original feature set.

```py
cumulative = pca.explained_variance_ratio_.cumsum()
plt.plot(range(1,31),cumulative,marker='o')
plt.axhline(.95,linestyle='--')
plt.xlabel('Number of components')
plt.ylabel('Cumulative explained variance')
plt.show()
print('Components for 95% variance:', np.searchsorted(cumulative,.95)+1)
```

## Feature Selection
### Custom Feature Selection Transformer

This section implements a custom Scikit-learn-compatible transformer for feature selection, allowing different feature-ranking strategies to be integrated into machine learning pipelines.

- **Mutual Information (MI):** Ranks features according to their estimated statistical dependency with the target variable.
- **Random Forest (RF):** Uses feature importance scores obtained from a Random Forest classifier to rank features.
- **Correlation-filtered Mutual Information (corr_mi):** Combines MI-based ranking with a correlation-based filtering step to prioritize less redundant features.
- **Feature selection:** Selects the top `k` features according to the chosen strategy.
- **Pipeline compatibility:** Implements `fit()`, `transform()`, and `get_support()` methods to support integration with Scikit-learn workflows and cross-validation pipelines.

**Purpose:** To create a reusable feature selection component that allows different ranking strategies to be compared consistently during model development.

```py
class RankedSelector(BaseEstimator, TransformerMixin):

    def __init__(self, k=5, method='mi', corr_limit=0.9):
        self.k = k
        self.method = method
        self.corr_limit = corr_limit

    def fit(self, X, y):
        A = np.asarray(X)
        self.n_features_in_ = A.shape[1]
        if self.method == 'rf':
            scores = RandomForestClassifier(n_estimators=80, random_state=42, n_jobs=1).fit(A, y).feature_importances_
        else:
            scores = mutual_info_classif(A, y, random_state=42)
        order = np.argsort(-scores, kind='stable')
        if self.method == 'corr_mi':
            corr = np.nan_to_num(abs(np.corrcoef(A, rowvar=False)))
            keep = []
            deferred = []
            for i in order:
                if any((corr[i, j] >= self.corr_limit for j in keep)):
                    deferred.append(i)
                else:
                    keep.append(i)
            order = np.array(keep + deferred)
        self.indices_ = np.sort(order[:self.k])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.indices_]

    def get_support(self):
        return np.isin(np.arange(self.n_features_in_), self.indices_)
```

### Exploratory Feature Selection and Ranking

This section compares the feature selection methods implemented in the custom `RankedSelector` transformer and examines feature rankings generated by Mutual Information and Random Forest.

- **Feature selection comparison:** Applies Mutual Information (MI), Correlation-filtered Mutual Information (`corr_mi`), and Random Forest (RF) methods to select the top 10 features. The selected features are displayed in a comparison table.
- **Mutual Information (MI) ranking:** Calculates the mutual information scores of all features to estimate their statistical dependency with the target variable. The scores are visualized in a horizontal bar chart.
- **Random Forest feature importance:** Trains an exploratory Random Forest classifier and ranks features according to their importance scores. The results are presented in a table and a horizontal bar chart.
- **Feature relevance analysis:** Provides an initial comparison of how different methods identify informative morphological features.

**Purpose:** To explore and compare feature rankings obtained through different selection strategies and identify potentially informative features for subsequent model development.

```py
preview = {}
for method in ['mi','corr_mi','rf']:
    selector = RankedSelector(k=10,method=method).fit(X,y)
    preview[method] = X.columns[selector.get_support()].tolist()
display(pd.DataFrame(preview))
mi = pd.Series(mutual_info_classif(X,y,random_state=42),index=X.columns).sort_values()
mi.plot.barh(figsize=(8,9),title='Exploratory mutual information ranking')
plt.tight_layout()
plt.show()

# Exploratory Random Forest feature importance

rf_exploratory = RandomForestClassifier(
    n_estimators=80,
    random_state=42,
    n_jobs=1
)

rf_exploratory.fit(X, y)

rf_importance = pd.Series(
    rf_exploratory.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

display(
    rf_importance.to_frame("RF Importance")
)

plt.figure(figsize=(8, 9))

rf_importance.sort_values().plot.barh(
    color="steelblue"
)

plt.xlabel("Feature Importance")
plt.ylabel("Morphological Feature")
plt.title("Exploratory Random Forest Feature Importance")

plt.tight_layout()
plt.show()
```

## Model Development and Evaluation
### Model Configuration and Evaluation Settings

This section defines the machine learning models, hyperparameter search spaces, evaluation metrics, and feature selection strategies that will be used during model development and comparison.

- **Model configuration:** Defines four classifiers: Decision Tree (DT), Random Forest (RF), Support Vector Machine (SVM), and K-Nearest Neighbors (KNN).
- **Hyperparameter grids:** Specifies the hyperparameter values to be explored for each model, including tree depth, class weights, SVM kernel and regularization strength, and the number of neighbors.
- **SVM probability calibration:** Uses `CalibratedClassifierCV` with sigmoid calibration to obtain calibrated probability estimates from the SVM classifier.
- **Evaluation metrics:** Defines recall and F1-score with malignant cases (`pos_label=0`) treated as the positive class, alongside accuracy.
- **Feature selection strategies:** Defines five feature configurations for comparison: all features (`full`), Mutual Information (`mi`), Correlation-filtered Mutual Information (`corr_mi`), Random Forest (`rf`), and Principal Component Analysis (`pca`).
- **Configuration overview:** Prints the hyperparameter search spaces for each classifier.

**Purpose:** To establish a consistent experimental framework for comparing different machine learning classifiers, hyperparameter configurations, and feature selection strategies.

```py
MODELS = {'DT': (DecisionTreeClassifier(random_state=42, min_samples_leaf=2), {'model__max_depth': [3, None], 'model__class_weight': [None, 'balanced']}), 'RF': (RandomForestClassifier(n_estimators=60, random_state=42, n_jobs=1), {'model__max_depth': [5, None], 'model__class_weight': [None, 'balanced']}), 'SVM': (CalibratedClassifierCV(SVC(random_state=42), cv=3, method='sigmoid', ensemble=False), {'model__estimator__C': [1, 10], 'model__estimator__kernel': ['linear', 'rbf'], 'model__estimator__class_weight': [None, 'balanced']}), 'KNN': (KNeighborsClassifier(), {'model__n_neighbors': [3, 5, 9], 'model__weights': ['uniform', 'distance']})}
SCORING = {'recall': make_scorer(recall_score, pos_label=0), 'f1': make_scorer(f1_score, pos_label=0, zero_division=0), 'accuracy': 'accuracy'}
METHODS = ['full', 'mi', 'corr_mi', 'rf', 'pca']

for name, (estimator, params) in MODELS.items():
    print(name, params)
```

### Model Training, Hyperparameter Optimization, and Evaluation Functions

This section defines reusable functions for model training, hyperparameter optimization, feature selection, performance evaluation, and classification threshold selection.

- **Model search (`search`):** Builds Scikit-learn pipelines for different classifiers and feature selection strategies. Applies standardization when required, integrates PCA or feature selection, and uses `GridSearchCV` with cross-validation to evaluate hyperparameter combinations.
- **Hyperparameter optimization:** Evaluates candidate configurations using predefined scoring metrics and stores cross-validation results in a DataFrame.
- **Best configuration selection (`best`):** Ranks configurations primarily by malignant-class recall, followed by F1-score, and then by the number of selected features or components.
- **Feature selection strategy (`choose`):** Selects a configuration that maintains performance within a predefined tolerance (`TOL`) of the baseline while preferring fewer features. If no configuration meets the criteria, it selects the best-performing available configuration.
- **Probability extraction (`prob`):** Extracts predicted probabilities for the malignant class (class `0`) from a fitted classifier.
- **Performance evaluation (`metric`):** Calculates accuracy, recall, false negative rate (FNR), specificity, precision, F1-score, ROC-AUC, false negatives (FN), and false positives (FP).
- **Classification threshold optimization (`threshold_select`):** Searches across candidate probability thresholds and selects the threshold that maximizes the malignant-class F2-score while satisfying the minimum specificity requirement (`MIN_SPEC`).

**Purpose:** To establish reusable functions for systematic model optimization and evaluation, with particular emphasis on malignant-case detection, controlling false negatives, and maintaining an acceptable level of specificity.

```py
def search(name, method, A, u, cv, mem):
    est, params = MODELS[name]
    params = params.copy()
    steps = []
    if QUICK:
        params = {key: [val[0]] for key, val in params.items()}
    if method == 'pca':
        steps = [('scale', StandardScaler()), ('pca', PCA(svd_solver='full'))]
        params['pca__n_components'] = KS
    elif method != 'full':
        steps = [('selector', RankedSelector(method=method))]
        params['selector__k'] = KS
    if name in ['SVM', 'KNN'] and method != 'pca':
        steps.append(('scale', StandardScaler()))
    pipe = Pipeline(steps + [('model', clone(est))], memory=mem)
    g = GridSearchCV(pipe, params, scoring=SCORING, refit=False, cv=cv, n_jobs=1, error_score='raise')
    g.fit(A, u)
    r = pd.DataFrame(g.cv_results_)
    r['k'] = 30 if method == 'full' else r['param_pca__n_components' if method == 'pca' else 'param_selector__k'].astype(int)
    return (pipe, r)

def best(r):
    return r.sort_values(['mean_test_recall', 'mean_test_f1', 'k'], ascending=[False, False, True]).iloc[0]

def choose(r, base):
    ok = r[(r.mean_test_recall >= base.mean_test_recall - TOL) & (r.mean_test_f1 >= base.mean_test_f1 - TOL)]
    return (best(ok[ok.k == ok.k.min()]), True) if len(ok) else (best(r), False)

def prob(m, B):
    return m.predict_proba(B)[:, list(m.classes_).index(0)]

def metric(y, p, s):
    cm = confusion_matrix(y, p, labels=[0, 1])
    rec = recall_score(y, p, pos_label=0)
    return dict(accuracy=accuracy_score(y, p), recall=rec, fnr=1 - rec, specificity=recall_score(y, p, pos_label=1), precision=precision_score(y, p, pos_label=0, zero_division=0), f1=f1_score(y, p, pos_label=0, zero_division=0), auc=roc_auc_score(y == 0, s), fn=int(cm[0, 1]), fp=int(cm[1, 0]))

def threshold_select(y, s):
    candidates = []
    for t in np.arange(0.05, 0.951, 0.025):
        p = (s < t).astype(int)
        spec = recall_score(y, p, pos_label=1)
        if spec >= MIN_SPEC:
            candidates.append((fbeta_score(y, p, beta=2, pos_label=0, zero_division=0), spec, -abs(t - 0.5), t))
    return (float(max(candidates)[-1]), True) if candidates else (0.5, False)
```

### Model Training and Feature Selection Comparison

This section defines a function that trains and evaluates multiple machine learning models across different feature selection strategies, using the previously defined search and configuration selection functions.

- **Model and method iteration:** Iterates through all predefined classifiers and feature selection strategies (`full`, `mi`, `corr_mi`, `rf`, and `pca`).
- **Hyperparameter optimization:** Calls the `search()` function to perform cross-validated hyperparameter searches for each model and feature selection combination.
- **Baseline comparison:** Uses the full-feature model as a baseline and applies the `choose()` function to select feature configurations that satisfy the predefined performance tolerance.
- **Performance tracking:** Records cross-validation recall and F1-scores for different feature counts or PCA component numbers, enabling comparisons across feature selection strategies.
- **Model fitting:** Retrains each selected configuration on the provided training data and stores the fitted models together with their selected features and optimal parameters.
- **Feature selection tracking:** Records the number of selected features, selected feature names, cross-validation performance, hyperparameters, and whether the configuration meets the performance tolerance.
- **Ablation analysis:** Trains additional models using the correlation-filtered Mutual Information (`corr_mi`) strategy with different class-weight settings (`None` and `balanced`) to examine the effect of class weighting.

**Purpose:** To automate model training and feature selection comparisons, identify configurations that balance predictive performance and feature reduction, and collect results for subsequent evaluation and analysis.

```py
def fit_suite(A, u, inner, mem, methods=METHODS):
    fitted = {}
    selections = []
    curves = []
    ablations = {}
    for name in MODELS:
        fitted[name] = {}
        for method in methods:
            pipe, r = search(name, method, A, u, inner, mem)
            if method == 'full':
                base = best(r)
                q, ok = (base, True)
            else:
                q, ok = choose(r, base)
            for k, sub in r.groupby('k'):
                z = best(sub)
                curves.append(dict(model=name, method=method, k=k, recall=z.mean_test_recall, f1=z.mean_test_f1))
            m = clone(pipe).set_params(**q.params).fit(A, u)
            features = A.columns[m.named_steps['selector'].get_support()].tolist() if 'selector' in m.named_steps else A.columns.tolist()
            fitted[name][method] = (m, q, features)
            selections.append(dict(model=name, method=method, k=int(q.k), inputs=len(features), within_tolerance=ok, cv_recall=q.mean_test_recall, cv_f1=q.mean_test_f1, params=str(q.params), features='; '.join(features)))
            if method == 'corr_mi' and name != 'KNN':
                fixed = best(r[r.k == 15]).params.copy()
                for weight in [None, 'balanced']:
                    fixed['model__estimator__class_weight' if name == 'SVM' else 'model__class_weight'] = weight
                    ablations[name, str(weight)] = clone(pipe).set_params(**fixed).fit(A, u)
    return (fitted, selections, curves, ablations)
```

### Ensemble Model Setup and Threshold Selection

This section defines a function that prepares an ensemble model by combining the predictions of previously trained classifiers and determining an appropriate classification threshold.

- **Model collection:** Retrieves the fitted classifiers corresponding to the selected feature selection strategy.
- **Weight calculation:** Assigns each model a weight based on its cross-validation malignant-class recall. The weights are normalized to sum to one, with equal weighting used as a fallback if their sum is zero.
- **Out-of-fold (OOF) predictions:** Generates out-of-fold probability predictions using `cross_val_predict` to obtain predictions for each training sample from models that did not train on that sample.
- **Threshold selection:** Combines the OOF predictions using the calculated model weights and applies `threshold_select()` to determine a classification threshold that maximizes the malignant-class F2-score while satisfying the minimum specificity requirement.
- **Feature union:** Combines the features selected by all ensemble members into a single feature set. For feature selection methods other than `full`, an assertion ensures that the union contains no more than 15 features.
- **Output:** Returns the component models, normalized weights, selected threshold, combined feature set, and threshold feasibility status.

**Purpose:** To establish an ensemble prediction framework that combines multiple classifiers using recall-based weighting and selects a probability threshold based on out-of-fold predictions while maintaining the predefined specificity constraint.

```py
def ensemble_setup(fitted, method, A, u, inner):
    ms = [fitted[name][method][0] for name in MODELS]
    w = np.array([fitted[name][method][1].mean_test_recall for name in MODELS])
    w = w / w.sum() if w.sum() else np.ones(len(w)) / len(w)
    oof = np.array([cross_val_predict(clone(m), A, u, cv=inner, method='predict_proba', n_jobs=1)[:, 0] for m in ms])
    t, ok = threshold_select(u, w @ oof)
    union = sorted(set().union(*(set(fitted[name][method][2]) for name in MODELS)))
    if method != 'full':
        assert len(union) <= 15
    return (ms, w, t, union, ok)
```

## Model Evaluation
### Nested Cross-Validation and Model Evaluation

This section implements a nested cross-validation procedure to evaluate individual classifiers, feature selection strategies, and ensemble models while maintaining a separation between training and testing data.

- **Outer cross-validation:** Uses `RepeatedStratifiedKFold` to divide the dataset into training and testing folds. This provides an independent evaluation of model performance across multiple splits.
- **Inner cross-validation:** Applies `StratifiedKFold` within each outer training set for hyperparameter optimization, feature selection, and model configuration.
- **Baseline evaluation:** Includes a majority-class baseline classifier to provide a reference point for comparing model performance.
- **Individual model evaluation:** Trains the predefined classifiers using different feature selection strategies and evaluates their predictions on the corresponding outer test set.
- **Ablation analysis:** Evaluates additional models with different class-weight settings to investigate their effect on classification performance.
- **Ensemble evaluation:** Combines predictions from multiple classifiers using three approaches:
  - **Equal weighting:** Assigns equal importance to all model predictions and uses a threshold of 0.5.
  - **Recall-based weighting:** Combines predictions using weights derived from cross-validation recall scores, with a threshold of 0.5.
  - **Optimized threshold:** Uses recall-based weighted predictions with the threshold selected from inner cross-validation.
- **Performance recording:** Collects evaluation metrics, individual predictions, selected configurations, feature-count performance curves, and ensemble details.
- **Result export:** Saves the collected results as CSV files (`metrics.csv`, `predictions.csv`, `choices.csv`, `curves.csv`, and `ensembles.csv`) after each outer fold.
- **Final outputs:** Returns five DataFrames containing the evaluation metrics, predictions, model selection results, performance curves, and ensemble configurations.

**Purpose:** To provide a systematic and less biased evaluation of machine learning models, feature selection strategies, and ensemble approaches using nested cross-validation, while tracking their predictive performance and feature requirements.

```py
def run_nested():
    outer = RepeatedStratifiedKFold(n_splits=2 if QUICK else 5, n_repeats=1 if QUICK else 2, random_state=42)
    rows = []
    predictions = []
    choices = []
    curves = []
    ensembles = []
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        A, B = (X.iloc[tr], X.iloc[te])
        u, v = (y[tr], y[te])
        inner = StratifiedKFold(n_splits=2 if QUICK else 3, shuffle=True, random_state=42 + fold)

        def record(name, method, p, s, k, inputs):
            rows.append(dict(fold=fold, model=name, method=method, k=k, inputs=inputs, **metric(v, p, s)))
            predictions.extend((dict(fold=fold, index=int(i), model=name, method=method, y=int(t), pred=int(q), score=float(z)) for i, t, q, z in zip(te, v, p, s)))
        record('Majority', 'full', np.ones(len(te), int), np.zeros(len(te)), 0, 0)
        with TemporaryDirectory() as tmp:
            fitted, c, d, ab = fit_suite(A, u, inner, Memory(tmp, verbose=0))
            choices.extend((dict(fold=fold, **r) for r in c))
            curves.extend((dict(fold=fold, **r) for r in d))
            for name in MODELS:
                for method, (m, q, features) in fitted[name].items():
                    record(name, method, m.predict(B), prob(m, B), int(q.k), len(features))
            for (name, weight), m in ab.items():
                record(name, 'ablation_' + weight, m.predict(B), prob(m, B), 15, 15)
            for method in ['full', 'mi', 'corr_mi', 'rf']:
                ms, w, t, union, ok = ensemble_setup(fitted, method, A, u, inner)
                P = np.array([prob(m, B) for m in ms])
                k = len(union)
                for label, s, cut in [('equal', P.mean(axis=0), 0.5), ('weighted', w @ P, 0.5), ('optimized', w @ P, t)]:
                    record('Ensemble_' + label, method, (s < cut).astype(int), s, k, k)
                ensembles.append(dict(fold=fold, method=method, inputs=k, threshold=t, threshold_constraint_met=ok, weights=str(dict(zip(MODELS, w))), features='; '.join(union)))
        print('Completed outer fold', fold + 1, flush=True)
        for filename, records in [('metrics', rows), ('predictions', predictions), ('choices', choices), ('curves', curves), ('ensembles', ensembles)]:
            pd.DataFrame(records).to_csv(OUT / (filename + '.csv'), index=False)
    return tuple((pd.DataFrame(r) for r in [rows, predictions, choices, curves, ensembles]))

metrics, predictions, choices, curves, ensembles = run_nested()
display(metrics.head())
```

### Model Performance Summary and Feature Reduction Analysis

This section summarizes the results obtained from nested cross-validation and compares the performance of different models and feature selection strategies.

- **Performance summary:** Groups evaluation results by model and feature selection method, calculating the mean and standard deviation of the number of selected features, accuracy, recall, specificity, precision, F1-score, false negative rate (FNR), and ROC-AUC.
- **Summary export:** Saves the aggregated performance statistics to `summary.csv` and displays the results rounded to three decimal places.
- **Baseline comparison:** Compares each feature selection strategy against the corresponding full-feature model to assess the impact of reducing the input features.
- **Performance differences:** Calculates changes in recall (`recall_delta`) and F1-score (`f1_delta`) relative to the full-feature baseline.
- **Feature reduction:** Calculates the proportion of features eliminated compared with the original 30 features. The reduction value is set to `NaN` for the majority-class baseline, since it is not a feature-based model.
- **Comparison export:** Saves the comparative results to `comparison.csv` for further analysis and visualization.

**Purpose:** To evaluate the trade-off between predictive performance and feature reduction, identify models that maintain classification performance with fewer features, and facilitate comparison with full-feature baselines.

```py
summary = metrics.groupby(['model', 'method'])[['k', 'inputs', 'accuracy', 'recall', 'specificity', 'precision', 'f1', 'fnr', 'auc']].agg(['mean', 'std'])
summary.to_csv(OUT / 'summary.csv')
display(summary.round(3))
means = metrics.groupby(['model', 'method'])[['inputs', 'recall', 'f1', 'specificity', 'accuracy', 'auc']].mean().reset_index()
base = means[means.method == 'full'][['model', 'recall', 'f1']].rename(columns={'recall': 'full_recall', 'f1': 'full_f1'})
comparison = means.merge(base, on='model')
comparison['recall_delta'] = comparison.recall - comparison.full_recall
comparison['f1_delta'] = comparison.f1 - comparison.full_f1
comparison['reduction'] = 1 - comparison.inputs / 30
comparison.loc[
    comparison["model"] == "Majority",
    "reduction"
] = np.nan
comparison.to_csv(OUT / 'comparison.csv', index=False)
display(comparison.round(3))
```

### Feature Reduction vs. Classification Performance

This section visualizes the relationship between feature reduction and classification performance using the optimized ensemble results obtained from different feature selection strategies.

- **Data filtering:** Extracts the optimized ensemble results for the full feature set, Mutual Information (`mi`), Correlation-filtered Mutual Information (`corr_mi`), and Random Forest feature importance (`rf`).
- **Feature selection comparison:** Compares the number of input features required by each strategy against its mean malignant-class recall.
- **Feature budget:** Adds a vertical reference line at 15 features to indicate the maximum reduced input budget.
- **Recall tolerance:** Adds a horizontal reference line representing the minimum acceptable recall relative to the full-feature baseline, based on the predefined tolerance (`TOL`).
- **Data visualization:** Uses a scatter plot to illustrate the trade-off between the number of selected features and malignant-class detection performance.

**Purpose:** To identify feature selection strategies that reduce the number of input features while maintaining malignant-class recall close to the full-feature ensemble, helping assess the balance between model simplicity and classification performance.

```py
# Feature reduction and classification performance

plot_data = comparison[
    (comparison["model"] == "Ensemble_optimized") &
    (comparison["method"].isin([
        "full", "mi", "corr_mi", "rf"
    ]))
].copy()

labels = {
    "full": "All 30 features",
    "mi": "Mutual Information",
    "corr_mi": "Correlation + MI",
    "rf": "RF Importance"
}

plt.figure(figsize=(9, 6))

for _, row in plot_data.iterrows():

    plt.scatter(
        row["inputs"],
        row["recall"] * 100,
        s=120
    )

    plt.annotate(
        labels[row["method"]],
        (
            row["inputs"],
            row["recall"] * 100
        ),
        xytext=(8, 7),
        textcoords="offset points"
    )

plt.axvline(
    x=15,
    color="gray",
    linestyle="--",
    label="Maximum reduced input budget"
)

baseline_recall = plot_data.loc[
    plot_data["method"] == "full",
    "recall"
].iloc[0]

plt.axhline(
    y=(baseline_recall - TOL) * 100,
    color="red",
    linestyle=":",
    label="Recall tolerance"
)

plt.xlabel("Mean Number of Original Features")
plt.ylabel("Mean Malignant Recall (%)")

plt.title("Feature Reduction vs Classification Performance")

plt.xlim(5, 38)
plt.ylim(94, 99)

plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

### Individual Classifier Performance Comparison

This section compares the mean malignant-class recall of individual classifiers across different feature selection strategies using the aggregated outer cross-validation results.

- **Data filtering:** Extracts the results of individual classifiers from the `means` DataFrame, excluding ensemble models.
- **Performance comparison:** Organizes recall values by classifier and feature selection method to enable direct comparison between full-feature and reduced-feature models.
- **Grouped bar chart:** Generates a bar plot showing the mean outer cross-validation malignant recall for each classifier across the different feature selection strategies.
- **Visualization settings:** Sets the recall axis between 0 and 1.05 to provide a consistent scale for comparing model performance.

**Purpose:** To evaluate how different feature selection strategies affect the malignant-class detection performance of individual classifiers and determine whether reduced feature sets can maintain performance comparable to using all features.

```py
### Individual Classifier Performance Comparison

This section compares the mean malignant-class recall of individual classifiers across different feature selection strategies using the aggregated outer cross-validation results.

- **Data filtering:** Extracts the results of individual classifiers from the `means` DataFrame, excluding ensemble models.
- **Performance comparison:** Organizes recall values by classifier and feature selection method to enable direct comparison between full-feature and reduced-feature models.
- **Grouped bar chart:** Generates a bar plot showing the mean outer cross-validation malignant recall for each classifier across the different feature selection strategies.
- **Visualization settings:** Sets the recall axis between 0 and 1.05 to provide a consistent scale for comparing model performance.

**Purpose:** To evaluate how different feature selection strategies affect the malignant-class detection performance of individual classifiers and determine whether reduced feature sets can maintain performance comparable to using all features.
```

### Feature Selection Performance Curves

This section visualizes how the number of selected features or principal components affects the cross-validation recall of each machine learning model.

- **Model-wise analysis:** Generates a separate plot for each classifier defined in `MODELS`.
- **Feature selection comparison:** Compares the recall performance of different feature selection strategies (`mi`, `corr_mi`, `rf`, and `pca`) across different feature counts or PCA component numbers.
- **Performance aggregation:** Groups the cross-validation results by the number of selected features or components and calculates the mean and standard deviation of recall.
- **Error bars:** Uses error bars to represent the standard deviation of recall across the available cross-validation results.
- **Full-feature baseline:** Adds a horizontal reference line representing the mean recall obtained using all features.
- **Plot export:** Saves each model's performance curve as an SVG file for later use or inclusion in project documentation.

**Purpose:** To examine how feature selection and dimensionality reduction influence model performance at different feature counts, and to compare these results against the full-feature baseline.

```py
for model in MODELS:
    fig, ax = plt.subplots()
    for method in METHODS[1:]:
        g = curves[(curves.model == model) & (curves.method == method)].groupby('k').recall.agg(['mean', 'std'])
        ax.errorbar(g.index, g['mean'], yerr=g['std'], marker='o', label=method)
    ax.axhline(curves[(curves.model == model) & (curves.method == 'full')].recall.mean(), linestyle='--', label='full')
    ax.set(xlabel='Features or components', ylabel='Inner CV recall', title=model)
    ax.legend()
    fig.savefig(OUT / (model + '_curve.svg'))
    plt.show()
```

### Feature Selection Frequency Analysis

This section examines how frequently individual features are selected across different models and outer cross-validation folds for each feature selection strategy.

- **Feature selection frequency:** Analyzes the selected feature lists stored in `choices` for Mutual Information (`mi`), Correlation-filtered Mutual Information (`corr_mi`), and Random Forest (`rf`).
- **Frequency calculation:** Splits the recorded feature lists and counts how many times each feature appears across model-fold selections.
- **Frequency visualization:** Generates a separate horizontal bar chart for each feature selection method to illustrate the selection frequency of individual features.
- **Frequency tables:** Displays the exact selection counts for each feature, allowing numerical comparison alongside the visualizations.

**Purpose:** To identify consistently selected features across different models and cross-validation folds, and to examine the stability and agreement of different feature selection strategies.

```py
for method in ['mi','corr_mi','rf']:
    freq = choices[choices.method==method].features.str.split('; ').explode().value_counts()
    freq.sort_values().plot.barh(figsize=(8,8),title=f'Selection frequency: {method}')
    plt.xlabel('Number of model-fold selections')
    plt.tight_layout()
    plt.show()
    display(freq.to_frame('Frequency'))
```

### Class Weighting Ablation Analysis

This section investigates the effect of class weighting on model performance by comparing models trained with different class-weight configurations.

- **Ablation results:** Extracts models trained with different class-weight settings using the `ablation_` prefix in the `method` column.
- **Performance comparison:** Displays the aggregated evaluation results for the ablation experiments.
- **Recall analysis:** Compares malignant-class recall across different class-weight configurations to assess their effect on detecting malignant cases.
- **Specificity analysis:** Compares specificity to examine how class weighting affects the correct identification of benign cases.
- **Visualization:** Generates separate bar charts for recall and specificity, enabling a direct comparison between the class-weighting strategies.

**Purpose:** To assess whether balancing class weights improves malignant-case detection and to understand its potential trade-off with specificity.

```py
ab = means[means.method.str.startswith('ablation_')]
display(ab)
for metric_name in ['recall','specificity']:
    ab.pivot(index='model',columns='method',values=metric_name).plot.bar(rot=0)
    plt.title(f'Class weighting: {metric_name}')
    plt.ylim(0,1.05)
    plt.show()
```

### Ensemble Model Performance Comparison

This section evaluates and compares the performance of ensemble models across different feature selection strategies and prediction approaches.

- **Ensemble results:** Extracts the aggregated evaluation results for all ensemble models from the `means` DataFrame.
- **Performance summary:** Displays the mean evaluation metrics for each ensemble configuration, rounded to four decimal places.
- **Recall comparison:** Compares malignant-class recall across different feature selection strategies and ensemble prediction approaches.
- **Specificity comparison:** Examines how accurately the ensemble models identify benign cases.
- **F1-score comparison:** Evaluates the balance between malignant-class precision and recall across ensemble configurations.
- **Visualization:** Generates separate bar charts for recall, specificity, and F1-score to facilitate comparison between ensemble methods.

**Purpose:** To identify the most effective ensemble configuration by comparing malignant-case detection, benign-case identification, and overall classification balance across different feature selection strategies.

```py
ens = means[means.model.str.startswith('Ensemble')]
display(ens.round(4))
for m in ['recall','specificity','f1']:
    ens.pivot(index='method',columns='model',values=m).plot.bar(rot=0,figsize=(9,5))
    plt.ylabel(m)
    plt.ylim(0,1.05)
    plt.tight_layout()
    plt.show()
```

### Ensemble Model Performance Comparison

This section evaluates and compares the performance of ensemble models across different feature selection strategies and prediction approaches.

- **Ensemble results:** Extracts the aggregated evaluation results for all ensemble models from the `means` DataFrame.
- **Performance summary:** Displays the mean evaluation metrics for each ensemble configuration, rounded to four decimal places.
- **Recall comparison:** Compares malignant-class recall across different feature selection strategies and ensemble prediction approaches.
- **Specificity comparison:** Examines how accurately the ensemble models identify benign cases.
- **F1-score comparison:** Evaluates the balance between malignant-class precision and recall across ensemble configurations.
- **Visualization:** Generates separate bar charts for recall, specificity, and F1-score to facilitate comparison between ensemble methods.

**Purpose:** To identify the most effective ensemble configuration by comparing malignant-case detection, benign-case identification, and overall classification balance across different feature selection strategies.

```py
display(ensembles[['fold','method','inputs','threshold','threshold_constraint_met']])
ensembles.pivot(index='fold',columns='method',values='inputs').plot.bar(figsize=(10,5))
plt.axhline(15,linestyle='--',label='Reduced input cap')
plt.ylabel('Unique original features')
plt.legend()
plt.show()
```

### Confusion Matrix Analysis

This section visualizes the classification results of selected individual and ensemble models using confusion matrices based on their outer cross-validation predictions.

- **Prediction filtering:** Extracts predictions from the first outer cross-validation folds, using the number of folds specified by the evaluation configuration.
- **Model selection:** Examines three configurations: the full-feature SVM, the correlation-filtered Mutual Information SVM (`corr_mi`), and the optimized `corr_mi` ensemble.
- **Confusion matrix generation:** Uses `ConfusionMatrixDisplay` to compare actual and predicted class labels.
- **Class identification:** Labels the two classes as Malignant (`0`) and Benign (`1`) to make classification outcomes easier to interpret.
- **Error analysis:** Visualizes correct classifications, false positives, and false negatives, allowing particular attention to be paid to missed malignant cases.

**Purpose:** To visually assess the classification errors of selected models, compare individual and ensemble predictions, and examine their ability to correctly identify malignant and benign cases.

```py
first = predictions[predictions.fold < (2 if QUICK else 5)]
from sklearn.metrics import ConfusionMatrixDisplay
for model,method in [('SVM','full'),('SVM','corr_mi'),('Ensemble_optimized','corr_mi')]:
    g = first[(first.model==model)&(first.method==method)]
    ConfusionMatrixDisplay.from_predictions(g.y,g.pred,labels=[0,1],display_labels=['Malignant','Benign'])
    plt.title(f'{model}: {method}')
    plt.show()
```

### ROC Curve Comparison of Full and Reduced Models

This section compares the diagnostic performance of full and reduced SVM and optimized ensemble models using Receiver Operating Characteristic (ROC) curves.

- **Model selection:** Includes four configurations: full SVM, reduced SVM, full optimized ensemble, and reduced optimized ensemble.
- **Prediction filtering:** Extracts the corresponding predictions and scores from the previously selected outer cross-validation folds.
- **ROC curve calculation:** Uses the predicted scores to calculate the True Positive Rate (TPR) and False Positive Rate (FPR) across different classification thresholds, treating Malignant (`0`) as the positive class.
- **AUC calculation:** Computes the Area Under the ROC Curve (AUC) for each model to summarize its ability to distinguish between malignant and benign cases.
- **Model comparison:** Plots all four ROC curves together and includes a diagonal reference line representing random classification.

**Purpose:** To compare the discriminative performance of full and reduced models across different classification thresholds and evaluate whether feature reduction affects their ability to distinguish malignant from benign cases.

```py
# ROC comparison of full and reduced models

from sklearn.metrics import roc_curve, roc_auc_score

plt.figure(figsize=(8, 6))

roc_models = [
    ("SVM", "full", "Full SVM"),
    ("SVM", "corr_mi", "Reduced SVM"),
    ("Ensemble_optimized", "full",
     "Full Optimized Ensemble"),
    ("Ensemble_optimized", "corr_mi",
     "Reduced Optimized Ensemble")
]

for model, method, label in roc_models:

    subset = first[
        (first["model"] == model) &
        (first["method"] == method)
    ]

    fpr, tpr, _ = roc_curve(
        subset["y"] == 0,
        subset["score"]
    )

    auc = roc_auc_score(
        subset["y"] == 0,
        subset["score"]
    )

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{label} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curves: Full vs Reduced Models")

plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
```

### Paired Statistical Comparison of Model Performance

This section performs paired statistical comparisons between model configurations to evaluate changes in malignant-class recall and assess whether observed differences are statistically meaningful.

- **Paired prediction matching:** Matches predictions from two model configurations using the fold, sample index, and true class label, ensuring that the same observations are compared.
- **Recall difference calculation:** Calculates the difference in correct classification outcomes for malignant samples (`0`) between the candidate and reference models.
- **Bootstrap confidence intervals:** Uses 4,000 bootstrap resamples to estimate the 95% confidence interval for the mean difference in malignant-class recall.
- **Recall tolerance assessment:** Checks whether the lower confidence bound exceeds the negative tolerance margin (`-TOL`), indicating whether the candidate model's recall remains within the predefined acceptable range.
- **McNemar's test:** Compares discordant predictions between paired models using an exact binomial test to assess whether their classification errors differ significantly.
- **Model comparisons:** Evaluates full models against MI-, correlation-filtered MI-, and RF-based feature selection configurations, as well as different optimized ensemble configurations.
- **Results export:** Saves the statistical comparison results to `statistics.csv` and displays a rounded summary table.

**Purpose:** To statistically evaluate whether feature reduction and ensemble optimization affect malignant-class recall, quantify the uncertainty of performance differences, and compare the classification errors of different model configurations.

```py
def paired(left, right):
    a = predictions[(predictions.model == left[0]) & (predictions.method == left[1])]
    b = predictions[(predictions.model == right[0]) & (predictions.method == right[1])]
    z = a.merge(b, on=['fold', 'index', 'y'], suffixes=('_a', '_b'), validate='one_to_one')
    z['delta'] = (z.pred_b == z.y).astype(int) - (z.pred_a == z.y).astype(int)
    d = z[z.y == 0].groupby('index').delta.mean().to_numpy()
    rng = np.random.default_rng(42)
    boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    q = z[z.fold < (2 if QUICK else 5)]
    loss = ((q.pred_a == q.y) & (q.pred_b != q.y)).sum()
    gain = ((q.pred_a != q.y) & (q.pred_b == q.y)).sum()
    return dict(reference=str(left), candidate=str(right), recall_delta=d.mean(), lo=lo, hi=hi, lower_above_margin=lo > -TOL, mcnemar_p=binomtest(int(loss), int(loss + gain), 0.5).pvalue if loss + gain else 1.0)
comparisons = pd.DataFrame([paired((name, 'full'), (name, method)) for name in MODELS for method in ['mi', 'corr_mi', 'rf']] + [paired(('Ensemble_optimized', 'full'), ('Ensemble_optimized', 'corr_mi')), paired(('Ensemble_equal', 'corr_mi'), ('Ensemble_weighted', 'corr_mi')), paired(('Ensemble_weighted', 'corr_mi'), ('Ensemble_optimized', 'corr_mi'))])
comparisons.to_csv(OUT / 'statistics.csv', index=False)
display(comparisons.round(4))
```

### Visualization of Paired Recall Differences

This section visualizes the paired recall differences and their bootstrap confidence intervals for the compared model configurations.

- **Data preparation:** Resets the index of the statistical comparison results to create a consistent plotting order.
- **Recall difference visualization:** Plots the mean recall difference between each candidate and reference model in percentage points.
- **Confidence intervals:** Displays the 95% bootstrap confidence intervals as horizontal error bars to illustrate the uncertainty around each estimated difference.
- **Reference lines:** Includes a vertical line at zero to indicate no recall difference and another at -2 percentage points to represent the predefined recall tolerance.
- **Model comparison labels:** Identifies each comparison using the candidate and reference model configurations.

**Purpose:** To visually assess the impact of feature selection and ensemble optimization on malignant-class recall, including whether the estimated differences and their confidence intervals fall within the predefined recall tolerance.

```py
z = comparisons.reset_index(drop=True)
plt.figure(figsize=(10,8))
plt.errorbar(z.recall_delta*100,range(len(z)),xerr=np.vstack([z.recall_delta-z.lo,z.hi-z.recall_delta])*100,fmt='o')
plt.yticks(range(len(z)),z.candidate+' vs '+z.reference,fontsize=8)
plt.axvline(0,linestyle='--')
plt.axvline(-2,linestyle=':')
plt.xlabel('Recall difference (percentage points)')
plt.tight_layout()
plt.show()
```

## Final Model Training and Prediction

### Final Ensemble Training and Prediction Pipeline

This section trains the final reduced ensemble model using the selected feature configuration, prepares it for future predictions, and saves the trained model for reuse.

- **Final model training:** Defines `fit_final()` to train the selected models using stratified cross-validation and the full training dataset.
- **Feature selection:** Fits the models using both full and correlation-filtered Mutual Information (`corr_mi`) configurations, then extracts the selected features for each model.
- **Ensemble configuration:** Uses `ensemble_setup()` to determine the ensemble weights, classification threshold, combined feature set, and whether the threshold constraint is satisfied.
- **Prediction pipeline preparation:** Removes the feature selector from each fitted model pipeline because the required feature selection has already been performed. Stores the selected feature columns alongside the corresponding trained predictors.
- **Reduced prediction function:** Defines `predict_reduced()` to check for missing input features, calculate malignant-class scores for each ensemble member, combine them using the learned weights, and generate final class predictions using the selected threshold.
- **Final model export:** When running outside QUICK mode, trains the final ensemble, displays the number and names of selected features, and saves the complete model bundle as `final_ensemble.joblib`.
- **Prediction verification:** Generates sample predictions using the first rows of the reduced feature dataset to verify that the saved ensemble can produce malignant scores and class labels.

**Purpose:** To build a reusable final ensemble model based on the selected reduced feature set, preserve its trained components and decision threshold, and establish a prediction pipeline for new samples.

```py
def fit_final():
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    with TemporaryDirectory() as tmp:
        fitted, _, _, _ = fit_suite(X, y, inner, Memory(tmp, verbose=0), methods=['full', 'corr_mi'])
        ms, w, t, union, ok = ensemble_setup(fitted, 'corr_mi', X, y, inner)
        packed = []
        for name, m in zip(MODELS, ms):
            cols = fitted[name]['corr_mi'][2]
            predictor = Pipeline([(key, obj) for key, obj in m.steps if key != 'selector'])
            packed.append((name, cols, predictor))
        return dict(models=packed, weights=w, threshold=t, features=union, threshold_constraint_met=ok)

def predict_reduced(bundle, new_X):
    missing = set(bundle['features']) - set(new_X.columns)
    if missing:
        raise ValueError(f'Missing columns: {missing}')
    P = np.array([prob(m, new_X[cols].to_numpy()) for _, cols, m in bundle['models']])
    s = bundle['weights'] @ P
    return pd.DataFrame({'malignant_score': s, 'prediction': (s < bundle['threshold']).astype(int)}, index=new_X.index)

if not QUICK:
    final_bundle = fit_final()
    print("Final unique features:", len(final_bundle["features"]))
    display(pd.DataFrame({"Feature":final_bundle["features"]}))
    dump(final_bundle, OUT / "final_ensemble.joblib")
    display(predict_reduced(final_bundle,X[final_bundle["features"]].head()))

print(final_bundle.keys())
```

### Final Ensemble Weight Analysis

This section displays the contribution of each individual model to the final ensemble prediction.

- **Weight extraction:** Retrieves the optimized ensemble weights stored in the final model bundle.
- **Weight assignment:** Associates each weight with its corresponding model using the model configuration order.
- **Percentage conversion:** Converts the normalized weights into percentages to make their relative contributions easier to interpret.
- **Result presentation:** Displays the model names, numerical weights, and corresponding percentages in a formatted table.

**Purpose:** To examine how much each individual model contributes to the final ensemble prediction and understand the relative importance assigned to each model.

```py
# Display final ensemble weights

weights = final_bundle["weights"]

weights_df = pd.DataFrame({
    "Model": list(MODELS.keys()),
    "Weight": weights
})

weights_df["Weight (%)"] = weights_df["Weight"] * 100

display(weights_df.round(4))
```

### Visualization of Final Ensemble Weights

This section visualizes the relative contribution of each individual classifier to the final ensemble model.

- **Weight visualization:** Creates a bar chart showing the percentage weight assigned to each classification algorithm.
- **Equal voting reference:** Adds a horizontal reference line at 25%, representing the equal contribution that each model would have if four classifiers shared the ensemble weight equally.
- **Model comparison:** Allows the relative contribution of each classifier to be compared visually.
- **Plot formatting:** Adds axis labels, a title, and a legend to improve readability.

**Purpose:** To visually compare the contribution of individual classifiers to the final ensemble and identify whether the optimized weighting scheme favors particular models over equal voting.

```py
plt.figure(figsize=(7, 5))

plt.bar(
    weights_df["Model"],
    weights_df["Weight (%)"],
    color="steelblue"
)

plt.axhline(
    y=25,
    color="red",
    linestyle="--",
    label="Equal voting weight"
)

plt.ylabel("Model Weight (%)")
plt.xlabel("Classification Algorithm")
plt.title("Final Ensemble Model Weights")

plt.legend()
plt.tight_layout()
plt.show()
```

### Final Ensemble Configuration Inspection

This section examines the final ensemble model's selected classification threshold, constraint status, and internal model components.

- **Threshold inspection:** Displays the optimized classification threshold used to convert malignant-class scores into final predictions.
- **Specificity constraint verification:** Reports whether the selected threshold satisfies the predefined specificity constraint.
- **Model structure inspection:** Displays the data type of the stored model collection to verify how the ensemble components are organized.
- **Model component inspection:** Prints the stored model configurations, including their names, selected feature columns, and fitted prediction pipelines.

**Purpose:** To inspect and verify the final ensemble configuration, confirm its threshold-related constraint status, and examine the individual components stored in the final model bundle.

```py
print(
    "Final optimized threshold:",
    final_bundle["threshold"]
)

print(
    "Specificity constraint satisfied:",
    final_bundle["threshold_constraint_met"]
)

print(type(final_bundle["models"]))

print(final_bundle["models"])
```

### Final Ensemble Performance Comparison

This section summarizes the performance of the optimized ensemble model across different feature selection configurations.

- **Result filtering:** Extracts the evaluation results corresponding to the optimized ensemble model.
- **Feature selection comparison:** Compares the full-feature configuration with reduced feature selection methods using the number of input features.
- **Performance metrics:** Displays accuracy, malignant-class recall, specificity, F1-score, and AUC to evaluate different aspects of classification performance.
- **Performance differences:** Includes recall and F1-score changes relative to the full-feature baseline.
- **Feature reduction:** Reports the proportion of features removed compared with the original feature set.
- **Result formatting:** Rounds the numerical values to four decimal places for easier interpretation.

**Purpose:** To assess the trade-off between classification performance and feature reduction in the optimized ensemble model and determine whether reduced configurations maintain competitive predictive performance.

```py
# Final ensemble performance comparison

ensemble_results = comparison[
    comparison["model"] == "Ensemble_optimized"
].copy()

display(
    ensemble_results[
        [
            "method",
            "inputs",
            "accuracy",
            "recall",
            "specificity",
            "f1",
            "auc",
            "recall_delta",
            "f1_delta",
            "reduction"
        ]
    ].round(4)
)
```

### Feature Budget and Performance Across Outer Folds

This section examines the actual number of input features used by the optimized ensemble across outer cross-validation folds and summarizes the corresponding classification performance.

- **Result filtering:** Extracts the outer-fold evaluation results for the optimized ensemble using the correlation-filtered Mutual Information (`corr_mi`) feature selection method.
- **Fold-level performance:** Displays the number of input features, accuracy, malignant-class recall, specificity, F1-score, false negatives, and false positives for each fold.
- **Feature budget analysis:** Calculates the minimum, maximum, and mean number of input features used across the outer folds.
- **Result formatting:** Rounds numerical values to four decimal places for easier comparison.

**Purpose:** To assess the consistency of feature usage across outer cross-validation folds, verify the actual feature budget, and examine how variations in the number of selected features relate to classification performance.

```py
# Check the actual feature budget across outer folds

final_budget = metrics[
    (metrics["model"] == "Ensemble_optimized") &
    (metrics["method"] == "corr_mi")
]

display(
    final_budget[
        [
            "fold",
            "inputs",
            "accuracy",
            "recall",
            "specificity",
            "f1",
            "fn",
            "fp"
        ]
    ].round(4)
)

print("Minimum inputs:", final_budget["inputs"].min())
print("Maximum inputs:", final_budget["inputs"].max())
print("Mean inputs:", final_budget["inputs"].mean())
```

### Model-Specific Feature Usage Analysis

This section examines how the selected features are distributed across the individual classifiers in the final ensemble model.

- **Feature usage matrix:** Creates a binary matrix in which rows represent the unique features in the final ensemble and columns represent individual classifiers. A value of `1` indicates that a feature is used by a particular model, while `0` indicates that it is not.
- **Model-specific feature counts:** Calculates the number of selected features used by each classifier.
- **Unique feature count:** Reports the total number of distinct features included in the final ensemble.
- **Heatmap visualization:** Uses a heatmap to illustrate feature usage across classifiers, making shared and model-specific features easier to identify.
- **Plot formatting:** Adds annotations, axis labels, and a title to improve the readability of the feature usage matrix.

**Purpose:** To investigate how individual classifiers utilize the reduced feature set, identify shared and model-specific features, and understand the feature composition of the final ensemble.

```py
# Model-specific feature usage

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

feature_usage = pd.DataFrame(
    0,
    index=final_bundle["features"],
    columns=[name for name, cols, model
             in final_bundle["models"]]
)

for name, cols, model in final_bundle["models"]:
    feature_usage.loc[cols, name] = 1

display(feature_usage)

print("Number of features per model:")
display(feature_usage.sum())

print(
    "Total unique features:",
    len(feature_usage.index)
)

plt.figure(figsize=(8, 10))

sns.heatmap(
    feature_usage,
    cmap=["#f0f0f0", "#389B83"],
    annot=True,
    fmt="d",
    linewidths=0.5,
    cbar=False,
    vmin=0,
    vmax=1
)

plt.title("Feature Usage Across Final Ensemble Models")
plt.xlabel("Classification Algorithm")
plt.ylabel("Selected Morphological Features")

plt.tight_layout()
plt.show()
```

### Final Model Configuration Summary

This section generates a comprehensive summary of the individual classifiers included in the final ensemble model.

- **Model identification:** Retrieves the name of each classifier stored in the final ensemble.
- **Feature count:** Records the number of selected input features used by each classifier.
- **Ensemble weights:** Associates each classifier with its corresponding optimized ensemble weight.
- **Feature listing:** Stores the complete list of selected features assigned to each model as a comma-separated string.
- **Model configuration:** Extracts and displays the configuration of each fitted classifier from its prediction pipeline.
- **Summary table:** Combines the collected information into a Pandas DataFrame for a structured overview of the final model components.

**Purpose:** To document the final ensemble architecture by summarizing each classifier's configuration, selected features, and relative contribution, providing a clear overview of the trained model.

```py
# Final model configurations

model_details = []

for name, cols, pipeline in final_bundle["models"]:

    model_details.append({
        "Model": name,
        "Number of features": len(cols),
        "Weight": final_bundle["weights"][
            len(model_details)
        ],
        "Features": ", ".join(cols),
        "Model configuration": str(
            pipeline.named_steps["model"]
        )
    })

final_model_summary = pd.DataFrame(model_details)

display(final_model_summary)
```

### Aggregated Out-of-Fold Confusion Matrix Analysis

This section generates aggregated confusion matrices for the full and reduced configurations of the optimized ensemble using repeated out-of-fold predictions.

- **Prediction filtering:** Extracts all out-of-fold predictions belonging to the optimized ensemble model for the `full` and `corr_mi` configurations.
- **Confusion matrix calculation:** Combines the predictions across outer cross-validation folds and calculates the total number of correct and incorrect classifications for each class.
- **Class identification:** Uses Malignant (`0`) and Benign (`1`) as the class labels to maintain consistency with the classification task.
- **Heatmap visualization:** Displays each confusion matrix as a heatmap with annotated counts, distinguishing actual diagnoses from predicted diagnoses.
- **Configuration comparison:** Generates separate confusion matrices to facilitate comparison between the full-feature and reduced-feature ensemble configurations.

**Purpose:** To evaluate the overall classification outcomes of the optimized ensemble across repeated out-of-fold predictions and examine how feature reduction affects the distribution of correct classifications and misclassification errors.

```py
# Aggregated out-of-fold confusion matrices

from sklearn.metrics import confusion_matrix

for method in ["full", "corr_mi"]:

    subset = predictions[
        (predictions["model"] == "Ensemble_optimized") &
        (predictions["method"] == method)
    ]

    cm = confusion_matrix(
        subset["y"],
        subset["pred"],
        labels=[0, 1]
    )

    plt.figure(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Malignant", "Benign"],
        yticklabels=["Malignant", "Benign"]
    )

    plt.title(
        f"Optimized Ensemble — {method}\n"
        "Repeated Out-of-Fold Predictions"
    )

    plt.xlabel("Predicted diagnosis")
    plt.ylabel("Actual diagnosis")

    plt.tight_layout()
    plt.show()
```

### Final Reduced Model Verification and Input Reduction

This section verifies the functionality of the final reduced ensemble model by comparing its predictions using the original and reduced input feature sets.

- **Feature extraction:** Retrieves the features required by the final ensemble and creates a reduced dataset containing only those features.
- **Prediction consistency check:** Generates predictions using both the original dataset and the reduced dataset to verify that removing unused features does not change the model outputs.
- **Prediction equality verification:** Uses assertions to confirm that both input configurations produce identical class predictions and numerically equivalent malignant-class scores.
- **Feature budget validation:** Checks that the final ensemble uses no more than 15 input features.
- **Feature reduction calculation:** Calculates the percentage reduction in the number of input features relative to the original 30-feature dataset.
- **Input dimension comparison:** Displays the original and reduced dataset dimensions and reports whether the predictions remain identical.
- **Reduction visualization:** Creates a bar chart comparing the number of features in the original dataset with the final reduced input.

**Purpose:** To verify that the final ensemble can operate using only its selected features without changing its predictions, while quantifying and visualizing the reduction in input dimensionality.

```py
# Verify the final reduced model

required_features = final_bundle["features"]

X_reduced_final = X[required_features].copy()

pred_full_input = predict_reduced(
    final_bundle,
    X
)

pred_reduced_input = predict_reduced(
    final_bundle,
    X_reduced_final
)

assert len(required_features) <= 15

assert np.array_equal(
    pred_full_input["prediction"],
    pred_reduced_input["prediction"]
)

assert np.allclose(
    pred_full_input["malignant_score"],
    pred_reduced_input["malignant_score"]
)

print("Original input shape:", X.shape)

print(
    "Reduced input shape:",
    X_reduced_final.shape
)

print(
    "Feature reduction:",
    f"{1 - len(required_features) / 30:.2%}"
)

print("Identical predictions:", True)

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Original Dataset", "Final Reduced Input"],
    [X.shape[1], X_reduced_final.shape[1]],
    color=["steelblue", "seagreen"]
)

plt.bar_label(bars)

plt.ylabel("Number of Original Features")
plt.title("Final Model Input Reduction")
plt.ylim(0, 35)

plt.tight_layout()
plt.show()
```

### Saved Model Reproducibility Verification

This section verifies that the saved final ensemble model can be successfully reloaded and reproduces the same predictions as the original in-memory model.

- **Model loading:** Loads the previously saved ensemble model from `final_ensemble.joblib` using Joblib.
- **Prediction generation:** Uses the loaded model bundle to generate predictions and malignant-class scores from the reduced input dataset.
- **Prediction consistency check:** Compares the predictions from the loaded model with those generated by the original in-memory model using `np.array_equal`.
- **Score consistency check:** Uses `np.allclose` to verify that the malignant-class scores produced by both model instances are numerically equivalent.
- **Model verification summary:** Reports successful loading, prediction consistency, score consistency, and the number of required input features.

**Purpose:** To confirm that the exported ensemble model can be reloaded and reused without changing its prediction behavior, ensuring reproducibility and reliability of the saved model artifact.

```py
# Verify saved model reproducibility

from joblib import load

loaded_bundle = load(OUT / "final_ensemble.joblib")

loaded_predictions = predict_reduced(
    loaded_bundle,
    X_reduced_final
)

assert np.array_equal(
    pred_reduced_input["prediction"],
    loaded_predictions["prediction"]
)

assert np.allclose(
    pred_reduced_input["malignant_score"],
    loaded_predictions["malignant_score"]
)

print("Model successfully loaded.")
print("Identical predictions: True")
print("Identical malignant scores: True")
print("Required features:",
      len(loaded_bundle["features"]))
```



















