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
