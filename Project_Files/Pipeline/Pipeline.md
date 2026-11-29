# Breast-Tumor-Fatures Project Codes
### Load and Explore the Breast Cancer Wisconsin Dataset

This code loads the Breast Cancer Wisconsin dataset from scikit-learn and converts it into a Pandas DataFrame for data exploration and analysis.
- **Dataset loading:** Imports the Breast Cancer Wisconsin dataset using load_breast_cancer(as_frame=True).
- **Data preparation:** Creates a copy of the dataset as a Pandas DataFrame.
- **Dataset overview:** Displays the dataset dimensions (number of rows and columns) and the first five rows.
- **Diagnosis distribution:** Counts the number of samples in each target class to examine the distribution of diagnoses.

**Purpose:** To perform an initial inspection of the dataset and understand its structure and target variable distribution before proceeding with exploratory data analysis (EDA) and machine learning.

 ```py
import pandas as pd
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
df = data.frame.copy()

print("Dataset shape:", df.shape)
print("\nFirst five rows:")
display(df.head())

print("\nDiagnosis distribution:")
print(df["target"].value_counts())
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


