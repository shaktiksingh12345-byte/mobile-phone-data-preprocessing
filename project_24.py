#PROJECT 24: preparing mobile phone specification data 

#1. Importing libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA

# 2. loading dataset 

df_raw = pd.read_csv("train.csv")

#creating a working copy 

df = df_raw.copy()

# Split dataset into training and testing indices

train_idx, test_idx = train_test_split(
    df.index,
    test_size=0.2,
    random_state=42,
    stratify=df["price_range"]
)

print("Training records:", len(train_idx))
print("Testing records:", len(test_idx))


print("dataset loaded successfully")

# 3. display first 5 rows

print("\nfirst 5 rows")
print(df.head())

# 4. dataset dimensions

print("\ncolumn names:")
print(df.columns.tolist())

# 6. dataset information

print("\ndataset information:")
df.info()

#7. missing values

print("\nmissing values:")
print(df.isnull().sum())

#8. statistical summary

print("\nstatistical summary:")
print(df.describe())

#9. duplicate records

print("\nduplicate records:")
print(df.duplicated().sum())

#10. price range distribution

print("\nprice range distribution:")
print(df["price_range"].value_counts().sort_index())

# practically a mobile phone cannot have a screen width(sw) of zero or pixel hieght(ph) of zero.

                                                     #part 2: DATA CLEANING


#1. checking impossible zero values

print("\n--- Checking Impossible Values ----")

print("zero pixel height:",(df["px_height"] == 0).sum())
print("zero pixel widths:",(df["sc_w"] == 0).sum())

(df["px_height"] == 0).sum()

# 2. replacing impossible values with NaN

df["px_height"] = df["px_height"].replace(0, np.nan)
df["sc_w"] = df["sc_w"].replace(0, np.nan)

# Calculate medians using training data only

sc_w_median = df.loc[train_idx, "sc_w"].median()

px_height_median = df.loc[train_idx, "px_height"].median()


# Fill missing values

df["sc_w"] = df["sc_w"].fillna(sc_w_median)

df["px_height"] = df["px_height"].fillna(px_height_median)


print("\nImpossible values handled successfully!")

#4. checking duplicate records

print("\nduplicate records before removal:",df.duplicated().sum())

# 5. removing duplicate records
df = df.drop_duplicates()
print("duplicate records after removal:",df.duplicated().sum())

# 6. final verification

print("\n--- cleaning summary ---")

print("original dataset shape:", df_raw.shape)
print("cleaned dataset shape:", df.shape)

print("\nmissing values:")
print(df.isnull().sum())

print("\nzero screen widths:",(df["sc_w"] == 0).sum())

print("\nzero pixel height:",(df["px_height"] == 0).sum())


# ==========================================
# PART 3: NUMPY STATISTICS AND CORRELATION
# ==========================================

print("\n======== NUMPY STATISTICS =========")

features = df.drop(columns=["price_range"])

statistics = []

for column in features.columns:
    mean_value = np.mean(df[column])
    std_value = np.std(df[column])
    correlation = np.corrcoef(
        df[column],
        df["price_range"]
    )[0, 1]

    statistics.append({
        "feature": column,
        "mean": mean_value,
        "standard deviation": std_value,
        "correlation with price": correlation
    })

#convert results into dataframe
stats_df = pd.DataFrame(statistics)

#display all statistics
print("\nfeature statistics:")
print(stats_df.round(3).to_string(index=False))   # always F in uppercase for false

#sort features by absolute correlation
print("\n============ TOP RELATED FEATURES =================")

top_features = stats_df.reindex(stats_df["correlation with price"].abs().sort_values(ascending=False).index)            # always F in uppercase for false


print(top_features.head(10).round(3).to_string(index=False))


# Save statistical results
os.makedirs("outputs", exist_ok=True)

stats_df.to_csv(
    "outputs/feature_statistics.csv",
    index=False
)

print("\nStatistics saved successfully!")

# ==========================================
# PART 4: FEATURE ENGINEERING
# ==========================================

print("\n============ FEATURE ENGINEERING =============")

#store original feature names 
base_feature_cols = df.drop(columns=["price_range"]).columns.tolist()

# Create new features
df["screen_area"] = df["sc_h"] * df["sc_w"]

df["pixel_count"] = df["px_height"] * df["px_width"]

df["battery_per_weight"] = (df["battery_power"] / df["mobile_wt"])

#dispay new features
print("\nNewly created Features:")

print(df[["screen_area", "pixel_count", 'battery_per_weight']].head())

#Compare Feature Counts
print("\nOriginal feature count:", len(base_feature_cols))

print("new feature count:", len(df.drop(columns=["price_range"]).columns))

print("\nupdated dataset shape:", df.shape)

print("\nFeature engineering completed successfully!")

# ==========================================
# PART 5: FEATURE SCALING
# ==========================================

print("\n=========== Feature Scaling ============")

# select input features (exclude target)
feature_cols = df.drop(columns=["price_range"]).columns.tolist()

x = df[feature_cols]

# Separate training and testing data 
x_train = x.loc[train_idx]
x_test = x.loc[test_idx]

print("Training data shape:", x_train.shape)
print("Testing data shape:", x_test.shape)

#create scalar objects
standard_scaler = StandardScaler()
minmax_scaler = MinMaxScaler()

# Apply StandardScalar
x_train_standard = standard_scaler.fit_transform(x_train)
x_test_standard = standard_scaler.transform(x_test)

#Apply MinMaxScalar
x_train_minmax = minmax_scaler.fit_transform(x_train)
x_test_minmax = minmax_scaler.transform(x_test)

print("\nScaling completed successfully!")

print("Standard scaled shape:", x_train_standard.shape)
print("MinMax scaled shape:", x_train_minmax.shape)

#verify standardscaler
print("\n----- standardscaler verification -----")

print("mean of first 5 features:")
print(np.mean(x_train_standard, axis=0)[:5])

print("\nStandard deviation of first 5 features.")
print(np.std(x_train_standard, axis=0)[:5])

# Verify MinMaxScaler
print("\n--- MinMaxScaler Verification ---")

print("Minimum of first 5 features:")
print(np.min(x_train_minmax, axis=0)[:5])

print("\nMaximum of first 5 features:")
print(np.max(x_train_minmax, axis=0)[:5])

# compare distribution of RAM

ram_index = feature_cols.index("ram")

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.hist(x_train["ram"], bins=20)
plt.title("original RAM")
plt.xlabel("RAM")
plt.ylabel("frequency")

plt.subplot(1, 3, 2)
plt.hist(x_train_standard[:, ram_index], bins=20)
plt.title("standardscaler RAM")
plt.xlabel("scaled RAM")

plt.subplot(1, 3, 3)
plt.hist(x_train_minmax[:, ram_index], bins=20)
plt.title("MinMaxScaler RAM")
plt.xlabel("Scaled RAM")

plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/scaling_comparison.png")

plt.show()

print("Scaling comparison graph saved successfully!")

# ==========================================
# PART 6: PRINCIPAL COMPONENT ANALYSIS
# ==========================================

print("\n========== PCA ==========")

#apply PCA to training data
pca_full = PCA(random_state=42)

pca_full.fit(x_train_standard)

#calculating cumulative explained variance
cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)

#find components needed for 95% variance
n_components_95 = (np.argmax(cumulative_variance >= 0.95) + 1)

print("original feature count:", x_train_standard.shape[1])
print("components needed for 95% variance:", n_components_95)

print("Explained variance:",round(cumulative_variance[n_components_95 - 1] * 100, 2),"%")


# Create PCA with selected components
pca = PCA(n_components=n_components_95,random_state=42)

# Transform training data
x_train_pca = pca.fit_transform(x_train_standard)

# Transform testing data
x_test_pca = pca.transform(x_test_standard)

print("\nPCA transformation completed!")

print("Original training shape:", x_train_standard.shape)
print("PCA training shape:", x_train_pca.shape)

print("Original testing shape:", x_test_standard.shape)
print("PCA testing shape:", x_test_pca.shape)


# Plot cumulative explained variance

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance,
    marker="o"
)

# 95% variance reference line
plt.axhline(
    y=0.95,
    linestyle="--",
    label="95% Variance"
)

plt.axvline(
    x=n_components_95,
    linestyle="--",
    label=f"{n_components_95} Components"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")

plt.title("PCA Explained Variance")

plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig("outputs/pca_explained_variance.png")

plt.show()

print("PCA explained variance graph saved successfully!")


# ==========================================
# PART 7: VALIDATION AND COMPARISON
# ==========================================

print("\n========== FINAL VALIDATION ==========")

print("Original feature count:", len(base_feature_cols))

print("After feature engineering:", len(feature_cols))

print("After PCA:", x_train_pca.shape[1])

print("\nTraining data before PCA:", x_train_standard.shape)

print("Training data after PCA:", x_train_pca.shape)

print("\nTesting data before PCA:", x_test_standard.shape)

print("Testing data after PCA:", x_test_pca.shape)


# ==========================================
# CORRELATION HEATMAPS: BEFORE AND AFTER PCA
# ==========================================

print("\n========== CORRELATION COMPARISON ==========")

# Before PCA
before_pca_df = pd.DataFrame(x_train_standard,columns=feature_cols)

before_corr = before_pca_df.corr()

# After PCA
pca_columns = [f"PC{i+1}" for i in range(x_train_pca.shape[1])]

after_pca_df = pd.DataFrame(x_train_pca,columns=pca_columns)

after_corr = after_pca_df.corr()

# Create heatmaps
plt.figure(figsize=(20, 8))

plt.subplot(1, 2, 1)

sns.heatmap(before_corr,cmap="coolwarm",center=0)

plt.title("Correlation Before PCA")

plt.subplot(1, 2, 2)

sns.heatmap(after_corr,cmap="coolwarm",center=0)

plt.title("Correlation After PCA")

plt.tight_layout()

plt.savefig("outputs/correlation_comparison.png")

plt.show()

print("Correlation heatmaps saved successfully!")
