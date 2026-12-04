Mobile Phone Data Preprocessing
A Python project focused on mobile phone data cleaning, statistical analysis, feature engineering, feature scaling, and dimensionality reduction using PCA.
Project Overview
This project explores and prepares mobile phone specification data for further data analysis and machine learning tasks.
The dataset contains mobile phone specifications such as battery power, RAM, screen dimensions, camera details, and connectivity features.
Technologies Used

Python
NumPy
Pandas
Matplotlib
Seaborn
Scikit-learn

Project Workflow

Data Inspection: Examined dataset structure, data types, missing values, and duplicates.
Data Cleaning: Identified and handled invalid zero values.
Statistical Analysis: Calculated mean, standard deviation, and correlation with the target.
Feature Engineering: Created three additional features:

Screen Area
Pixel Count
Battery per Weight


Feature Scaling: Applied StandardScaler and MinMaxScaler.
Dimensionality Reduction: Applied Principal Component Analysis (PCA).

Key Results



Stage
Number of Features




Original features
20


After feature engineering
23


After PCA
18




Dataset records: 2,000
Training records: 1,600
Testing records: 400
Variance retained after PCA: 96.36%

## Visual Results

### Feature Scaling
![Scaling Comparison](scaling_comparison.png)

### PCA Explained Variance
![PCA Explained Variance](pca_explained_variance.png)

### Correlation Before and After PCA
![Correlation Comparison](correlation_comparison.png)

Project Files

project_24.py – Main Python source code
feature_statistics.csv – Statistical analysis results
scaling_comparison.png – Scaling visualization
pca_explained_variance.png – PCA visualization
correlation_comparison.png – Correlation heatmaps
PDH_P24_26SCSE1180921_Shakti_Kumar_Singh.pdf – Project report

Dataset
Mobile Price Classification dataset from Kaggle:
https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification
Author
Shakti Kumar Singh
B.Tech CSE (AI & ML)
Galgotias University
