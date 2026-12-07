import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
print("DATA VALIDATION AND DIMENSIONALITY REDUCTION")
print("-"*50)
file_path="input_data.csv"
try:
   df=pd.read_csv(file_path)
   print("\nDataset loaded successfully!")
except FileNotFoundError:
  print("\nError:Dataset file not found!")
  print("Please palce input_data.csv in the project folder.")
  raise SystemExit
print("\nOriginal Dataset:")
print(df.head())
print("\nDataset Shape:",df.shape)
print("\nColumn Data Types:")
print(df.dtypes)
print("\nDATA VALIDATION")
print("-"*50)
if not df.columns.is_unique:
   raise ValueError("Duplicate column names detected!")
if not all(pd.api.types.is_numeric_dtype(dtype)
       for dtype in df.dtypes):
   raise TypeError("All columns must contain numerical data!")
if df.isnull().values.any():
   raise ValueError("Missing values detected in the dataset!")
print("Data validation successful!")
print("All columns contain valid numerical data.")
scaler=StandardScaler()
scaled_data=scaler.fit_transform(df)
print("\nFeature scaling completed!")
pca=PCA(n_components=0.95)
reduced_data=pca.fit_transform(scaled_data)
print("\nPCA applied successfully!")
print("\nDIMENSIONALITY REDUCTION RESULTS")
print("-"*50)
print("Original Number of Features:",df.shape[1])
print("Reduced Number of Features:",reduced_data.shape[1])
print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("\nCumulative Explained Variance:")
print(np.sum(pca.explained_variance_ratio_))
print("\nVariance Preserved:{:.2f}%".format(
  np.sum(pca.explained_variance_ratio_)*100
))
columns=[
    f"Principal_Component_{i+1}"
    for i in range(reduced_data.shape[1])
]
reduced_df=pd.DataFrame(
    reduced_data,
    columns=columns
)
print("\nTransformed Dataset:")
print(reduced_df.head())
reduced_df.to_csv("pca_output.csv,index=False")
print("\nTransformed dataset saved as pca_output.csv")
print("\nPROGRAM EXECUTED SUCCESSFULLY!")





