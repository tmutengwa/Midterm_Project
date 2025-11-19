# %%
import logging
import sys
from pathlib import Path
from IPython.display import display
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder

import pandas as pd
import numpy as np
import joblib

import xgboost as xgb 
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# --- 1. Configure Logging ---
# This setup will log to 'app.log' AND the console.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("data.log", mode='a'), # Log to app.log (append mode)
        logging.StreamHandler(sys.stdout)       # Log to the console (stdout)
    ]
)
logger = logging.getLogger(__name__)

# --- 2. Define .env File Path ---
# Assumes config.py is in '.../WindSafePro/core/'
# and .env is in '.../Projects/'
CONFIG_DIR = Path.cwd()
BASE_DIR = CONFIG_DIR / "Midterm_project"

# %%
def load_and_explore_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the train and test datasets and performs initial data exploration.

    Args:
        train_path (str): File path for the training data CSV.
        test_path (str): File path for the test data CSV.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The loaded train and test DataFrames.
    """
    print("## 🚀 Data Loading and Initial Exploration ##")

    # Load the datasets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"\nSuccessfully loaded {train_path} and {test_path}.\n")

    # Display info and head for train data
    print("### Train Data Info ###")
    print(train_df.info())
    print("\n### Train Data Head ###")
    display(train_df.head())

    # Display info and head for test data
    print("\n### Test Data Info ###")
    print(test_df.info())
    print("\n### Test Data Head ###")
    display(test_df.head())

    # Check for missing values
    print("\n### Missing Values in Train Data ###")
    display(train_df.isnull().sum())
    print("\n### Missing Values in Test Data ###")
    display(test_df.isnull().sum())
    
    return train_df, test_df

# %%
# Helper function for imputing zero-visibility (kept from original code)
def impute_visibility(cols, visibility_avg):
    """Replaces 0 Item_Visibility values with the item's average visibility."""
    visibility = cols.iloc[0]
    item = cols.iloc[1]
    
    # Check if the item is present in the average visibility table
    if item in visibility_avg.index:
        avg_vis = visibility_avg.loc[item]['Item_Visibility']
    else:
        # Fallback: if the item is new in the test set, use the overall mean
        avg_vis = visibility_avg['Item_Visibility'].mean() 
        
    if visibility == 0:
        return avg_vis
    else:
        return visibility

# %%
def preprocess_data(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs data cleaning, imputation, standardization, and feature engineering.

    Args:
        train_df (pd.DataFrame): The original training data.
        test_df (pd.DataFrame): The original test data.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The cleaned train and test DataFrames.
    """
    print("\n## ✨ Data Preprocessing and Cleaning ##")

    # Combine train and test for easier preprocessing
    train_df['source'] = 'train'
    test_df['source'] = 'test'
    # Retain the target column in the combined data for easy separation later
    data = pd.concat([train_df, test_df], ignore_index=True)

    print("Data combined for consistent preprocessing...")
    
    # 1. Impute Missing Values
    # Item_Weight: Fill with mean
    data['Item_Weight'] = data['Item_Weight'].fillna(data['Item_Weight'].mean())

    # Outlet_Size: Fill with mode
    outlet_size_mode = data['Outlet_Size'].mode()[0]
    data['Outlet_Size'] = data['Outlet_Size'].fillna(outlet_size_mode)
    
    print("Missing values in 'Item_Weight' and 'Outlet_Size' imputed.")

    # 2. Standardize Item_Fat_Content
    data['Item_Fat_Content'] = data['Item_Fat_Content'].replace({
        'LF': 'Low Fat', 
        'low fat': 'Low Fat', 
        'reg': 'Regular'
    })
    
    print("'Item_Fat_Content' standardized.")

    # 3. Item_Visibility: Replace 0s with mean visibility for that item identifier
    visibility_avg = data.pivot_table(values='Item_Visibility', index='Item_Identifier', aggfunc='mean')
    
    # Apply the helper function using a lambda to pass the required arguments
    data['Item_Visibility'] = data[['Item_Visibility', 'Item_Identifier']].apply(
        lambda x: impute_visibility(x, visibility_avg), axis=1
    )
    
    print("Zero 'Item_Visibility' values replaced with item-specific means.")

    # 4. Feature Engineering: Outlet_Age
    data['Outlet_Age'] = 2013 - data['Outlet_Establishment_Year']
    print("'Outlet_Age' feature created.")

    # Separate back into train and test
    train_cleaned = data.loc[data['source']=='train'].drop('source', axis=1)
    
    # Keep only the columns present in the test set (excluding the target and source columns)
    test_cleaned = data.loc[data['source']=='test'].drop(['Item_Outlet_Sales', 'source'], axis=1) 
    
    print("\nData preprocessing complete. Data separated back into train and test sets.")
    return train_cleaned, test_cleaned

# %%

def load_and_explore_data(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads the train and test datasets and performs initial data exploration.

    Args:
        train_path (str): File path for the training data CSV.
        test_path (str): File path for the test data CSV.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The loaded train and test DataFrames.
    """
    print("## 🚀 Data Loading and Initial Exploration ##")

    # Load the datasets
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    print(f"\nSuccessfully loaded {train_path} and {test_path}.\n")

    # Display info and head for train data
    print("### Train Data Info ###")
    print(train_df.info())
    print("\n### Train Data Head ###")
    display(train_df.head())

    # Display info and head for test data
    print("\n### Test Data Info ###")
    print(test_df.info())
    print("\n### Test Data Head ###")
    display(test_df.head())

    # Check for missing values
    print("\n### Missing Values in Train Data ###")
    display(train_df.isnull().sum())
    print("\n### Missing Values in Test Data ###")
    display(test_df.isnull().sum())
    
    return train_df, test_df

# Helper function for imputing zero-visibility (kept from original code)
def impute_visibility(cols, visibility_avg):
    """Replaces 0 Item_Visibility values with the item's average visibility."""
    visibility = cols.iloc[0]
    item = cols.iloc[1]
    
    # Check if the item is present in the average visibility table
    if item in visibility_avg.index:
        avg_vis = visibility_avg.loc[item]['Item_Visibility']
    else:
        # Fallback: if the item is new in the test set, use the overall mean
        avg_vis = visibility_avg['Item_Visibility'].mean() 
        
    if visibility == 0:
        return avg_vis
    else:
        return visibility

def preprocess_data(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Performs data cleaning, imputation, standardization, and feature engineering.

    Args:
        train_df (pd.DataFrame): The original training data.
        test_df (pd.DataFrame): The original test data.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: The cleaned train and test DataFrames.
    """
    print("\n## ✨ Data Preprocessing and Cleaning ##")

    # Combine train and test for easier preprocessing
    train_df['source'] = 'train'
    test_df['source'] = 'test'
    # Retain the target column in the combined data for easy separation later
    data = pd.concat([train_df, test_df], ignore_index=True)

    print("Data combined for consistent preprocessing...")
    
    # 1. Impute Missing Values
    # Item_Weight: Fill with mean
    data['Item_Weight'] = data['Item_Weight'].fillna(data['Item_Weight'].mean())

    # Outlet_Size: Fill with mode
    outlet_size_mode = data['Outlet_Size'].mode()[0]
    data['Outlet_Size'] = data['Outlet_Size'].fillna(outlet_size_mode)
    
    print("Missing values in 'Item_Weight' and 'Outlet_Size' imputed.")

    # 2. Standardize Item_Fat_Content
    data['Item_Fat_Content'] = data['Item_Fat_Content'].replace({
        'LF': 'Low Fat', 
        'low fat': 'Low Fat', 
        'reg': 'Regular'
    })
    
    print("'Item_Fat_Content' standardized.")

    # 3. Item_Visibility: Replace 0s with mean visibility for that item identifier
    visibility_avg = data.pivot_table(values='Item_Visibility', index='Item_Identifier', aggfunc='mean')
    
    # Apply the helper function using a lambda to pass the required arguments
    data['Item_Visibility'] = data[['Item_Visibility', 'Item_Identifier']].apply(
        lambda x: impute_visibility(x, visibility_avg), axis=1
    )
    
    print("Zero 'Item_Visibility' values replaced with item-specific means.")

    # 4. Feature Engineering: Outlet_Age
    data['Outlet_Age'] = 2013 - data['Outlet_Establishment_Year']
    print("'Outlet_Age' feature created.")

    # Separate back into train and test
    train_cleaned = data.loc[data['source']=='train'].drop('source', axis=1)
    
    # Keep only the columns present in the test set (excluding the target and source columns)
    test_cleaned = data.loc[data['source']=='test'].drop(['Item_Outlet_Sales', 'source'], axis=1) 
    
    print("\nData preprocessing complete. Data separated back into train and test sets.")
    return train_cleaned, test_cleaned


def perform_eda(train_df: pd.DataFrame):
    """
    Generates exploratory data analysis (EDA) visualizations and saves them as files.

    Args:
        train_df (pd.DataFrame): The cleaned training data with the target variable.
    """
    print("\n## 📊 Exploratory Data Analysis (EDA) ##")
    sns.set_style("whitegrid") # Set a consistent style for the plots

    # 1. Target Variable Distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(data=train_df, x='Item_Outlet_Sales', kde=True)
    plt.title('Distribution of Item_Outlet_Sales')
    plt.xlabel('Sales')
    plt.ylabel('Frequency')
    plt.savefig('sales_distribution.png')
    print("1. Target Distribution plot saved as 'sales_distribution.png'.")

    # 2. Correlation Matrix (Numerical Features)
    plt.figure(figsize=(10, 8))
    # Select numerical columns and drop the year column
    numerical_cols = train_df.select_dtypes(include=[np.number]).drop(columns=['Outlet_Establishment_Year'])
    corr_matrix = numerical_cols.corr()
    # Create mask for the upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=0) 
    
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap='coolwarm',
        cbar_kws={"shrink": .8}
    )

    plt.title('Correlation Matrix of Numerical Features')
    plt.savefig('correlation_matrix.png')
    print("2. Correlation Matrix plot saved as 'correlation_matrix.png'.")
     # A visual example of the output

    # 3. Categorical Feature: Outlet_Type vs Sales
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='Outlet_Type', y='Item_Outlet_Sales', data=train_df)
    plt.title('Outlet Type vs Sales')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout() # Adjust layout to prevent labels from being cut off
    plt.savefig('outlet_type_vs_sales.png')
    print("3. Outlet Type vs Sales box plot saved as 'outlet_type_vs_sales.png'.")

    # 4. Categorical Feature: Item_Fat_Content vs Sales
    plt.figure(figsize=(6, 6))
    sns.boxplot(x='Item_Fat_Content', y='Item_Outlet_Sales', data=train_df)
    plt.title('Item Fat Content vs Sales')
    plt.savefig('fat_content_vs_sales.png')
    print("4. Item Fat Content vs Sales box plot saved as 'fat_content_vs_sales.png'.")
    
    print("\nEDA complete. All plots saved to the current directory.")

# --- Main Execution Block ---

if __name__ == '__main__':
    
    TRAIN_FILE = 'train_v9rqX0R.csv'
    TEST_FILE = 'test_AbJTz2l.csv'
    
    # 1. Load and Explore Data
    try:
        train_original, test_original = load_and_explore_data(TRAIN_FILE, TEST_FILE)
    except FileNotFoundError as e:
        print(f"\n🛑 Error: One or both files not found. Please check paths: {e}")
        # Stop execution if files are not found
        exit() 
    
    print("\n" + "="*50 + "\n")

    # 2. Preprocess Data
    train_cleaned_df, test_cleaned_df = preprocess_data(train_original.copy(), test_original.copy())

    print("\n" + "="*50 + "\n")
    
    # 3. Perform EDA on Cleaned Training Data
    perform_eda(train_cleaned_df)

    print("\nFinal DataFrames available: train_cleaned_df, test_cleaned_df")

# %%
# --- Helper Function to mimic initial cleaning/feature engineering from preprocess_data ---

def initial_data_preparation(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs initial cleaning and feature engineering before the ML pipeline.
    This ensures features like 'Outlet_Age' and 'Item_Category' are present.
    """
    data = train_df.copy() # Work on a copy

    # 1. Feature Engineering: Outlet_Age (Crucial step from previous functions)
    data['Outlet_Age'] = 2013 - data['Outlet_Establishment_Year']
    
    # 2. Extract Item_Category (based on Item_Identifier)
    # This is a common and helpful step often done before the ML pipeline.
    data['Item_Category'] = data['Item_Identifier'].apply(lambda x: x[:2])

    # 3. Standardization: Item_Fat_Content (Crucial step from previous functions)
    data['Item_Fat_Content'] = data['Item_Fat_Content'].replace({
        'LF': 'Low Fat', 
        'low fat': 'Low Fat', 
        'reg': 'Regular'
    })

    return data

# %%
def train_model(train_path: str = 'train_v9rqX0R.csv'):
    """
    Loads data, prepares features, defines and evaluates multiple models using 
    cross-validation, selects the best model, and saves the final pipeline.
    """
    print("## 🚀 Model Training Pipeline Started ##")
    
    # 1. Load Data
    print("Loading data...")
    try:
        train_df = pd.read_csv(train_path)
    except FileNotFoundError:
        print(f"🛑 Error: Training file not found at {train_path}")
        return

    # 2. Initial Feature Engineering/Cleaning (Outside the pipeline)
    print("Performing initial feature engineering...")
    train_processed = initial_data_preparation(train_df)

    # 3. Separate Target and Feature Matrix
    X = train_processed.drop('Item_Outlet_Sales', axis=1)
    y = train_processed['Item_Outlet_Sales']

    # 4. Define Feature Sets for Pipeline
    # NOTE: These columns must be present in X after 'initial_data_preparation'
    numeric_features = ['Item_Weight', 'Item_Visibility', 'Item_MRP', 'Outlet_Age']
    categorical_features = ['Item_Fat_Content', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type', 'Item_Category']

    # 5. Define Preprocessing Pipeline
    
    # Impute missing values with mean, then scale (StandardScaler)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()) 
    ]) 
    
    # Impute missing categorical values with mode, then One-Hot Encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        # handle_unknown='ignore' is crucial here for unseen test data
        ('onehot', OneHotEncoder(handle_unknown='ignore')) 
    ])

    # Combine transformers using ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        # Drop columns not specified in feature sets (e.g., Identifiers, Year)
        remainder='drop' 
    )

    # 6. Define Candidate Models 🥇
    models = {
        'LinearRegression': LinearRegression(),
        'DecisionTree': DecisionTreeRegressor(random_state=42),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        'GradientBoosting': GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42, n_jobs=-1, objective='reg:squarederror') 
    }

    best_model_name = None
    best_rmse = float('inf')
    best_pipeline = None
    
    # K-Fold Cross-Validation setup
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    # 7. Evaluate and Select Model
    print("\nStarting K-Fold Cross-Validation for model selection...")
    
    for name, regressor in models.items():
        
        # Create a full pipeline for the current model: Preprocessor + Regressor
        full_pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', regressor)
        ])
        
        # Calculate scores using cross-validation
        # Use 'neg_mean_squared_error' as cross_val_score maximizes the score
        scores = -cross_val_score(full_pipeline, X, y, cv=kf, 
                                  scoring='neg_mean_squared_error', n_jobs=-1)
        
        # Convert negative MSE to positive RMSE (Root Mean Squared Error)
        rmse_scores = np.sqrt(scores)
        mean_rmse = rmse_scores.mean()
        
        print(f"  {name} Mean RMSE: {mean_rmse:.4f}")
        
        # Check if the current model is the best
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_model_name = name
            best_pipeline = full_pipeline

    print(f"\n--- Best Model Selected: **{best_model_name}** with RMSE: {best_rmse:.4f} ---")
    
    # 8. Train the best model on the full training set
    print("Retraining best model on full dataset and saving...")
    best_pipeline.fit(X, y)

    # 9. Save the Best Pipeline
    # Ensure the 'models' directory exists before saving
    import os
    os.makedirs('models', exist_ok=True) 
    joblib.dump(best_pipeline, 'models/model.pkl') 
    print("Best model pipeline saved to models/model.pkl")

# %%
if __name__ == "__main__":
    train_model()

# %%


# %%


# %%


# %%



