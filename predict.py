# %%
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import uvicorn

# %%


# --- Load Model and Initialize App ---

# Path for Docker and production use: 'models/model.pkl'
CONFIG_DIR = Path.home() / 'Projects' 
MODEL_PATH = CONFIG_DIR / 'Midterm_project/models/model.pkl'

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"Error: model.pkl not found at {MODEL_PATH}. Service will not function.")
    model = None

# Initialize FastAPI app
app = FastAPI(
    title="BigMart Sales Prediction API",
    version="1.0"
)

# %%
# ---  Define Input Data Schema ---

class ItemData(BaseModel):
    """
    Defines the strict input schema for a single product-outlet data point.
    Optional types handle expected missing values (imputed by the pipeline).
    """
    Item_Identifier: str
    Item_Weight: Optional[float]
    Item_Fat_Content: str
    Item_Visibility: float
    Item_Type: str
    Item_MRP: float
    Outlet_Identifier: str
    Outlet_Establishment_Year: int
    Outlet_Size: Optional[str]
    Outlet_Location_Type: str
    Outlet_Type: str

class PredictionRequest(BaseModel):
    """Defines the structure for the request body (a list of data points)."""
    data: List[ItemData]

# --- Preprocessing Functions (Must match train.py) ---

def initial_cleaning(data_df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs initial feature engineering steps *before* the Scikit-learn pipeline.
    This logic must exactly match the initial cleaning in src/train.py.
    """
    df = data_df.copy()
    
    # Standardize Item_Fat_Content
    df['Item_Fat_Content'] = df['Item_Fat_Content'].replace(
        {'LF': 'Low Fat', 'low fat': 'Low Fat', 'reg': 'Regular'}
    )
    
    # Create Item_Category from Item_Identifier
    df['Item_Category'] = df['Item_Identifier'].apply(lambda x: x[:2])
    df['Item_Category'] = df['Item_Category'].map(
        {'FD': 'Food', 'NC': 'Non-Consumable', 'DR': 'Drinks'}
    )
    
    # Create Outlet_Age
    df['Outlet_Age'] = 2013 - df['Outlet_Establishment_Year']
    
    # Handle Item_Visibility 0 values (replace with NaN for pipeline imputer)
    # The pipeline's imputer will fill these NaNs
    df['Item_Visibility'] = df['Item_Visibility'].replace(0, np.nan)
    
    # Drop columns that are handled or not needed for the pipeline input
    df = df.drop(['Item_Identifier', 'Outlet_Establishment_Year', 'Item_Type', 'Outlet_Identifier'], axis=1)

    return df

# %%
# --- Prediction Endpoint ---

@app.post("/predict", tags=["Prediction"])
async def predict_sales(request: PredictionRequest):
    """
    Receives a list of product-outlet data points and returns the predicted sales
    for each using the trained Gradient Boosting model.
    """
    if model is None:
        return {"error": "Model not loaded. Service is unavailable."}, 500

    try:
        # Convert list of Pydantic models to a list of dicts, then to a DataFrame
        raw_data = [item.model_dump() for item in request.data]
        data_df = pd.DataFrame(raw_data)
        
        # Apply initial cleaning/feature engineering
        data_clean = initial_cleaning(data_df)
        
        # Make prediction (Pipeline handles all imputation, encoding, and scaling)
        predictions = model.predict(data_clean)
        
        # Ensure predictions are non-negative and return as a list
        predictions = np.maximum(0, predictions).tolist()
        
        return {"predictions": predictions}

    except Exception as e:
        # Catch and return any processing errors
        return {"error": f"Prediction failed: {e}"}

# %%
@app.get("/", tags=["Health Check"])
async def health_check():
    return {"status": "ok", "message": "BigMart Sales Prediction API is running."}

# %%
import threading
import time
import uvicorn

def run_server():
    """Runs the uvicorn server."""
    uvicorn.run(app, host="0.0.0.0", port=8000)

# Create and start the server thread
server_thread = threading.Thread(target=run_server)
server_thread.start()

# Allow the server to initialize
time.sleep(1)

print("FastAPI server is running in a separate thread.")

# %%
# --- Prediction Endpoint ---
import requests

url = "http://localhost:8000/predict"  # FastAPI app is running on localhost:8000
client = {
             "Item_Identifier": "FDA15",
             "Item_Weight": 9.3,
             "Item_Fat_Content": "Low Fat",
             "Item_Visibility": 0.016,
             "Item_Type": "Dairy",
             "Item_MRP": 249.8,
             "Outlet_Identifier": "OUT049",
             "Outlet_Establishment_Year": 1999,
             "Outlet_Size": "Medium",
             "Outlet_Location_Type": "Tier 1",
             "Outlet_Type": "Supermarket Type1"
           }
response = requests.post(url, json={"data": [client]})
print(response.json())

# %%


# %%



