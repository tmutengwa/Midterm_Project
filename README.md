🛒 BigMart Sales Prediction API
📝 Description of the Problem
This project aims to build a machine learning model to predict the sales of various products across different BigMart outlets. The goal is to help BigMart understand the key product and outlet characteristics that drive sales, allowing them to optimize inventory management and marketing strategies.

This is a regression problem, with the target variable being Item_Outlet_Sales. The model's performance is evaluated using the Root Mean Square Error (RMSE).

🚀 Solution Overview
The solution follows a standard MLOps lifecycle:

Data Processing: Missing values in Item_Weight and Outlet_Size are handled, and new features like Outlet_Age and Item_Category are engineered.

Model Training: A robust Scikit-learn Pipeline is used, incorporating preprocessing steps (StandardScaler, OneHotEncoder) and a Gradient Boosting Regressor (GBM), which demonstrated the best performance.

Deployment: The trained model is saved using joblib and served as a high-performance REST API using FastAPI and Uvicorn, containerized with Docker.

Key Modeling Insights:

Item MRP (Maximum Retail Price) is the most significant predictor of sales.

The Outlet Type (specifically Supermarket Type3) has a major positive impact on sales.

📁 Project Structure
Plaintext

BigMart_Sales_Project/
├── data/
│   ├── train_v9rqX0R.csv     # Training data (contains sales column)
│   └── test_AbJTz2l.csv      # Test data (target variable to predict)
├── models/
│   └── model.pkl             # Trained Gradient Boosting Pipeline
├── src/
│   ├── train.py              # Script for data prep, training, and model saving
│   └── predict.py            # FastAPI service code
├── Dockerfile                # Instructions to build the containerized service
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── notebook.ipynb            # (Optional) EDA and model selection process
⚙️ Instructions on How to Run the Project
Prerequisites
You need the following installed:

Python (3.9+)

Docker

pip (for dependency management)

Step 1: Setup and Training
Install Dependencies:

Bash

pip install -r requirements.txt
Train the Model: This script cleans the data, trains the GBM model using the pipeline, and saves the final pipeline as models/model.pkl.

Bash

python src/train.py
Step 2: Local Deployment (Without Docker)
To run the prediction service directly using your local Python environment:

Run Uvicorn: Execute the command from the root of the project folder.

Bash

uvicorn src.predict:app --host 0.0.0.0 --port 8000 --reload
Step 3: Containerized Deployment (With Docker)
This is the recommended way to run the service for production consistency.

Build the Docker Image: (Ensure the model.pkl file exists before building.)

Bash

docker build -t bigmart-sales-predictor .
Run the Container: This maps the container's internal port 80 (defined in Dockerfile) to your local port 8000.

Bash

docker run -d -p 8000:80 --name bigmart-api bigmart-sales-predictor
🧪 Testing the Prediction Service
Once the Uvicorn server (Step 2 or 3) is running, you can test the API:

Method 1: Interactive Docs (Swagger UI)
Open your browser to: http://localhost:8000/docs

Here, you can use the Try it out feature on the /predict endpoint to send sample JSON requests and view the predictions.

Method 2: Command Line (curl)
Run the following command in a new terminal window while the server is active:

Bash

curl -X POST http://localhost:8000/predict \
   -H "Content-Type: application/json" \
   -d '{
         "data": [
           {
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
         ]
       }'
