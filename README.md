
# Inventory Demand Forecasting & Stock Optimization System

## Project Overview
A Python-based Machine Learning application that
predicts future inventory demand and recommends
stock replenishment quantities.

## Problem Statement
Businesses often face stock shortages and excess
inventory due to inaccurate demand estimation.

This application helps businesses make better
inventory decisions using historical sales data
and Machine Learning.

## Key Features
- Historical sales data analysis
- Data cleaning and preprocessing
- Random Forest demand prediction
- Future product demand forecasting
- Low-stock notifications
- Critical inventory alerts
- Automatic reorder reminders
- Stock optimization recommendations
- Interactive Streamlit dashboard
- CSV report downloads

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Project Structure
Inventory_Demand_Forecasting/
  data/
  models/
  generate_data.py
  train_model.py
  app.py
  requirements.txt

## Installation

1. Clone the repository:

   git clone YOUR-REPOSITORY-URL

2. Open the project folder.

3. Create a virtual environment:

   python -m venv venv

4. Activate the environment:

   venv\Scripts\activate

5. Install dependencies:

   pip install -r requirements.txt

## Run the Project

Generate dataset if needed:

python generate_data.py

Train the ML model if needed:

python train_model.py

Launch the application:

python -m streamlit run app.py

## Machine Learning
Algorithm: Random Forest Regression

Evaluation:
- MAE
- RMSE
- R2 Score

## Future Enhancements
- Email notifications
- Supplier integration
- Advanced time-series forecasting
- Multi-product stock monitoring
- Cloud deployment

## Author
Your Name
