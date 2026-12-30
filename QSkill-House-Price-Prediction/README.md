
# EstateIQ - House Price Prediction System

A Machine Learning powered real estate analytics
and property price prediction application.

Developed as part of the QSkill Python Development
Internship - Task 2.

## Features

- Historical Bengaluru housing dataset
- Data cleaning and preprocessing
- Feature engineering
- Linear Regression
- Random Forest Regression
- Interactive property price prediction
- Model performance comparison
- R2, MAE and RMSE evaluation
- Real estate market analytics
- Prediction history
- CSV export
- Professional Streamlit dashboard

## Technologies

Python, Pandas, NumPy, Scikit-learn,
Matplotlib, Seaborn, Streamlit and Joblib.

## Machine Learning Workflow

1. Load housing dataset
2. Clean missing and invalid values
3. Extract bedroom information
4. Convert property area into numerical values
5. Split training and testing datasets
6. Encode categorical features
7. Train regression models
8. Evaluate model performance
9. Save trained models
10. Launch interactive prediction dashboard

## Dataset

Bengaluru House Price Data:

https://www.kaggle.com/amitabhajoy/bengaluru-house-price-data

Place Bengaluru_House_Data.csv inside the data folder.

## Installation

    pip install -r requirements.txt

## Train Models

    python train_model.py

## Launch Application

    python -m streamlit run app.py

## Evaluation Metrics

- R2 Score
- Mean Absolute Error
- Root Mean Squared Error

Actual evaluation results are generated during training
and saved in the outputs directory.

## Limitations

Predictions are based on historical housing data.
The application does not represent current market prices.
Prediction history is stored for the current session.

## Developer

Kankala Pranay Chandra

GitHub: https://github.com/pranaychandra06

## Internship

QSkill Python Development Internship
