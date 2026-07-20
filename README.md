# HVAC Predictive Maintenance

## Project Overview
This project predicts whether an HVAC unit is likely to fail based on sensor data using a Machine Learning model.

## Features
- Data preprocessing and feature engineering
- Random Forest classification model
- Streamlit web application
- Real-time failure prediction

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

## Project Structure
```
HVAC-Predictive-Maintenance/
│── app.py
│── requirements.txt
│── README.md
│── models/
│   ├── hvac_model.pkl
│   └── scaler.pkl
│── notebook/
│── data/
```

## How to Run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Model
- Algorithm: Random Forest Classifier
- Test Accuracy: **97.5%**

## Author
Rajesh Mani  