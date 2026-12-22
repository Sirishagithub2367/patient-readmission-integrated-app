# Patient Readmission Prediction and Follow-up Capacity Allocation System

## Project Overview
An AI-based healthcare decision-support system that predicts hospital readmission risk and prioritizes patients for limited follow-up capacity.

## Key Features
- Patient readmission risk prediction using a calibrated XGBoost model.
- Risk categorization based on predicted probabilities.
- Follow-up allocation based on available capacity.
- 48-hour follow-up recommendations.
- SHAP-based model explainability.
- Fairness analysis across demographic groups.
- Interactive Streamlit dashboard.

## Technology Stack
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Matplotlib

## Model Information
- Selected model: Calibrated XGBoost
- Calibration: Sigmoid
- Decision threshold: 0.137398

## Important Disclaimer
This project is an academic prototype for retrospective analysis and demonstration. It is not a medical device and must not be used to make clinical decisions without appropriate validation and healthcare professional oversight.

## Team
Developed as an academic capstone project.

## How to Run Locally
1. Install Python.
2. Install dependencies using:

   pip install -r requirements.txt

3. Run the application:

   streamlit run app.py
