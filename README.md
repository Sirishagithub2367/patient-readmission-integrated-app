# Patient Readmission Prediction and Follow-up Capacity Allocation System

## 1. Project Overview

The **Patient Readmission Prediction and Follow-up Capacity Allocation System** is a machine learning-based healthcare analytics application designed to predict the risk of hospital readmission within 30 days and help prioritise patients for post-discharge follow-up.

The system combines a calibrated XGBoost classification model, explainable AI, follow-up capacity optimisation, and a Streamlit dashboard.

It aims to support healthcare teams in identifying higher-risk encounters and allocating limited follow-up resources more efficiently.

## 2. Problem Statement

Hospital readmissions increase healthcare costs and place additional pressure on healthcare systems. Identifying patients who may require closer post-discharge monitoring can help healthcare teams plan follow-up activities.

This project develops a machine learning system to estimate readmission risk and prioritise follow-up recommendations based on predicted probabilities and available follow-up capacity.

## 3. Project Objectives

- Predict the probability of hospital readmission within 30 days.
- Classify encounters into risk categories.
- Prioritise eligible encounters using a capacity optimisation algorithm.
- Generate recommended follow-up actions within 48 hours.
- Explain model predictions using SHAP.
- Examine model performance across age groups and gender.
- Provide an interactive dashboard using Streamlit.

## 4. Dataset

**Dataset:** Diabetes 130-US Hospitals for Years 1999–2008.

**Source:** UCI Machine Learning Repository.

The project uses a cleaned dataset containing approximately 99,353 hospital encounter records and 46 columns.

Dataset preprocessing includes:
- Handling missing values.
- Removing unnecessary information.
- Encoding categorical variables.
- Feature engineering.
- Preparing model-ready features.
- Splitting data for model development and evaluation.

The dataset is not included in this public repository. Users must obtain the dataset separately and prepare the cleaned file according to the project preprocessing pipeline.

## 5. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Model calibration | Sigmoid calibration |
| Explainable AI | SHAP |
| Visualisation | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Testing | Pytest |
| Version control | Git, GitHub |

## 6. System Modules

### Module 1: Data Preprocessing
- Data cleaning and transformation.
- Missing-value handling.
- Feature engineering.
- Model input preparation.

### Module 2: Readmission Prediction
- Calibrated XGBoost model.
- Readmission probability estimation.
- Threshold-based prioritisation.
- Risk category assignment.

### Module 3: Follow-up Capacity Optimisation
- Ranks eligible encounters by predicted risk.
- Selects encounters according to available follow-up capacity.
- Separates selected and waiting encounters.

### Module 4: Follow-up Recommendation System
- Generates follow-up recommendations.
- Recommends contact within 48 hours.
- Includes medication review and appointment recommendations.
- Provides care-team instructions.

### Module 5: Explainable AI
- Global feature importance.
- Individual prediction explanations.
- SHAP-based interpretation.

### Module 6: Fairness Evaluation
- Examines prediction patterns across age groups.
- Examines prediction patterns across gender.
- Provides comparative evaluation outputs.

### Module 7: Interactive Dashboard
- Dataset overview.
- Prediction summary.
- Risk distribution.
- Follow-up allocation.
- Recommendation results.
- Model explainability.
- Fairness evaluation.

## 7. Model Performance

The final model developed by the modelling module is a calibrated XGBoost classifier.

| Metric | Value |
|---|---:|
| Precision | 0.2000 |
| Recall | 0.4403 |
| F1-score | 0.2751 |
| PR-AUC | 0.2247 |
| Brier Score | 0.10005 |
| Classification Threshold | 0.137398 |

These values are the recorded evaluation results from the project model.

## 8. Project Workflow

1. Load the cleaned hospital encounter dataset.
2. Preprocess and transform the input features.
3. Generate readmission probabilities.
4. Assign risk categories.
5. Identify encounters exceeding the model threshold.
6. Rank eligible encounters.
7. Allocate available follow-up capacity.
8. Generate follow-up recommendations.
9. Display results through the Streamlit dashboard.
10. Interpret predictions using SHAP and fairness evaluation.

## 9. Repository Structure

```text
Deployment_App/
│
├── app.py
├── capacity_optimizer.py
├── followup_recommendations.py
├── final_model.joblib
├── model_metadata.json
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/
    └── cleaned_diabetic_data.csv  (not included)
```

## 10. Installation and Execution

### Step 1: Clone the repository

```bash
git clone https://github.com/Sirishagithub2367/patient-readmission-integrated-app.git
```

### Step 2: Navigate to the project directory

```bash
cd patient-readmission-integrated-app
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the dataset

Place the cleaned dataset at:

```text
data/cleaned_diabetic_data.csv
```

The dataset must match the expected input schema used by the application.

### Step 5: Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 11. Limitations

- Predictions are generated from retrospective hospital encounter data.
- The system operates at the encounter level and does not represent a live list of unique patients.
- Model performance depends on the dataset and preprocessing pipeline.
- Follow-up recommendations are rule-based suggestions, not personalised clinical treatment plans.
- Fairness comparisons do not establish the absence of bias.
- The model requires further external validation before any real-world clinical application.

## 12. Disclaimer

This project is an academic machine learning prototype developed for educational and research purposes.

It is not a medical device and must not be used as a substitute for professional medical judgement or independently determine patient care decisions.

## 13. Future Enhancements

- Integration with real-time hospital information systems.
- External validation using additional hospital datasets.
- Improved model performance and calibration.
- Advanced fairness and bias evaluation.
- Secure deployment with authorised healthcare data access.
- Integration with healthcare follow-up management workflows.

## 14. Project Repository

GitHub: https://github.com/Sirishagithub2367/patient-readmission-integrated-app

---

**Project:** Patient Readmission Prediction and Follow-up Capacity Allocation System

**Application:** Python and Streamlit

**Model:** Calibrated XGBoost

**Purpose:** Readmission risk prediction and follow-up prioritisation