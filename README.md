# Patient Readmission Prediction and Follow-up Capacity Allocation System

## 1. Project Overview

The **Patient Readmission Prediction and Follow-up Capacity Allocation System** is a machine learning-based healthcare analytics application designed to estimate the risk of hospital readmission within 30 days and help prioritise encounters for post-discharge follow-up.

The system combines a calibrated XGBoost classification model, explainable AI, follow-up capacity optimisation, follow-up recommendations and an interactive Streamlit dashboard.

It aims to support healthcare teams in identifying higher-risk encounters and allocating limited follow-up resources more efficiently.

## 2. Problem Statement

Hospital readmissions increase healthcare costs and place additional pressure on healthcare systems. Identifying encounters that may require closer post-discharge monitoring can help healthcare teams plan follow-up activities.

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

Dataset preparation includes:
- Handling missing values.
- Removing unnecessary information.
- Encoding categorical variables.
- Feature engineering.
- Preparing model-ready features.
- Splitting data at patient level into training, validation and test partitions.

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

## 7. Model Development and Performance

The final selected model is a **Calibrated XGBoost classifier** using sigmoid calibration.

The classification threshold was selected using validation data, with a minimum precision target of 0.20.

**Selected classification threshold:** `0.1373984333869345`

### 7.1 Validation Results

| Metric | Validation Result |
|---|---:|
| Precision | 0.2000 |
| Recall | 0.440315 |
| F1-score | 0.275062 |
| PR-AUC | 0.2247 |
| ROC-AUC | 0.6562 |
| Brier Score | 0.10005 |

**Validation confusion matrix**

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 10,135 | 3,128 |
| Actual Positive | 994 | 782 |

The model identified 782 of the 1,776 actual positive cases in the validation partition.

### 7.2 Held-out Test Partition Results

A post-hoc evaluation was performed using the saved model and held-out test features and labels. The model was not retrained and the validation-selected threshold was not adjusted during this evaluation.

| Metric | Test Result |
|---|---:|
| Precision | 0.189262 |
| Recall | 0.412763 |
| F1-score | 0.259525 |
| PR-AUC | 0.210482 |
| ROC-AUC | 0.642549 |
| Brier Score | 0.098309 |

**Test confusion matrix**

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 10,134 | 3,020 |
| Actual Positive | 1,003 | 705 |

The model identified 705 of the 1,708 actual positive cases in the test partition.

### 7.3 Evaluation Notes

- Validation results were used for model selection and threshold selection.
- The held-out test evaluation was performed subsequently using the exported model bundle.
- No retraining or threshold adjustment was performed during this test evaluation.
- A separate functional evaluation by the team used the full cleaned dataset for predictions and subgroup analysis. Therefore, the held-out test results should be interpreted as a post-hoc evaluation, not as evidence that the test partition was never examined.
- The test results show a precision of approximately 18.9% and recall of approximately 41.3%. Further improvement and external validation are needed.

## 8. Follow-up Capacity Allocation

The capacity optimisation module prioritises eligible encounters based on predicted readmission probability.

The module:
1. Identifies encounters exceeding the selected classification threshold.
2. Ranks eligible encounters by predicted probability.
3. Selects encounters according to available follow-up capacity.
4. Separates selected encounters from those waiting for allocation.
5. Generates follow-up recommendations for prioritised encounters.

The capacity is configurable, allowing the user to examine allocation under different resource constraints.

## 9. Project Workflow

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

## 10. Repository Structure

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

## 11. Installation and Execution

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

## 12. Testing and Engineering

The project includes testing and integration work covering:

- Model loading and prediction.
- Preprocessing and end-to-end model execution.
- Capacity allocation under different conditions.
- Zero-capacity and capacity-exceeds-eligible scenarios.
- No eligible encounters.
- Duplicate encounter identifiers.
- Invalid probability inputs.
- Follow-up recommendation generation.
- Integration of model outputs with the Streamlit application.

The held-out test evaluation results are documented separately in `Output/heldout_test_evaluation.txt` in the project working files.

## 13. Limitations

- Predictions are generated from retrospective hospital encounter data.
- The system operates at the encounter level and does not represent a live list of unique patients.
- Model performance depends on the dataset and preprocessing pipeline.
- The selected threshold produces false-positive predictions and requires further evaluation for practical use.
- Follow-up recommendations are rule-based suggestions, not personalised clinical treatment plans.
- Fairness comparisons do not establish the absence of bias.
- The held-out test evaluation is post-hoc and should be interpreted with that limitation.
- The model requires further external validation before any real-world clinical application.

## 14. Disclaimer

This project is an academic machine learning prototype developed for educational and research purposes.

It is not a medical device and must not be used as a substitute for professional medical judgement or independently determine patient care decisions.

## 15. Future Enhancements

- Integration with real-time hospital information systems.
- External validation using additional hospital datasets.
- Improved model performance and calibration.
- Advanced fairness and bias evaluation.
- Secure deployment with authorised healthcare data access.
- Integration with healthcare follow-up management workflows.

## 16. Project Repository

GitHub: https://github.com/Sirishagithub2367/patient-readmission-integrated-app

---

**Project:** Patient Readmission Prediction and Follow-up Capacity Allocation System

**Application:** Python and Streamlit

**Model:** Calibrated XGBoost

**Purpose:** Readmission risk prediction and follow-up prioritisation