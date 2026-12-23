# PATIENT READMISSION PREDICTION AND FOLLOW-UP CAPACITY ALLOCATION SYSTEM

**A MACHINE LEARNING-BASED HEALTHCARE ANALYTICS PROJECT REPORT**

Submitted in partial fulfilment of the requirements for the academic project

**Department of Artificial Intelligence and Data Science**  
**Panimalar Engineering College**

**Academic Year: 2026–2027**

**Submitted by**

- Team Lead: Sirisha A — Register Number: [Enter register number]
- Member 1: Jeevitha — Register Number: [Enter register number]
- Member 2: Jemima — Register Number: [Enter register number]
- Member 3: Jaya Sri M — Register Number: [Enter register number]

**Project Guide:** [Enter guide name and designation]  
**Department:** Artificial Intelligence and Data Science  
**Submission Date:** 23 December 2026

---

# CERTIFICATE

This is to certify that the project report entitled **“Patient Readmission Prediction and Follow-up Capacity Allocation System”** is a record of the academic project work carried out by the above-mentioned students of the Department of Artificial Intelligence and Data Science, Panimalar Engineering College, during the academic year 2026–2027.

The project has been carried out under the guidance and supervision of [Guide Name and Designation].

**Project Guide:** ____________________

**Head of the Department:** ____________________

**Internal Examiner:** ____________________

**External Examiner:** ____________________

*Note: Complete this page using the college's prescribed certificate format and obtain the required signatures.*

---

# DECLARATION

We hereby declare that the project entitled **“Patient Readmission Prediction and Follow-up Capacity Allocation System”** is an academic project carried out by our team under the guidance of [Guide Name], Department of Artificial Intelligence and Data Science, Panimalar Engineering College.

We declare that the project work presented in this report is based on our implementation, analysis, testing and integration activities. All external datasets, libraries and reference materials used have been acknowledged appropriately.

**Team Members:**

1. Sirisha A
2. Jeevitha
3. Jemima
4. Jaya Sri M

**Date:** [Enter date]

**Place:** Chennai

**Signatures:** ____________________

---

# ACKNOWLEDGEMENT

We express our sincere gratitude to the management of Panimalar Engineering College for providing the facilities and academic environment required to complete this project.

We thank the Head of the Department of Artificial Intelligence and Data Science for the support and encouragement provided throughout the project.

We extend our sincere thanks to our project guide, [Guide Name], for the guidance, suggestions and support provided during the development of this work.

We also acknowledge the UCI Machine Learning Repository for providing the Diabetes 130-US Hospitals dataset used in this project.

Finally, we thank our team members and everyone who contributed directly or indirectly to the successful completion of this academic project.

---

# ABSTRACT

Hospital readmissions are an important concern in healthcare systems because they can increase healthcare expenditure, create additional pressure on hospital resources and indicate a need for improved post-discharge monitoring. Identifying encounters that may require closer follow-up can help healthcare teams plan their available resources more effectively.

This project presents a machine learning-based Patient Readmission Prediction and Follow-up Capacity Allocation System. The system estimates the probability of hospital readmission within 30 days using historical hospital encounter data. It combines data preprocessing, feature engineering, a calibrated XGBoost classification model, explainable artificial intelligence, fairness evaluation, follow-up capacity optimisation and an interactive Streamlit dashboard.

The project uses the Diabetes 130-US Hospitals dataset for the years 1999–2008. Following data cleaning and preparation, the working dataset contains 99,353 encounter records and 46 columns. Patient-level data partitioning is used to reduce overlap of patients across training, validation and test partitions.

The selected model is a Calibrated XGBoost classifier using sigmoid calibration. A classification threshold of 0.1373984333869345 was selected using validation data with a minimum precision target of 0.20. The validation PR-AUC is 0.2247, while the subsequently performed post-hoc held-out test PR-AUC is 0.210482.

The system also includes SHAP-based global and individual prediction explanations, descriptive fairness comparisons across age groups and gender, and a capacity optimisation module that ranks eligible encounters according to predicted risk. A rule-based recommendation component provides suggested post-discharge follow-up actions, including contact within 48 hours.

The integrated Streamlit application presents dataset information, predictions, risk categories, follow-up allocation, recommendations, explainability and fairness evaluation outputs through an interactive interface.

The developed system is an academic research prototype intended to demonstrate how machine learning and resource prioritisation techniques can support healthcare analytics. It is not intended to replace professional medical judgement or independently determine patient care decisions.

**Keywords:** Hospital Readmission, Machine Learning, XGBoost, SHAP, Healthcare Analytics, Model Calibration, Capacity Optimisation, Streamlit.

---

# TABLE OF CONTENTS

1. Introduction
2. Problem Statement
3. Objectives and Scope
4. Literature and Background
5. Dataset Description
6. Data Preprocessing and Feature Engineering
7. System Architecture and Methodology
8. Model Development
9. Model Evaluation and Results
10. Explainable AI
11. Fairness Evaluation
12. Follow-up Capacity Optimisation
13. Follow-up Recommendation System
14. Streamlit Application and Integration
15. Software Engineering and Testing
16. Results and Discussion
17. Limitations and Future Enhancements
18. Conclusion
19. References
20. Appendices

*Update the table of contents automatically in Microsoft Word after finalising headings and page numbers.*

---

# CHAPTER 1: INTRODUCTION

## 1.1 Introduction

Healthcare systems generate large volumes of patient and hospital encounter data. These records contain information about patient demographics, admission details, diagnoses, procedures, medication usage and discharge information.

Analysing this information using machine learning can help identify patterns associated with hospital readmissions.

A hospital readmission refers to a patient's return to a hospital after a previous hospital discharge. Readmissions occurring within 30 days are commonly examined as an important healthcare quality and resource-planning indicator.

This project develops a machine learning-based system to estimate the probability of readmission within 30 days and prioritise eligible hospital encounters for post-discharge follow-up.

The system combines predictive modelling with explainability and operational resource allocation. It provides an interactive dashboard through which users can examine predictions, understand model behaviour and review follow-up prioritisation results.

## 1.2 Background

Traditional approaches to identifying patients for follow-up may depend on manual review, predefined rules and healthcare professionals' experience.

Machine learning provides an alternative approach by analysing historical encounter data and identifying patterns associated with a target outcome.

However, a prediction alone does not solve the operational problem of limited follow-up capacity. Healthcare teams may not be able to contact every encounter identified as potentially high risk.

Therefore, this project extends prediction into a resource prioritisation workflow. Predicted probabilities are used to rank eligible encounters, and a configurable capacity determines how many encounters can be selected.

## 1.3 Importance of the Project

The project demonstrates the application of several artificial intelligence and data science concepts:

- Healthcare data preprocessing and analysis.
- Feature engineering and transformation.
- Supervised machine learning.
- Probability calibration and threshold selection.
- Explainable artificial intelligence.
- Descriptive fairness evaluation.
- Capacity-based resource prioritisation.
- Interactive application development.

The system is intended to demonstrate a possible decision-support workflow rather than provide validated clinical recommendations.

---

# CHAPTER 2: PROBLEM STATEMENT

Hospital readmissions can increase healthcare costs and create additional pressure on hospital resources. Identifying encounters that may require closer post-discharge monitoring is therefore an important analytical task.

The main challenge addressed in this project is to estimate readmission risk from historical hospital encounter information and use those predictions to prioritise follow-up activities under limited resource availability.

The project addresses the following problems:

1. Identifying patterns associated with readmission within 30 days.
2. Preparing historical hospital encounter data for machine learning.
3. Developing a predictive classification model.
4. Selecting an appropriate probability threshold using validation data.
5. Explaining model predictions.
6. Examining model performance across demographic subgroups.
7. Prioritising eligible encounters according to available follow-up capacity.
8. Presenting results through an interactive dashboard.

---

# CHAPTER 3: OBJECTIVES AND SCOPE

## 3.1 Project Objectives

The main objectives are:

- To analyse historical hospital encounter data.
- To clean and preprocess the dataset.
- To engineer meaningful features for prediction.
- To develop a machine learning model for 30-day readmission prediction.
- To calibrate predicted probabilities.
- To select a classification threshold using validation results.
- To evaluate model performance using multiple classification metrics.
- To explain model predictions using SHAP.
- To compare model performance across age groups and gender.
- To prioritise eligible encounters according to follow-up capacity.
- To generate rule-based follow-up recommendations.
- To integrate the developed modules into a Streamlit application.

## 3.2 Project Scope

The project focuses on historical hospital encounter data and retrospective prediction.

The implemented system includes:

- Data cleaning and preprocessing.
- Feature engineering.
- Predictive modelling.
- Probability calibration.
- Threshold-based classification.
- Explainability.
- Descriptive fairness evaluation.
- Follow-up capacity allocation.
- Rule-based recommendation generation.
- Interactive dashboard development.

The project does not include live hospital integration, real-time electronic health record access, clinical intervention or prospective validation.

---

# CHAPTER 4: LITERATURE AND BACKGROUND

## 4.1 Healthcare Readmission Prediction

Hospital readmission prediction is an important application of healthcare analytics. Historical patient and encounter records can be analysed to identify factors associated with subsequent hospital utilisation.

Machine learning classification techniques can identify patterns from multiple variables simultaneously. Their usefulness depends on the quality of the dataset, preprocessing, feature selection, evaluation methodology and appropriate interpretation.

## 4.2 Machine Learning in Healthcare

Supervised machine learning uses labelled historical data to learn relationships between input variables and a target outcome.

In this project, the model uses hospital encounter features to estimate the probability of the readmission outcome.

## 4.3 Gradient Boosting

Gradient boosting is an ensemble learning technique that builds a sequence of decision trees. Each subsequent learner improves the model by learning from errors made by earlier learners.

XGBoost is an implementation of gradient-boosted decision trees that supports efficient training and several regularisation options.

## 4.4 Probability Calibration

A classification model may produce probability estimates that do not accurately reflect observed outcome frequencies.

Calibration methods can improve the correspondence between predicted probabilities and observed outcomes.

This project uses sigmoid calibration with the selected XGBoost classifier.

## 4.5 Explainable Artificial Intelligence

Explainable AI techniques help users understand how model predictions are influenced by input features.

SHAP is based on Shapley values and can be used to explain feature contributions at both global and individual prediction levels.

## 4.6 Resource Prioritisation

Predictive models can support resource allocation by ranking eligible cases according to predicted risk.

In this project, a capacity optimisation module selects the highest-ranked eligible encounters up to a configurable capacity.

---

# CHAPTER 5: DATASET DESCRIPTION

## 5.1 Dataset Source

**Dataset:** Diabetes 130-US Hospitals for Years 1999–2008.

**Source:** UCI Machine Learning Repository.

**DOI:** https://doi.org/10.24432/C5230J

The dataset contains historical hospital encounter information related to diabetic patients across multiple US hospitals.

It includes demographic information, admission details, diagnosis codes, procedures, medication information and readmission outcomes.

## 5.2 Dataset Dimensions

| Description | Value |
|---|---:|
| Original records | 101,766 |
| Original columns | 50 |
| Cleaned records | 99,353 |
| Cleaned columns | 46 |
| Removed records | 2,413 |

The working dataset contains 99,353 records and 46 columns after the documented cleaning process.

## 5.3 Target Variable

The target variable represents the readmission outcome.

The original outcome categories are:

- NO: No readmission within the defined target categories.
- >30: Readmission after 30 days.
- <30: Readmission within 30 days.

For this project, the prediction target focuses on readmission within 30 days.

The target distribution in the cleaned dataset is:

| Target Category | Records | Percentage |
|---|---:|---:|
| NO | 52,537 | 52.88% |
| >30 | 35,502 | 35.73% |
| <30 | 11,314 | 11.39% |
| Total | 99,353 | 100% |

## 5.4 Data Quality Considerations

The dataset contains categorical and numerical variables, missing values and fields requiring preprocessing.

Data preparation includes handling missing information, removing unsuitable records and transforming the available features into a format suitable for machine learning.

---

# CHAPTER 6: DATA PREPROCESSING AND FEATURE ENGINEERING

## 6.1 Data Cleaning

The initial dataset contained 101,766 records and 50 columns.

A cleaning process was performed to prepare the dataset for modelling.

The documented cleaning activities include:

- Removing records associated with selected deceased or hospice discharge dispositions.
- Removing unnecessary columns.
- Handling missing values.
- Checking duplicate records.
- Preparing categorical and numerical variables.
- Creating the final cleaned dataset.

A total of 2,413 records associated with the selected discharge disposition IDs 11, 13 and 14 were removed.

The cleaned dataset contains 99,353 records and 46 columns.

## 6.2 Removed Columns

The following columns were excluded during the documented preparation process:

- weight
- max_glu_serum
- payer_code
- medical_specialty

These fields were excluded as part of the project's data preparation decisions.

## 6.3 Feature Engineering

Feature engineering was performed to derive additional information from the existing encounter variables.

The engineered features include:

1. total_visits
2. total_procedures
3. medication_changed
4. diabetes_medication
5. age_group
6. diag_1_group
7. diag_2_group
8. diag_3_group
9. a1c_tested
10. lab_test_flag

These features represent encounter utilisation, medication-related information, age grouping, diagnosis groupings and laboratory-related indicators.

## 6.4 Data Splitting

To reduce the possibility of patient overlap between the training, validation and test partitions, the project uses patient-level splitting based on the patient identifier.

The intended partition proportions are:

| Partition | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Test | 15% |

The split was created using a fixed random state of 42.

Patient identifiers were checked to ensure that the training, validation and test partitions did not overlap.

## 6.5 Preprocessing Pipeline

The preprocessing pipeline handles numerical and categorical variables separately.

**Numerical preprocessing:**

- Missing-value imputation using the median.
- Feature scaling using StandardScaler.

**Categorical preprocessing:**

- Missing-value imputation using the most frequent value.
- One-hot encoding.

A ColumnTransformer and Pipeline structure were used to combine the preprocessing operations.

The preprocessing pipeline was fitted using training data and applied to the validation and test partitions.

## 6.6 Model Input Transformation

| Description | Number |
|---|---:|
| Raw model input features | 19 |
| Transformed features | 78 |

The final preprocessing pipeline converts the 19 required raw input features into 78 transformed model features.

The fitted preprocessing pipeline was saved for reuse during prediction and application integration.

---

# CHAPTER 7: SYSTEM ARCHITECTURE AND METHODOLOGY

## 7.1 System Architecture

The system follows a modular workflow consisting of data preparation, prediction, explanation, prioritisation, recommendation generation and dashboard presentation.

**Overall system flow:**

1. Historical hospital encounter dataset.
2. Data cleaning and feature engineering.
3. Preprocessing pipeline.
4. Calibrated XGBoost model.
5. Readmission probability prediction.
6. Threshold-based eligibility.
7. Risk ranking and capacity allocation.
8. Follow-up recommendation generation.
9. SHAP and fairness analysis.
10. Streamlit dashboard.

**Insert Figure 7.1: Overall System Architecture Diagram**

## 7.2 System Modules

The system consists of the following modules:

**Module 1: Data Preprocessing**

Handles cleaning, transformation, missing-value handling and feature engineering.

**Module 2: Readmission Prediction**

Loads the saved preprocessing pipeline and calibrated XGBoost model to generate readmission probabilities.

**Module 3: Risk Classification**

Uses the selected classification threshold to identify eligible encounters.

**Module 4: Capacity Optimisation**

Ranks eligible encounters and selects them according to available follow-up capacity.

**Module 5: Follow-up Recommendations**

Generates rule-based recommendations for prioritised encounters.

**Module 6: Explainability and Fairness**

Provides SHAP explanations and subgroup performance comparisons.

**Module 7: Interactive Dashboard**

Displays dataset information, predictions, allocation results, recommendations and evaluation outputs.

---

# CHAPTER 8: MODEL DEVELOPMENT

## 8.1 Candidate Models

The modelling work considered different classification approaches, including:

- Logistic Regression.
- Random Forest Classifier.
- XGBoost Classifier.

The final selected approach was Calibrated XGBoost.

*Note: Insert candidate model comparison results only if the corresponding measured results are available in the modelling evidence. Do not add estimated or invented scores.*

## 8.2 Selected Model

The final model is a **Calibrated XGBoost classifier**.

XGBoost was selected as the final modelling approach in the completed project.

The saved model bundle contains:

- Preprocessing pipeline.
- Trained model.
- Classification threshold.
- Model name.
- Feature names.

## 8.3 Model Calibration

Sigmoid calibration was used to calibrate the predicted probabilities.

Calibration was performed using the modelling workflow with three-fold cross-validation.

The purpose of calibration is to improve the reliability of the model's probability estimates.

## 8.4 Classification Threshold Selection

The classification threshold was selected using validation data.

A minimum precision target of 0.20 was used during threshold selection, with recall maximised among qualifying thresholds.

**Selected threshold:**

0.1373984333869345

This threshold corresponds to approximately 13.74%.

The threshold is used for binary prioritisation and is distinct from the dashboard's descriptive risk categories.

---

# CHAPTER 9: MODEL EVALUATION AND RESULTS

## 9.1 Evaluation Metrics

The project uses multiple evaluation metrics to examine model performance.

**Precision:** Measures the proportion of predicted positive cases that are actually positive.

**Recall:** Measures the proportion of actual positive cases correctly identified.

**F1-score:** Represents the harmonic mean of precision and recall.

**PR-AUC:** Measures performance across precision-recall thresholds.

**ROC-AUC:** Measures the model's ability to distinguish between positive and negative classes across thresholds.

**Brier Score:** Measures the mean squared difference between predicted probabilities and actual binary outcomes. Lower values indicate better probabilistic accuracy.

## 9.2 Validation Results

The validation partition was used for model selection and threshold selection.

| Metric | Result |
|---|---:|
| Precision | 0.2000 |
| Recall | 0.440315 |
| F1-score | 0.275062 |
| PR-AUC | 0.2247 |
| ROC-AUC | 0.6562 |
| Brier Score | 0.10005 |

## 9.3 Validation Confusion Matrix

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 10,135 | 3,128 |
| Actual Positive | 994 | 782 |

The model correctly identified 782 of the 1,776 actual positive cases in the validation partition.

The confusion matrix also shows that some negative cases were classified as positive and some positive cases were missed.

**Insert Figure 9.1: Validation Confusion Matrix**

**Insert Figure 9.2: Precision-Recall Curve**

**Insert Figure 9.3: Calibration Curves**

## 9.4 Held-out Test Partition Results

A subsequent post-hoc evaluation was performed using the saved model and held-out test features and labels.

The model was not retrained during this evaluation, and the threshold selected using validation data was not adjusted.

| Metric | Result |
|---|---:|
| Precision | 0.189262 |
| Recall | 0.412763 |
| F1-score | 0.259525 |
| PR-AUC | 0.210482 |
| ROC-AUC | 0.642549 |
| Brier Score | 0.098309 |

## 9.5 Test Confusion Matrix

| | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 10,134 | 3,020 |
| Actual Positive | 1,003 | 705 |

The model correctly identified 705 of the 1,708 actual positive cases in the test partition.

## 9.6 Evaluation Interpretation

The validation and post-hoc test results indicate that the model identifies a portion of encounters that experienced readmission within 30 days.

The test precision is approximately 18.9%, and recall is approximately 41.3%.

The results also show that the model produces false-positive and false-negative predictions.

Further improvements in predictive performance, calibration and generalisation are necessary before any practical clinical application.

## 9.7 Evaluation Methodology Caveat

The validation partition was used for model selection and threshold selection.

The saved model was subsequently evaluated using the held-out test partition without retraining or changing the selected threshold.

However, a separate functional evaluation by the team used the full cleaned dataset for predictions and subgroup analysis. This included records from the held-out test partition.

Therefore, the held-out test evaluation must be interpreted as a post-hoc evaluation rather than evidence that the test partition remained completely untouched throughout the project.

This limitation is explicitly acknowledged to maintain transparency in the evaluation process.

---

# CHAPTER 10: EXPLAINABLE ARTIFICIAL INTELLIGENCE

## 10.1 Introduction to SHAP

SHAP stands for SHapley Additive exPlanations.

It is an explainable AI technique based on Shapley values that estimates the contribution of individual features to model predictions.

SHAP helps users examine which features influence the model's output.

## 10.2 Global Explainability

Global explainability examines feature contributions across a collection of predictions.

The project includes a global feature importance visualisation to show which features contribute most strongly to the model's predictions.

**Insert Figure 10.1: SHAP Global Feature Importance Plot**

## 10.3 Individual Explainability

Individual explainability examines the contribution of features to a specific prediction.

The application includes individual SHAP visualisations to help users understand the factors contributing to a particular model output.

**Insert Figure 10.2: Individual SHAP Explanation for a Sample Encounter**

**Insert Figure 10.3: Additional Individual SHAP Explanation**

## 10.4 Importance of Explainability

Explainability supports:

- Understanding model behaviour.
- Examining feature contributions.
- Identifying influential input variables.
- Communicating model outputs more transparently.
- Supporting further model investigation.

SHAP explanations describe model behaviour and should not be interpreted as proof of causation or clinical justification.

---

# CHAPTER 11: FAIRNESS EVALUATION

## 11.1 Introduction

Machine learning systems used in healthcare analytics should be examined for differences in prediction behaviour across demographic groups.

This project includes descriptive subgroup comparisons across age groups and gender.

## 11.2 Age Group Evaluation

The project examines model evaluation metrics across different age groups.

The analysis includes comparative metrics such