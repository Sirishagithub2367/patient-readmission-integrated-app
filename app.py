
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from capacity_optimizer import optimize_followup_capacity
from followup_recommendations import generate_recommendations


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

APP_DIR = Path(__file__).resolve().parent

DATA_PATH = APP_DIR / "data" / "cleaned_diabetic_data.csv"
MODEL_PATH = APP_DIR / "final_model.joblib"

LOW_RISK_MAX = 0.10
HIGH_RISK_MIN = 0.20


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Patient Readmission Prediction",
    page_icon="🏥",
    layout="wide"
)

st.title("Patient Readmission Prediction Dashboard")

st.write(
    "A machine-learning decision-support dashboard "
    "for prioritising hospital follow-up."
)


# ============================================================
# 3. LOAD DATASET AND MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


df = load_dataset()
bundle = load_model()

pipeline = bundle["preprocessing_pipeline"]
model = bundle["model"]
threshold = float(bundle["threshold"])

model_feature_names = list(bundle["feature_names"])
shap_feature_names = list(pipeline.get_feature_names_out())


st.success("Dataset and trained model loaded successfully.")


# ============================================================
# 4. DATASET OVERVIEW
# ============================================================

st.subheader("Dataset Overview")

col1, col2 = st.columns(2)

col1.metric("Total Records", df.shape[0])
col2.metric("Total Columns", df.shape[1])

st.subheader("Dataset Preview")

# Hide internal identifiers in the displayed preview.
public_dataset_preview = df.drop(
    columns=["encounter_id", "patient_nbr"],
    errors="ignore"
)

st.dataframe(
    public_dataset_preview.head(10),
    width="stretch"
)

st.subheader("Dataset Columns")
st.write(df.columns.tolist())


# ============================================================
# 5. DATASET VISUALIZATIONS
# ============================================================

st.subheader("Age Group Distribution")
st.bar_chart(df["age"].value_counts().sort_index())

st.subheader("Gender Distribution")
st.bar_chart(df["gender"].value_counts())

st.subheader("Hospital Stay Distribution")
st.bar_chart(df["time_in_hospital"].value_counts().sort_index())

st.subheader("Admission Type Distribution")
st.bar_chart(df["admission_type_id"].value_counts().sort_index())

st.subheader("Medication Usage Overview")
st.bar_chart(df["diabetesMed"].value_counts())

st.subheader("Readmission Status Distribution")
st.bar_chart(df["readmitted"].value_counts())


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

def diagnosis_group(code):

    code = str(code)

    if code in ["Unknown", "nan"]:
        return "Unknown"

    try:
        code_num = float(code)

    except ValueError:
        return "Other"

    if 390 <= code_num <= 459 or code_num == 785:
        return "Circulatory"

    elif 460 <= code_num <= 519 or code_num == 786:
        return "Respiratory"

    elif 520 <= code_num <= 579 or code_num == 787:
        return "Digestive"

    elif 250 <= code_num < 251:
        return "Diabetes"

    elif 800 <= code_num <= 999:
        return "Injury"

    elif 710 <= code_num <= 739:
        return "Musculoskeletal"

    elif 580 <= code_num <= 629:
        return "Genitourinary"

    elif 140 <= code_num <= 239:
        return "Neoplasms"

    else:
        return "Other"


def prepare_patient_data(data):

    data = data.copy()

    age_mapping = {
        '[0-10)': 0,
        '[10-20)': 1,
        '[20-30)': 2,
        '[30-40)': 3,
        '[40-50)': 4,
        '[50-60)': 5,
        '[60-70)': 6,
        '[70-80)': 7,
        '[80-90)': 8,
        '[90-100)': 9
    }

    data["age_group"] = data["age"].map(age_mapping)

    data["total_visits"] = (
        data["number_outpatient"]
        + data["number_emergency"]
        + data["number_inpatient"]
    )

    data["total_procedures"] = (
        data["num_lab_procedures"]
        + data["num_procedures"]
    )

    for col in ["diag_1", "diag_2", "diag_3"]:

        data[col + "_group"] = data[col].apply(
            diagnosis_group
        )

    return data


patient_data = prepare_patient_data(df)

required_columns = list(pipeline.feature_names_in_)

raw_input = patient_data[required_columns]


# ============================================================
# 7. MODEL TRANSFORMATION AND PREDICTION FUNCTIONS
# ============================================================

def transform_to_model_frame(raw_data):

    transformed = pipeline.transform(
        raw_data[required_columns]
    )

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    return pd.DataFrame(
        transformed,
        columns=model_feature_names,
        index=raw_data.index
    )


def predict_probabilities(raw_data):

    model_frame = transform_to_model_frame(raw_data)

    return model.predict_proba(model_frame)[:, 1]


def assign_risk_category(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    return np.select(
        [
            probabilities < LOW_RISK_MAX,
            probabilities < HIGH_RISK_MIN
        ],
        [
            "Low",
            "Medium"
        ],
        default="High"
    )


def make_recommendations(categories):

    recommendation_map = {

        "High": (
            "Priority review by the care team; "
            "assess patient-specific needs."
        ),

        "Medium": (
            "Review the discharge plan and consider "
            "timely follow-up."
        ),

        "Low": (
            "Routine follow-up according to the "
            "care team's discharge plan."
        )
    }

    return pd.Series(categories).map(
        recommendation_map
    ).to_numpy()


# ============================================================
# 8. CALIBRATED MODEL SHAP FUNCTIONS
# ============================================================

def calibrated_probability_for_shap(values):

    values = np.asarray(
        values,
        dtype=float
    )

    if values.ndim == 1:
        values = values.reshape(1, -1)

    model_frame = pd.DataFrame(
        values,
        columns=model_feature_names
    )

    return model.predict_proba(model_frame)[:, 1]


def calculate_calibrated_shap(
    transformed_rows,
    background_rows
):

    background = np.asarray(
        background_rows,
        dtype=float
    )

    explain_data = np.asarray(
        transformed_rows,
        dtype=float
    )

    masker = shap.maskers.Independent(
        background,
        max_samples=len(background)
    )

    explainer = shap.Explainer(
        calibrated_probability_for_shap,
        masker,
        algorithm="permutation",
        feature_names=shap_feature_names
    )

    return explainer(
        explain_data,
        max_evals=(2 * len(model_feature_names)) + 1
    )


# ============================================================
# 9. PATIENT READMISSION PREDICTION
# ============================================================

st.header("Patient Readmission Prediction")

st.write(
    "Generate readmission risk predictions and allocate "
    "available follow-up capacity."
)

if st.button("Predict Patient Readmission Risk"):

    with st.spinner("Analysing patient encounters..."):

        probabilities = predict_probabilities(raw_input)

        predictions = (
            probabilities >= threshold
        ).astype(int)

        risk_categories = assign_risk_category(
            probabilities
        )

        risk_recommendations = make_recommendations(
            risk_categories
        )

        # Internal results retain identifiers for allocation.
        results = df[
            ["encounter_id", "patient_nbr", "age", "gender"]
        ].copy()

        results["readmission_probability"] = probabilities

        results["Readmission Probability (%)"] = (
            probabilities * 100
        ).round(2)

        results["Prediction"] = predictions

        results["Risk Category"] = risk_categories

        results["Risk Recommendation"] = risk_recommendations

        results["Risk Status"] = results["Prediction"].map({
            1: "Priority Follow-up",
            0: "Below Model Threshold"
        })

        results["Actual 30-Day Readmission"] = (
            df["readmitted"] == "<30"
        ).astype(int).to_numpy()

        st.session_state["results"] = results

        # Clear previous allocation after new predictions.
        for key in [
            "selected_followups",
            "waiting_followups",
            "followup_recommendations",
            "allocation_summary"
        ]:

            st.session_state.pop(key, None)

    st.success(
        "Readmission predictions generated successfully!"
    )


# ============================================================
# 10. PREDICTION RESULTS
# ============================================================

if "results" in st.session_state:

    results = st.session_state["results"]

    # Remove identifiers from public-facing outputs only.
    public_results = results.drop(
        columns=["encounter_id", "patient_nbr"],
        errors="ignore"
    )

    st.subheader("Prediction Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Encounters",
        len(results)
    )

    col2.metric(
        "Priority Follow-up",
        int((results["Prediction"] == 1).sum())
    )

    col3.metric(
        "Below Model Threshold",
        int((results["Prediction"] == 0).sum())
    )

    st.write(
        "Model threshold:",
        round(threshold, 6)
    )

    st.caption(
        "Results are encounter-level retrospective predictions, "
        "not a live list of unique patients."
    )

    st.subheader("Risk Category Distribution")

    risk_counts = results["Risk Category"].value_counts()

    st.bar_chart(risk_counts)

    st.subheader("Prediction Results")

    st.dataframe(
        public_results.head(100),
        width="stretch"
    )

    st.download_button(
        "Download All Prediction Results",
        data=public_results.to_csv(index=False),
        file_name="all_predictions.csv",
        mime="text/csv"
    )


    # ========================================================
    # 11. FOLLOW-UP CAPACITY ALLOCATION
    # ========================================================

    st.header("Follow-up Capacity Allocation")

    capacity = st.number_input(
        "Available follow-up slots",
        min_value=0,
        max_value=len(results),
        value=min(100, len(results)),
        step=1
    )

    if st.button("Allocate Follow-up Capacity"):

        with st.spinner(
            "Allocating available follow-up slots..."
        ):

            optimizer_input = pd.DataFrame({

                "patient_id": results["encounter_id"],

                "readmission_probability": (
                    results["readmission_probability"]
                )

            })

            selected, waiting, summary = (
                optimize_followup_capacity(
                    optimizer_input,
                    capacity=int(capacity),
                    threshold=threshold
                )
            )

            recommendations = generate_recommendations(
                selected
            )

            st.session_state["selected_followups"] = selected

            st.session_state["waiting_followups"] = waiting

            st.session_state[
                "followup_recommendations"
            ] = recommendations

            st.session_state["allocation_summary"] = summary

        st.success(
            "Follow-up capacity allocation completed!"
        )


    # ========================================================
    # 12. ALLOCATION RESULTS AND RECOMMENDATIONS
    # ========================================================

    if "selected_followups" in st.session_state:

        selected = st.session_state["selected_followups"]

        waiting = st.session_state["waiting_followups"]

        recommendations = st.session_state[
            "followup_recommendations"
        ]

        st.subheader("Allocation Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Available Capacity",
            int(capacity)
        )

        col2.metric(
            "Selected for Follow-up",
            len(selected)
        )

        col3.metric(
            "Waiting for Capacity",
            len(waiting)
        )

        # ----------------------------------------------------
        # Selected Encounters
        # ----------------------------------------------------

        st.subheader("Selected Encounters")

        selected_public = selected.drop(
            columns=[
                "patient_id",
                "encounter_id",
                "patient_nbr"
            ],
            errors="ignore"
        )

        st.dataframe(
            selected_public,
            width="stretch"
        )

        st.download_button(
            "Download Selected Encounters",
            data=selected_public.to_csv(index=False),
            file_name="selected_followups.csv",
            mime="text/csv"
        )

        # ----------------------------------------------------
        # Waiting Encounters
        # ----------------------------------------------------

        st.subheader("Waiting Encounters")

        st.write(
            f"{len(waiting)} eligible encounters are waiting "
            "because of limited follow-up capacity."
        )

        waiting_public = waiting.drop(
            columns=[
                "patient_id",
                "encounter_id",
                "patient_nbr"
            ],
            errors="ignore"
        )

        st.dataframe(
            waiting_public.head(100),
            width="stretch"
        )

        st.download_button(
            "Download Waiting Encounters",
            data=waiting_public.to_csv(index=False),
            file_name="waiting_followups.csv",
            mime="text/csv"
        )

        # ----------------------------------------------------
        # 48-Hour Follow-up Recommendations
        # ----------------------------------------------------

        st.subheader("48-Hour Follow-up Recommendations")

        recommendation_public = recommendations.drop(
            columns=[
                "patient_id",
                "encounter_id",
                "patient_nbr"
            ],
            errors="ignore"
        )

        st.dataframe(
            recommendation_public,
            width="stretch"
        )

        st.download_button(
            "Download Follow-up Recommendations",
            data=recommendation_public.to_csv(index=False),
            file_name="followup_recommendations.csv",
            mime="text/csv"
        )

        st.info(
            "These recommendations support care-team prioritisation. "
            "They do not replace clinical judgement or confirm that "
            "a follow-up call has occurred."
        )


# ============================================================
# 13. SHAP GLOBAL FEATURE IMPORTANCE
# ============================================================

st.header("SHAP Global Feature Importance")

st.write(
    "This explanation estimates how the input features influence "
    "the calibrated model's readmission probability."
)

if st.button("Generate SHAP Global Explanation"):

    with st.spinner(
        "Calculating calibrated-model SHAP values..."
    ):

        transformed_all = transform_to_model_frame(raw_input)

        dense_all = transformed_all.to_numpy()

        if len(dense_all) < 20:

            st.warning(
                "At least 20 records are required for this "
                "global SHAP calculation."
            )

        else:

            background_rows = dense_all[:10]

            explanation_rows = dense_all[10:20]

            global_values = calculate_calibrated_shap(
                explanation_rows,
                background_rows
            )

            mean_abs_values = np.mean(
                np.abs(global_values.values),
                axis=0
            )

            global_explanation = shap.Explanation(
                values=mean_abs_values,

                base_values=float(
                    np.mean(global_values.base_values)
                ),

                data=np.mean(
                    explanation_rows,
                    axis=0
                ),

                feature_names=shap_feature_names
            )

            fig, ax = plt.subplots(figsize=(11, 8))

            plt.sca(ax)

            shap.plots.bar(
                global_explanation,
                max_display=20,
                show=False
            )

            plt.title(
                "Global Feature Importance - "
                "Calibrated Readmission Probability"
            )

            fig.tight_layout()

            st.pyplot(fig)

            plt.close(fig)


# ============================================================
# 14. SHAP INDIVIDUAL PATIENT EXPLANATION
# ============================================================

st.header("SHAP Individual Patient Explanation")

st.write(
    "Select an encounter row to understand the features "
    "contributing to its predicted readmission probability."
)

patient_index = st.number_input(
    "Enter Encounter Row Number",
    min_value=0,
    max_value=len(raw_input) - 1,
    value=0,
    step=1
)

if st.button("Explain Selected Patient"):

    with st.spinner(
        "Calculating calibrated-model SHAP explanation..."
    ):

        transformed_all = transform_to_model_frame(raw_input)

        selected_row = transformed_all.iloc[
            [int(patient_index)]
        ].to_numpy()

        background_rows = transformed_all.iloc[
            :10
        ].to_numpy()

        individual_values = calculate_calibrated_shap(
            selected_row,
            background_rows
        )

        fig, ax = plt.subplots(figsize=(11, 7))

        plt.sca(ax)

        shap.plots.waterfall(
            individual_values[0],
            max_display=15,
            show=False
        )

        plt.title(
            "Individual Encounter SHAP Explanation - "
            f"Row {int(patient_index)}"
        )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


# ============================================================
# 15. SUBGROUP FAIRNESS METRICS
# ============================================================

def calculate_subgroup_metrics(frame, group_column):

    rows = []

    for group_value, subgroup in frame.groupby(
        group_column,
        dropna=False,
        observed=True
    ):

        actual = subgroup[
            "Actual 30-Day Readmission"
        ].astype(int).to_numpy()

        predicted = subgroup[
            "Prediction"
        ].astype(int).to_numpy()

        tp = int(
            ((actual == 1) & (predicted == 1)).sum()
        )

        fp = int(
            ((actual == 0) & (predicted == 1)).sum()
        )

        fn = int(
            ((actual == 1) & (predicted == 0)).sum()
        )

        tn = int(
            ((actual == 0) & (predicted == 0)).sum()
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp)
            else np.nan
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn)
            else np.nan
        )

        false_negative_rate = (
            fn / (fn + tp)
            if (fn + tp)
            else np.nan
        )

        rows.append({

            group_column: str(group_value),

            "Encounters": len(subgroup),

            "Actual 30-Day Readmissions": int(
                actual.sum()
            ),

            "Predicted Positive": int(
                predicted.sum()
            ),

            "Precision": precision,

            "Recall": recall,

            "False Negative Rate": false_negative_rate,

            "True Negatives": tn

        })

    return pd.DataFrame(rows)


# ============================================================
# 16. FAIRNESS EVALUATION
# ============================================================

st.header("Fairness Evaluation")

st.write(
    "Evaluating prediction performance across different "
    "age groups and genders using actual 30-day readmission "
    "outcomes."
)

if "results" in st.session_state:

    results = st.session_state["results"]

    # Age group fairness
    st.subheader("Fairness Analysis by Age Group")

    age_fairness = calculate_subgroup_metrics(
        results,
        "age"
    )

    st.dataframe(
        age_fairness,
        width="stretch"
    )

    age_chart = age_fairness.set_index("age")["Recall"]

    st.write("Recall by Age Group")

    st.bar_chart(age_chart)

    # Gender fairness
    st.subheader("Fairness Analysis by Gender")

    gender_fairness = calculate_subgroup_metrics(
        results,
        "gender"
    )

    st.dataframe(
        gender_fairness,
        width="stretch"
    )

    gender_chart = gender_fairness.set_index("gender")["Recall"]

    st.write("Recall by Gender")

    st.bar_chart(gender_chart)

    st.caption(
        "These are retrospective subgroup performance metrics. "
        "Differences can indicate areas requiring further "
        "investigation; they do not alone establish discrimination "
        "or clinical fairness."
    )

else:

    st.info(
        "Please generate patient predictions first "
        "to view subgroup fairness metrics."
    )


# ============================================================
# 17. PROJECT DISCLAIMER
# ============================================================

st.divider()

st.caption(
    "Academic prototype for retrospective analysis and "
    "demonstration. This application is not a medical device "
    "and must not be used to make clinical decisions without "
    "appropriate validation and healthcare professional oversight."
)
