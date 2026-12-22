
import pandas as pd


def optimize_followup_capacity(
    predictions,
    capacity,
    threshold=0.1373984333869345
):
    """
    Prioritise patients for follow-up calls using
    predicted 30-day readmission probabilities.

    Required columns:
        patient_id
        readmission_probability

    Returns:
        selected: Patients allocated follow-up calls
        not_selected: Eligible patients waiting for capacity
        summary: Allocation statistics
    """

    # Step 1: Validate capacity
    if (
        not isinstance(capacity, int)
        or isinstance(capacity, bool)
        or capacity < 0
    ):
        raise ValueError("Capacity must be a non-negative integer.")

    # Step 2: Validate input columns
    required_columns = [
        "patient_id",
        "readmission_probability"
    ]

    for column in required_columns:
        if column not in predictions.columns:
            raise ValueError(f"Missing required column: {column}")

    # Step 3: Create a copy
    data = predictions[required_columns].copy()

    # Step 4: Validate patient IDs
    if data["patient_id"].isna().any():
        raise ValueError("Patient IDs cannot be missing.")

    if data["patient_id"].duplicated().any():
        raise ValueError("Duplicate patient IDs found.")

    # Step 5: Validate probabilities
    data["readmission_probability"] = pd.to_numeric(
        data["readmission_probability"],
        errors="raise"
    )

    if data["readmission_probability"].isna().any():
        raise ValueError("Probabilities cannot be missing.")

    if not data["readmission_probability"].between(0, 1).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    # Step 6: Identify eligible patients
    eligible = data[
        data["readmission_probability"] >= threshold
    ].copy()

    # Step 7: Rank eligible patients
    eligible = eligible.sort_values(
        by="readmission_probability",
        ascending=False,
        kind="mergesort"
    ).reset_index(drop=True)

    eligible["priority_rank"] = range(1, len(eligible) + 1)

    # Step 8: Allocate follow-up capacity
    selected = eligible.head(capacity).copy()
    selected["followup_status"] = "Selected for follow-up"

    not_selected = eligible.iloc[capacity:].copy()
    not_selected["followup_status"] = "Waiting for follow-up capacity"

    # Step 9: Generate summary
    summary = {
        "total_patients": len(data),
        "eligible_patients": len(eligible),
        "available_capacity": capacity,
        "selected_patients": len(selected),
        "waiting_patients": len(not_selected),
        "threshold": threshold
    }

    return selected, not_selected, summary
