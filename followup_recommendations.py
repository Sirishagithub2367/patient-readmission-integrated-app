
THRESHOLD = 0.1373984333869345


def generate_recommendations(data):

    required_columns = [
        "patient_id",
        "readmission_probability",
        "priority_rank"
    ]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(f"Missing column: {column}")

    if data["patient_id"].duplicated().any():
        raise ValueError("Duplicate encounter IDs found.")

    if not data["readmission_probability"].between(0, 1).all():
        raise ValueError("Invalid probability values.")

    if not (data["readmission_probability"] >= THRESHOLD).all():
        raise ValueError(
            "Input contains encounters below the model threshold."
        )

    result = data.copy()

    result["priority_level"] = "Priority Follow-up"

    result["recommended_action"] = (
        "Contact patient within 48 hours of discharge"
    )

    result["medication_review"] = (
        "Review medication changes and adherence"
    )

    result["appointment_recommendation"] = (
        "Arrange an early follow-up appointment if clinically appropriate"
    )

    result["care_team_instruction"] = (
        "Confirm patient status, identify barriers to care, "
        "and document the follow-up outcome"
    )

    result["recommendation_reason"] = (
        "Encounter exceeded the model's selected validation threshold"
    )

    result["clinical_note"] = (
        "Decision-support recommendation only. "
        "Care team must review and determine appropriate action."
    )

    return result
