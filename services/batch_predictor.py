"""
services/batch_predictor.py

Bulk CSV Customer Churn Prediction & Intelligence Hub Service.

Handles CSV parsing, defensive schema and value validation, vectorized ML model
batch inference, persona and driver profiling, summary metric aggregation,
and enriched CSV artifact generation.
"""

import io
import uuid

import pandas as pd
import numpy as np

from services.profiler import (
    calculate_churn_drivers,
    assign_customer_persona,
    generate_retention_recommendations,
)


# Required 19 feature columns
REQUIRED_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


# In-memory storage for processed batch CSV downloads
# { download_id: csv_bytes }
BATCH_DOWNLOAD_CACHE = {}


def process_batch_csv(file_stream, filename, model, max_rows=10000):
    """
    Processes an uploaded CSV file for bulk churn prediction
    and intelligence profiling.

    Args:
        file_stream: File-like stream or file path.
        filename (str): Uploaded filename.
        model: Fitted Scikit-learn Pipeline.
        max_rows (int): Maximum allowed row count.

    Returns:
        tuple:
            (summary_dict, download_id, preview_rows, error_message)
    """

    # ---------------------------------------------------------
    # 0. File validation
    # ---------------------------------------------------------
    if not str(filename).lower().endswith(".csv"):
        return (
            None,
            None,
            None,
            "Validation Error: Uploaded file must be a CSV (.csv).",
        )

    try:
        df = pd.read_csv(file_stream)

    except pd.errors.EmptyDataError:
        return (
            None,
            None,
            None,
            "Validation Error: The uploaded CSV contains no customer records.",
        )

    except Exception as e:
        return (
            None,
            None,
            None,
            f"Validation Error: Failed to parse CSV file ({str(e)}).",
        )

    if df.empty:
        return (
            None,
            None,
            None,
            "Validation Error: The uploaded CSV contains no customer records.",
        )

    if len(df) > max_rows:
        return (
            None,
            None,
            None,
            f"Validation Error: CSV exceeds maximum allowed limit of "
            f"{max_rows} rows (received {len(df)} rows).",
        )

    # Reset index so row numbers are always 0, 1, 2, ...
    df = df.reset_index(drop=True)

    # ---------------------------------------------------------
    # 1. Verify required column names
    # ---------------------------------------------------------

    # Remove accidental spaces from CSV column names
    df.columns = [str(c).strip() for c in df.columns]

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        return (
            None,
            None,
            None,
            "Validation Error: Missing required feature column(s): "
            + ", ".join(missing),
        )

    # Keep only the required 19 model features
    # and maintain the exact order expected by the model.
    input_df = df[REQUIRED_COLUMNS].copy()

    # ---------------------------------------------------------
    # 2. Normalize numeric columns
    # ---------------------------------------------------------

    input_df["SeniorCitizen"] = pd.to_numeric(
        input_df["SeniorCitizen"],
        errors="coerce",
    )

    input_df["tenure"] = pd.to_numeric(
        input_df["tenure"],
        errors="coerce",
    )

    input_df["MonthlyCharges"] = pd.to_numeric(
        input_df["MonthlyCharges"],
        errors="coerce",
    )

    input_df["TotalCharges"] = pd.to_numeric(
        input_df["TotalCharges"],
        errors="coerce",
    )

    # ---------------------------------------------------------
    # 3. Handle blank TotalCharges
    # ---------------------------------------------------------
    #
    # The original Kaggle Telco Customer Churn dataset contains
    # blank TotalCharges values for some customers.
    #
    # These are generally new customers with tenure = 0.
    # For those customers, TotalCharges is treated as 0.
    #

    blank_total_charges = input_df["TotalCharges"].isna()

    valid_new_customer = (
        blank_total_charges
        & (input_df["tenure"] == 0)
    )

    input_df.loc[
        valid_new_customer,
        "TotalCharges"
    ] = 0.0

    # ---------------------------------------------------------
    # 4. Defensive row-level validation
    # ---------------------------------------------------------

    for idx, row in input_df.iterrows():

        # Human-readable CSV row number.
        # +2 because:
        # row 1 = CSV header
        # first data row = row 2
        row_num = idx + 2

        # -----------------------------------------------------
        # SeniorCitizen
        # -----------------------------------------------------
        try:
            sc_val = float(row["SeniorCitizen"])

            if np.isnan(sc_val):
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    "SeniorCitizen cannot be blank.",
                )

            if sc_val not in [0, 1]:
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    f"SeniorCitizen must be 0 or 1 "
                    f"(received: {row['SeniorCitizen']}).",
                )

        except Exception:
            return (
                None,
                None,
                None,
                f"Validation Error (Row {row_num}): "
                f"Invalid SeniorCitizen value "
                f"'{row['SeniorCitizen']}'.",
            )

        # -----------------------------------------------------
        # Tenure
        # -----------------------------------------------------
        try:
            ten_val = float(row["tenure"])

            if np.isnan(ten_val):
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    "Tenure cannot be blank.",
                )

            if ten_val < 0:
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    f"Tenure cannot be negative "
                    f"(received: {ten_val}).",
                )

        except Exception:
            return (
                None,
                None,
                None,
                f"Validation Error (Row {row_num}): "
                f"Invalid numeric tenure "
                f"'{row['tenure']}'.",
            )

        # -----------------------------------------------------
        # MonthlyCharges
        # -----------------------------------------------------
        try:
            mc_val = float(row["MonthlyCharges"])

            if np.isnan(mc_val):
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    "MonthlyCharges cannot be blank.",
                )

            if mc_val < 0:
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    f"MonthlyCharges cannot be negative "
                    f"(received: {mc_val}).",
                )

        except Exception:
            return (
                None,
                None,
                None,
                f"Validation Error (Row {row_num}): "
                f"Invalid numeric MonthlyCharges "
                f"'{row['MonthlyCharges']}'.",
            )

        # -----------------------------------------------------
        # TotalCharges
        # -----------------------------------------------------
        try:
            tc_val = float(row["TotalCharges"])

            if np.isnan(tc_val):
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    "TotalCharges is blank. "
                    "Blank TotalCharges is only allowed when "
                    "tenure is 0.",
                )

            if tc_val < 0:
                return (
                    None,
                    None,
                    None,
                    f"Validation Error (Row {row_num}): "
                    f"TotalCharges cannot be negative "
                    f"(received: {tc_val}).",
                )

        except Exception:
            return (
                None,
                None,
                None,
                f"Validation Error (Row {row_num}): "
                f"Invalid numeric TotalCharges "
                f"'{row['TotalCharges']}'.",
            )

    # ---------------------------------------------------------
    # 5. Vectorized ML inference
    # ---------------------------------------------------------

    try:
        predictions = model.predict(input_df)

        probabilities = (
            model.predict_proba(input_df)[:, 1] * 100
        )

    except Exception as e:
        return (
            None,
            None,
            None,
            f"Model Execution Error: "
            f"Failed to predict batch ({str(e)}).",
        )

    # ---------------------------------------------------------
    # 6. Row-by-row profiling and enriched data build
    # ---------------------------------------------------------

    enriched_df = df.copy()

    churn_preds_str = []
    churn_probs = []
    risk_levels = []
    personas = []
    recommendations = []

    top_driver_1 = []
    top_driver_2 = []
    top_driver_3 = []

    high_risk_count = 0
    med_risk_count = 0
    low_risk_count = 0

    high_risk_revenue_sum = 0.0

    for idx in range(len(input_df)):

        pred = predictions[idx]

        proba = round(
            float(probabilities[idx]),
            2,
        )

        row_dict = input_df.iloc[idx].to_dict()

        # -----------------------------------------------------
        # Prediction text
        # -----------------------------------------------------

        if int(pred) == 1:
            pred_text = "Customer is likely to churn"
        else:
            pred_text = "Customer is unlikely to churn"

        # -----------------------------------------------------
        # Risk level
        # -----------------------------------------------------

        if proba >= 70:

            risk_level = "High Risk"

            high_risk_count += 1

            high_risk_revenue_sum += float(
                row_dict.get("MonthlyCharges", 0)
            )

        elif proba >= 40:

            risk_level = "Medium Risk"

            med_risk_count += 1

        else:

            risk_level = "Low Risk"

            low_risk_count += 1

        # -----------------------------------------------------
        # Customer persona
        # -----------------------------------------------------

        persona_info = assign_customer_persona(
            row_dict,
            proba,
        )

        # -----------------------------------------------------
        # Churn drivers
        # -----------------------------------------------------

        try:
            high_drivers, _ = calculate_churn_drivers(
                input_df.iloc[[idx]],
                model,
                top_n=3,
            )
        except Exception:
            high_drivers = []

        # -----------------------------------------------------
        # Retention recommendations
        # -----------------------------------------------------

        recs = generate_retention_recommendations(
            row_dict,
            proba,
            high_drivers,
            persona_info,
        )

        if recs:
            primary_rec = recs[0]["action"]
        else:
            primary_rec = persona_info["recommended_action"]

        # -----------------------------------------------------
        # Top 3 drivers
        # -----------------------------------------------------

        d1 = (
            high_drivers[0]["label"]
            if len(high_drivers) > 0
            else "N/A"
        )

        d2 = (
            high_drivers[1]["label"]
            if len(high_drivers) > 1
            else "N/A"
        )

        d3 = (
            high_drivers[2]["label"]
            if len(high_drivers) > 2
            else "N/A"
        )

        # -----------------------------------------------------
        # Store results
        # -----------------------------------------------------

        churn_preds_str.append(pred_text)
        churn_probs.append(proba)
        risk_levels.append(risk_level)
        personas.append(persona_info["name"])
        recommendations.append(primary_rec)

        top_driver_1.append(d1)
        top_driver_2.append(d2)
        top_driver_3.append(d3)

    # ---------------------------------------------------------
    # 7. Attach enriched output columns
    # ---------------------------------------------------------

    enriched_df["ChurnPrediction"] = churn_preds_str
    enriched_df["ChurnProbability"] = churn_probs
    enriched_df["RiskLevel"] = risk_levels
    enriched_df["Persona"] = personas
    enriched_df["RecommendedAction"] = recommendations

    enriched_df["TopRiskDriver1"] = top_driver_1
    enriched_df["TopRiskDriver2"] = top_driver_2
    enriched_df["TopRiskDriver3"] = top_driver_3

    # ---------------------------------------------------------
    # 8. Summary metrics
    # ---------------------------------------------------------

    total_customers = len(input_df)

    avg_proba = (
        round(
            float(np.mean(churn_probs)),
            2,
        )
        if total_customers > 0
        else 0.0
    )

    summary_metrics = {
        "total_customers": total_customers,

        "high_risk_count": high_risk_count,
        "medium_risk_count": med_risk_count,
        "low_risk_count": low_risk_count,

        "high_risk_pct": (
            round(
                (high_risk_count / total_customers) * 100,
                1,
            )
            if total_customers > 0
            else 0
        ),

        "medium_risk_pct": (
            round(
                (med_risk_count / total_customers) * 100,
                1,
            )
            if total_customers > 0
            else 0
        ),

        "low_risk_pct": (
            round(
                (low_risk_count / total_customers) * 100,
                1,
            )
            if total_customers > 0
            else 0
        ),

        "avg_churn_probability": avg_proba,

        "estimated_revenue_at_risk": round(
            high_risk_revenue_sum,
            2,
        ),
    }

    # ---------------------------------------------------------
    # 9. Store enriched CSV in download cache
    # ---------------------------------------------------------

    csv_buffer = io.StringIO()

    enriched_df.to_csv(
        csv_buffer,
        index=False,
    )

    csv_bytes = csv_buffer.getvalue().encode(
        "utf-8"
    )

    download_id = str(uuid.uuid4())

    BATCH_DOWNLOAD_CACHE[download_id] = csv_bytes

    # ---------------------------------------------------------
    # 10. Preview first 5 rows
    # ---------------------------------------------------------

    preview_records = (
        enriched_df
        .head(5)
        .to_dict(orient="records")
    )

    return (
        summary_metrics,
        download_id,
        preview_records,
        None,
    )