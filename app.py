"""
app.py

Telecom Churn Driver & Persona Profiler Flask Application.

Serves web views and REST API endpoints for single-customer churn prediction,
feature driver extraction, persona profiling, retention strategy generation,
and Bulk CSV Intelligence processing.
"""

import os
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify, Response, send_file

from services.profiler import generate_customer_profile
from services.batch_predictor import process_batch_csv, BATCH_DOWNLOAD_CACHE

app = Flask(__name__)

# ==========================================
# RELIABLE ABSOLUTE MODEL & METRICS LOADING
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHURN_MODEL_PATH = os.path.join(BASE_DIR, "models", "churn_model.pkl")
LOGISTIC_MODEL_PATH = os.path.join(BASE_DIR, "models", "logistic_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "data", "sample_customers.csv")

# Load trained models safely on server launch
try:
    churn_model = joblib.load(CHURN_MODEL_PATH)
    logistic_model = joblib.load(LOGISTIC_MODEL_PATH)
    print("Models loaded successfully from absolute paths.")
except Exception as e:
    print(f"Error loading model files: {e}")
    churn_model = None
    logistic_model = None

# Load model evaluation metrics
model_metrics = {}
try:
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            model_metrics = json.load(f)
        print("Model metrics loaded successfully.")
except Exception as e:
    print(f"Error loading metrics JSON: {e}")

# List of required input fields for validation
REQUIRED_FIELDS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
]


def parse_and_validate_input(raw_input):
    """
    Defensive input parser and validator for single customer predictions.
    """
    if not isinstance(raw_input, dict):
        raw_input = raw_input.to_dict()

    missing_fields = [f for f in REQUIRED_FIELDS if f not in raw_input or str(raw_input[f]).strip() == ""]
    if missing_fields:
        return None, f"Validation Error: Missing required field(s): {', '.join(missing_fields)}"

    parsed = {}
    for field in REQUIRED_FIELDS:
        parsed[field] = str(raw_input[field]).strip()

    try:
        senior_val = int(parsed["SeniorCitizen"])
        if senior_val not in [0, 1]:
            return None, "Validation Error: SeniorCitizen must be 0 (No) or 1 (Yes)."
        parsed["SeniorCitizen"] = senior_val
    except (ValueError, TypeError):
        return None, "Validation Error: SeniorCitizen must be a valid integer (0 or 1)."

    try:
        tenure_val = float(parsed["tenure"])
        if tenure_val < 0:
            return None, f"Validation Error: Tenure cannot be negative (received: {tenure_val})."
        parsed["tenure"] = tenure_val
    except (ValueError, TypeError):
        return None, f"Validation Error: Tenure must be a valid numeric number (received: {parsed['tenure']})."

    try:
        mc_val = float(parsed["MonthlyCharges"])
        if mc_val < 0:
            return None, f"Validation Error: Monthly Charges cannot be negative (received: {mc_val})."
        parsed["MonthlyCharges"] = mc_val
    except (ValueError, TypeError):
        return None, f"Validation Error: Monthly Charges must be a numeric value (received: {parsed['MonthlyCharges']})."

    try:
        tc_val = float(parsed["TotalCharges"])
        if tc_val < 0:
            return None, f"Validation Error: Total Charges cannot be negative (received: {tc_val})."
        parsed["TotalCharges"] = tc_val
    except (ValueError, TypeError):
        return None, f"Validation Error: Total Charges must be a numeric value (received: {parsed['TotalCharges']})."

    return parsed, None


@app.route("/")
def home():
    """Renders the main web profiler dashboard page."""
    return render_template("index.html", metrics=model_metrics)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Single Customer Web Form submission endpoint.
    """
    if churn_model is None:
        return render_template(
            "index.html",
            error="System Error: ML models are not loaded. Please train models first.",
            metrics=model_metrics
        )

    raw_data = request.form.to_dict()
    parsed_data, error_msg = parse_and_validate_input(raw_data)

    if error_msg:
        return render_template(
            "index.html",
            error=error_msg,
            form_data=raw_data,
            metrics=model_metrics
        )

    try:
        input_data = pd.DataFrame([parsed_data])

        churn_prediction = churn_model.predict(input_data)[0]
        churn_probability = 0
        if hasattr(churn_model, "predict_proba"):
            churn_probability = churn_model.predict_proba(input_data)[0][1] * 100

        logistic_prediction = logistic_model.predict(input_data)[0]
        logistic_probability = 0
        if hasattr(logistic_model, "predict_proba"):
            logistic_probability = logistic_model.predict_proba(input_data)[0][1] * 100

        if churn_probability >= 70:
            risk_level = "High Risk"
        elif churn_probability >= 40:
            risk_level = "Medium Risk"
        else:
            risk_level = "Low Risk"

        churn_result = (
            "Customer is likely to churn"
            if str(churn_prediction).lower() in ["1", "yes", "true"]
            else "Customer is unlikely to churn"
        )

        profile = generate_customer_profile(parsed_data, churn_model)

        return render_template(
            "index.html",
            prediction=churn_result,
            probability=round(churn_probability, 2),
            risk_level=risk_level,
            logistic_prediction=logistic_prediction,
            logistic_probability=round(logistic_probability, 2),
            profile=profile,
            form_data=parsed_data,
            metrics=model_metrics
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"Prediction Processing Error: {str(e)}",
            form_data=raw_data,
            metrics=model_metrics
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    RESTful JSON API endpoint for single customer churn prediction.
    """
    if churn_model is None:
        return jsonify({
            "status": "error",
            "error": "System Error: ML models are not loaded on server."
        }), 500

    if request.is_json:
        raw_data = request.get_json()
    else:
        raw_data = request.form.to_dict()

    if not raw_data:
        return jsonify({
            "status": "error",
            "error": "Invalid Request: No input data provided."
        }), 400

    parsed_data, error_msg = parse_and_validate_input(raw_data)

    if error_msg:
        return jsonify({
            "status": "error",
            "error": error_msg
        }), 400

    try:
        profile = generate_customer_profile(parsed_data, churn_model)

        response_data = {
            "status": "success",
            "churn_prediction": profile["prediction"],
            "churn_prediction_numeric": profile["churn_prediction"],
            "churn_probability": profile["churn_probability"],
            "risk_level": profile["risk_level"],
            "persona": profile["persona"],
            "higher_risk_drivers": profile["higher_risk_drivers"],
            "lower_risk_signals": profile["lower_risk_signals"],
            "recommendations": profile["recommendations"]
        }

        return jsonify(response_data), 200

    except Exception as e:
        return jsonify({
            "status": "error",
            "error": f"Internal Processing Error: {str(e)}"
        }), 500


@app.route("/batch-predict", methods=["POST"])
def batch_predict():
    """
    Bulk CSV upload & batch prediction endpoint.
    """
    if churn_model is None:
        return render_template(
            "index.html",
            batch_error="System Error: ML models are not loaded on server.",
            metrics=model_metrics,
            active_tab="batch"
        )

    if "csv_file" not in request.files:
        return render_template(
            "index.html",
            batch_error="Validation Error: No CSV file uploaded in request.",
            metrics=model_metrics,
            active_tab="batch"
        )

    file = request.files["csv_file"]
    if not file or file.filename.strip() == "":
        return render_template(
            "index.html",
            batch_error="Validation Error: No CSV file selected.",
            metrics=model_metrics,
            active_tab="batch"
        )

    summary_metrics, download_id, preview_records, error_msg = process_batch_csv(
        file.stream, file.filename, churn_model
    )

    if error_msg:
        return render_template(
            "index.html",
            batch_error=error_msg,
            metrics=model_metrics,
            active_tab="batch"
        )

    return render_template(
        "index.html",
        batch_results=summary_metrics,
        batch_download_id=download_id,
        batch_preview=preview_records,
        metrics=model_metrics,
        active_tab="batch"
    )


@app.route("/download-batch/<download_id>")
def download_batch(download_id):
    """
    Downloads the processed enriched CSV for a specific batch execution.
    """
    if download_id not in BATCH_DOWNLOAD_CACHE:
        return "Error: Download link expired or invalid ID.", 404

    csv_bytes = BATCH_DOWNLOAD_CACHE[download_id]
    return Response(
        csv_bytes,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=telecom_churn_enriched_results.csv"}
    )


@app.route("/download-sample-csv")
def download_sample_csv():
    """
    Downloads a sample CSV containing 10 realistic customer records for testing.
    """
    if os.path.exists(SAMPLE_CSV_PATH):
        return send_file(
            SAMPLE_CSV_PATH,
            as_attachment=True,
            download_name="sample_customers.csv",
            mimetype="text/csv"
        )
    return "Error: Sample CSV file not found.", 404


if __name__ == "__main__":
    app.run(debug=True)