"""
test_backend.py

Backend hardening and API verification test suite for Step 3.
"""

import json
from app import app

client = app.test_client()

valid_payload = {
    "gender": "Female",
    "SeniorCitizen": "0",
    "Partner": "No",
    "Dependents": "No",
    "tenure": "1",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": "89.85",
    "TotalCharges": "89.85"
}

def test_valid_html_predict():
    print("\n--- Test 1: Valid HTML /predict Form Submission ---")
    response = client.post("/predict", data=valid_payload)
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Customer is likely to churn" in html, "Expected churn prediction text"
    assert "High Risk" in html, "Expected High Risk level"
    assert "New At-Risk Customer" in html, "Expected Persona Profile"
    assert 'value="89.85"' in html, "Expected form state preservation (MonthlyCharges)"
    print("Test 1 PASSED! (Status 200, Prediction, Persona, and Form State Preserved)")

def test_invalid_numeric_input():
    print("\n--- Test 2: Invalid Numeric Input (Negative Tenure) ---")
    bad_payload = valid_payload.copy()
    bad_payload["tenure"] = "-10"
    
    response = client.post("/predict", data=bad_payload)
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Validation Error: Tenure cannot be negative" in html, "Expected friendly validation message"
    assert "Traceback" not in html, "No raw traceback exposed"
    print("Test 2 PASSED! (Friendly validation message rendered, zero Python tracebacks exposed)")

def test_missing_field_input():
    print("\n--- Test 3: Missing Field Input ---")
    missing_payload = valid_payload.copy()
    del missing_payload["Contract"]
    
    response = client.post("/predict", data=missing_payload)
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Validation Error: Missing required field(s): Contract" in html, "Expected missing field validation"
    print("Test 3 PASSED! (Missing field caught gracefully)")

def test_valid_api_predict():
    print("\n--- Test 4: Valid JSON POST /api/predict ---")
    response = client.post(
        "/api/predict",
        data=json.dumps(valid_payload),
        content_type="application/json"
    )
    data = response.get_json()
    
    assert response.status_code == 200, "Expected status code 200"
    assert data["status"] == "success", "Expected success status"
    assert data["churn_prediction"] == "Customer is likely to churn", "Expected prediction string"
    assert data["churn_probability"] == 78.69, f"Expected 78.69 probability, got {data['churn_probability']}"
    assert data["risk_level"] == "High Risk", "Expected High Risk level"
    assert data["persona"]["name"] == "New At-Risk Customer", "Expected Persona object"
    assert len(data["higher_risk_drivers"]) > 0, "Expected higher risk drivers list"
    assert len(data["recommendations"]) > 0, "Expected retention recommendations list"
    print("Test 4 PASSED! (JSON REST API returned full structured profile with HTTP 200)")

def test_invalid_api_predict():
    print("\n--- Test 5: Invalid JSON POST /api/predict ---")
    bad_payload = valid_payload.copy()
    bad_payload["MonthlyCharges"] = "not_a_number"
    
    response = client.post(
        "/api/predict",
        data=json.dumps(bad_payload),
        content_type="application/json"
    )
    data = response.get_json()
    
    assert response.status_code == 400, "Expected HTTP 400 Bad Request"
    assert data["status"] == "error", "Expected error status"
    assert "Validation Error" in data["error"], "Expected validation error text"
    print("Test 5 PASSED! (JSON REST API returned HTTP 400 Bad Request with error payload)")

if __name__ == "__main__":
    print("="*60)
    print(" RUNNING STEP 3 BACKEND HARDENING TEST SUITE")
    print("="*60)
    test_valid_html_predict()
    test_invalid_numeric_input()
    test_missing_field_input()
    test_valid_api_predict()
    test_invalid_api_predict()
    print("\n" + "="*60)
    print(" ALL 5 BACKEND TESTS PASSED SUCCESSFULLY!")
    print("="*60)
