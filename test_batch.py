"""
test_batch.py

Automated test suite for Step 5 Bulk CSV Prediction & Intelligence Hub.
Tests 10 batch validation and regression scenarios.
"""

import io
import json
import pandas as pd
from app import app, SAMPLE_CSV_PATH

client = app.test_client()


def get_valid_csv_bytes(num_rows=10):
    df = pd.read_csv(SAMPLE_CSV_PATH)
    subset = df.head(num_rows)
    csv_buf = io.StringIO()
    subset.to_csv(csv_buf, index=False)
    return csv_buf.getvalue().encode("utf-8")


def test_1_valid_csv_upload():
    print("\n--- Test 1: Valid CSV Upload ---")
    csv_bytes = get_valid_csv_bytes(10)
    data = {"csv_file": (io.BytesIO(csv_bytes), "sample.csv")}
    
    response = client.post("/batch-predict", data=data, content_type="multipart/form-data")
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Bulk CSV Processing Telemetry Summary" in html, "Expected telemetry summary"
    assert "Download Enriched Intelligence CSV" in html, "Expected download button"
    print("Test 1 PASSED!")


def test_2_missing_required_column():
    print("\n--- Test 2: CSV Missing Required Column ---")
    df = pd.read_csv(SAMPLE_CSV_PATH)
    df_missing = df.drop(columns=["Contract"])
    csv_buf = io.StringIO()
    df_missing.to_csv(csv_buf, index=False)
    
    data = {"csv_file": (io.BytesIO(csv_buf.getvalue().encode("utf-8")), "bad_cols.csv")}
    response = client.post("/batch-predict", data=data, content_type="multipart/form-data")
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Missing required feature column(s): Contract" in html, "Expected column error message"
    print("Test 2 PASSED!")


def test_3_empty_csv():
    print("\n--- Test 3: Empty CSV File ---")
    data = {"csv_file": (io.BytesIO(b""), "empty.csv")}
    response = client.post("/batch-predict", data=data, content_type="multipart/form-data")
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "The uploaded CSV contains no customer records" in html, "Expected empty CSV error message"
    print("Test 3 PASSED!")


def test_4_invalid_numeric_value():
    print("\n--- Test 4: Invalid Numeric Value in Row ---")
    df = pd.read_csv(SAMPLE_CSV_PATH).head(3)
    df["tenure"] = df["tenure"].astype(str)
    df.at[1, "tenure"] = "not_a_number"
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    
    data = {"csv_file": (io.BytesIO(csv_buf.getvalue().encode("utf-8")), "invalid_num.csv")}
    response = client.post("/batch-predict", data=data, content_type="multipart/form-data")
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Validation Error (Row 2): Invalid numeric tenure" in html, "Expected row validation error"
    print("Test 4 PASSED!")


def test_5_negative_monthly_charges():
    print("\n--- Test 5: Negative MonthlyCharges ---")
    df = pd.read_csv(SAMPLE_CSV_PATH).head(3)
    df.at[0, "MonthlyCharges"] = -75.50
    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    
    data = {"csv_file": (io.BytesIO(csv_buf.getvalue().encode("utf-8")), "neg_charge.csv")}
    response = client.post("/batch-predict", data=data, content_type="multipart/form-data")
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Validation Error (Row 1): MonthlyCharges cannot be negative" in html, "Expected negative charge validation"
    print("Test 5 PASSED!")


def test_6_single_row_csv():
    print("\n--- Test 6: Single-Row CSV Upload ---")
    csv_bytes = get_valid_csv_bytes(1)
    data = {"csv_file": (io.BytesIO(csv_bytes), "single.csv")}
    
    response = client.post("/batch-predict", data=data, content_type="multipart/form-data")
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "Total Customers Processed" in html, "Expected summary"
    print("Test 6 PASSED!")


def test_7_multiple_row_csv():
    print("\n--- Test 7: Multiple-Row (10 Rows) CSV Upload ---")
    csv_bytes = get_valid_csv_bytes(10)
    data = {"csv_file": (io.BytesIO(csv_bytes), "multi.csv")}
    
    response = client.post("/batch-predict", data=data, content_type="multipart/form-data")
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200, "Expected status code 200"
    assert "10" in html, "Expected 10 total customers count"
    print("Test 7 PASSED!")


def test_8_verify_output_csv_columns():
    print("\n--- Test 8: Output CSV Column Verification ---")
    from services.batch_predictor import process_batch_csv, BATCH_DOWNLOAD_CACHE
    from app import churn_model
    
    with open(SAMPLE_CSV_PATH, "rb") as f:
        summary, download_id, preview, err = process_batch_csv(f, "sample_customers.csv", churn_model)
        
    assert err is None, f"Expected no error, got {err}"
    assert download_id in BATCH_DOWNLOAD_CACHE, "Expected download_id in cache"
    
    csv_bytes = BATCH_DOWNLOAD_CACHE[download_id]
    result_df = pd.read_csv(io.BytesIO(csv_bytes))
    
    expected_new_cols = [
        "ChurnPrediction", "ChurnProbability", "RiskLevel",
        "Persona", "RecommendedAction", "TopRiskDriver1",
        "TopRiskDriver2", "TopRiskDriver3"
    ]
    for col in expected_new_cols:
        assert col in result_df.columns, f"Expected column {col} in output CSV"
        
    print("Test 8 PASSED! (Output CSV verified with all 8 new intelligence columns)")


def test_9_existing_single_predict_regression():
    print("\n--- Test 9: Regression - Single /predict Form Submission ---")
    valid_payload = {
        "gender": "Female", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No",
        "tenure": "1", "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": "89.85", "TotalCharges": "89.85"
    }
    response = client.post("/predict", data=valid_payload)
    html = response.get_data(as_text=True)
    
    assert response.status_code == 200
    assert "Customer is likely to churn" in html
    assert "New At-Risk Customer" in html
    print("Test 9 PASSED! (Single /predict regression test intact)")


def test_10_existing_api_predict_regression():
    print("\n--- Test 10: Regression - POST /api/predict JSON REST API ---")
    valid_payload = {
        "gender": "Female", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No",
        "tenure": "1", "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes", "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check", "MonthlyCharges": "89.85", "TotalCharges": "89.85"
    }
    response = client.post("/api/predict", data=json.dumps(valid_payload), content_type="application/json")
    data = response.get_json()
    
    assert response.status_code == 200
    assert data["status"] == "success"
    assert data["persona"]["name"] == "New At-Risk Customer"
    print("Test 10 PASSED! (REST API regression test intact)")


if __name__ == "__main__":
    print("="*65)
    print(" RUNNING STEP 5 BULK CSV & REGRESSION TEST SUITE")
    print("="*65)
    test_1_valid_csv_upload()
    test_2_missing_required_column()
    test_3_empty_csv()
    test_4_invalid_numeric_value()
    test_5_negative_monthly_charges()
    test_6_single_row_csv()
    test_7_multiple_row_csv()
    test_8_verify_output_csv_columns()
    test_9_existing_single_predict_regression()
    test_10_existing_api_predict_regression()
    print("\n" + "="*65)
    print(" ALL 10 STEP 5 TESTS PASSED SUCCESSFULLY!")
    print("="*65)
