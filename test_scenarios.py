import joblib
import json
from services.profiler import generate_customer_profile

# Load fitted churn model
model = joblib.load("models/churn_model.pkl")

# Scenario 1: High-risk new customer
scenario_1 = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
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
    "MonthlyCharges": 89.85,
    "TotalCharges": 89.85
}

# Scenario 2: Likely loyal long-term customer
scenario_2 = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 65.20,
    "TotalCharges": 3912.00
}

# Scenario 3: High-value customer with elevated churn risk
scenario_3 = {
    "gender": "Male",
    "SeniorCitizen": 1,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 24,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 105.50,
    "TotalCharges": 2532.00
}

scenarios = [
    ("Scenario 1: High-Risk New Customer", scenario_1),
    ("Scenario 2: Likely Loyal Long-Term Customer", scenario_2),
    ("Scenario 3: High-Value Customer with Elevated Churn Risk", scenario_3)
]

for title, data in scenarios:
    print("\n" + "="*70)
    print(f" {title}")
    print("="*70)
    profile = generate_customer_profile(data, model)
    print(f"Churn Prediction : {profile['prediction']}")
    print(f"Churn Probability: {profile['churn_probability']}%")
    print(f"Risk Level       : {profile['risk_level']}")
    print(f"Assigned Persona : {profile['persona']['name']}")
    print(f"Persona Reason   : {profile['persona']['why_matched']}")
    print(f"Persona Action   : {profile['persona']['recommended_action']}")
    
    print("\nHigher Risk Drivers:")
    for d in profile["higher_risk_drivers"]:
        print(f"  - {d['label']} (Strength: {d['strength']})")
        
    print("\nLower Risk Signals (Retention Anchors):")
    for s in profile["lower_risk_signals"]:
        print(f"  - {s['label']} (Strength: {s['strength']})")
        
    print("\nRetention Recommendations:")
    for r in profile["recommendations"]:
        print(f"  - [{r['type']}] {r['action']}")
