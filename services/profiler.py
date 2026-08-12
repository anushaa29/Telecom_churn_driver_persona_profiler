"""
services/profiler.py

Telecom Churn Driver & Persona Profiling Module.

Provides model-derived feature driver extraction, rule-based customer persona
classification, and actionable retention recommendations.

NOTE ON METHODOLOGY:
- Feature drivers are statistical model signals derived from Logistic Regression
  coefficients and preprocessed feature inputs. They represent statistical associations
  with higher or lower churn probability within the model, NOT proven causal relationships.
- Persona classification is a business-rule intelligence layer built on top of the ML model outputs.
"""

import json
import os
import joblib
import numpy as np
import pandas as pd

# Human-friendly feature labels for display
FEATURE_LABEL_MAP = {
    # Contract
    "Contract_Month-to-month": "Month-to-month contract terms",
    "Contract_One year": "1-year annual contract commitment",
    "Contract_Two year": "2-year long-term contract commitment",
    
    # Payment Method
    "PaymentMethod_Electronic check": "Manual electronic check payment",
    "PaymentMethod_Mailed check": "Mailed check payment method",
    "PaymentMethod_Bank transfer (automatic)": "Automated bank transfer payment",
    "PaymentMethod_Credit card (automatic)": "Automated credit card payment",
    
    # Internet Service
    "InternetService_Fiber optic": "Fiber optic internet service",
    "InternetService_DSL": "DSL internet service",
    "InternetService_No": "No internet service subscribed",
    
    # Security & Support Add-ons
    "OnlineSecurity_No": "No online security service",
    "OnlineSecurity_Yes": "Active online security protection",
    "OnlineSecurity_No internet service": "No internet service (no security needed)",
    "TechSupport_No": "No technical support service",
    "TechSupport_Yes": "Active premium technical support",
    "TechSupport_No internet service": "No internet service (no tech support needed)",
    
    # Backup & Protection
    "OnlineBackup_No": "No online cloud backup service",
    "OnlineBackup_Yes": "Active online cloud backup",
    "DeviceProtection_No": "No equipment/device protection plan",
    "DeviceProtection_Yes": "Active device protection plan",
    
    # Streaming
    "StreamingTV_Yes": "Streaming TV service active",
    "StreamingTV_No": "No streaming TV service",
    "StreamingMovies_Yes": "Streaming movies service active",
    "StreamingMovies_No": "No streaming movies service",
    
    # Billing & Demographics
    "PaperlessBilling_Yes": "Paperless billing enabled",
    "PaperlessBilling_No": "Paper billing method",
    "SeniorCitizen": "Senior citizen subscriber status",
    "Partner_No": "Single subscriber (no partner on plan)",
    "Partner_Yes": "Partner included on account",
    "Dependents_No": "No dependents on account",
    "Dependents_Yes": "Dependents included on account",
    "PhoneService_Yes": "Phone service active",
    "PhoneService_No": "No phone service active",
    "MultipleLines_Yes": "Multiple phone lines active",
    "MultipleLines_No": "Single phone line active",
    "tenure": "Short customer tenure",
    "MonthlyCharges": "Monthly charge amount",
    "TotalCharges": "Lifetime total charges",
}

# Centralized Business Rule Configurations for Customer Personas
PERSONA_CONFIG = [
    {
        "key": "new_at_risk",
        "name": "New At-Risk Customer",
        "condition": lambda d, prob: float(d.get("tenure", 999)) <= 12 and prob >= 50,
        "description": "Customer is in their first year of tenure and exhibiting elevated model churn signals.",
        "why_matched": "Low tenure (<= 12 months) combined with elevated predicted churn risk (>= 50%).",
        "recommended_action": "Initiate early onboarding support and offer a 1-year annual contract lock-in discount."
    },
    {
        "key": "high_value_at_risk",
        "name": "High-Value At-Risk Customer",
        "condition": lambda d, prob: float(d.get("MonthlyCharges", 0)) >= 70 and prob >= 40,
        "description": "Premium customer generating high monthly revenue who shows significant churn risk.",
        "why_matched": "High monthly charges ($70+/mo) combined with elevated churn probability (>= 40%).",
        "recommended_action": "Assign priority VIP support, offer account optimization, and provide targeted loyalty incentives."
    },
    {
        "key": "contract_risk",
        "name": "Contract-Risk Customer",
        "condition": lambda d, prob: str(d.get("Contract")) == "Month-to-month" and prob >= 40,
        "description": "Customer on a flexible month-to-month agreement without long-term commitment.",
        "why_matched": "Month-to-month contract structure combined with elevated churn probability (>= 40%).",
        "recommended_action": "Provide promotional discount offers on 1-year or 2-year annual contract upgrades."
    },
    {
        "key": "price_sensitive",
        "name": "Price-Sensitive Customer",
        "condition": lambda d, prob: float(d.get("MonthlyCharges", 0)) >= 60 and str(d.get("PaymentMethod")) == "Electronic check" and prob >= 35,
        "description": "Customer paying higher monthly bills manually via electronic check who may be sensitive to costs.",
        "why_matched": "Elevated monthly charges ($60+/mo) paid manually via Electronic Check with churn risk (>= 35%).",
        "recommended_action": "Suggest automatic payment method discounts (Autopay) and review subscription add-ons."
    },
    {
        "key": "service_dependent",
        "name": "Service-Dependent Customer",
        "condition": lambda d, prob: str(d.get("InternetService")) != "No" and (str(d.get("OnlineSecurity")) == "No" or str(d.get("TechSupport")) == "No") and prob >= 30,
        "description": "Active internet subscriber lacking essential security or technical support services.",
        "why_matched": "Internet subscriber without Online Security or Tech Support add-ons and risk (>= 30%).",
        "recommended_action": "Offer a complimentary trial or bundled discount for Online Security and Tech Support packages."
    },
    {
        "key": "loyal_stable",
        "name": "Loyal Stable Customer",
        "condition": lambda d, prob: True,  # Fallback persona
        "description": "Established or low-risk subscriber with strong retention signals.",
        "why_matched": "Low predicted churn risk or established long-term account tenure.",
        "recommended_action": "Maintain excellent service standards and invite participation in loyalty reward programs."
    }
]


def calculate_churn_drivers(input_df, model, top_n=4):
    """
    Calculates feature contribution to churn probability using actual Logistic Regression
    coefficients and preprocessed feature inputs.

    Returns:
        higher_risk_drivers: List of dicts representing top positive churn signals.
        lower_risk_signals: List of dicts representing top negative churn signals (retention anchors).
    """
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Transform input through pipeline preprocessor
    x_trans = preprocessor.transform(input_df)[0]

    # Extract feature names
    numeric_features = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    cat_features = [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod"
    ]
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    encoded_cat_names = cat_encoder.get_feature_names_out(cat_features).tolist()

    all_feature_names = numeric_features + encoded_cat_names
    coefficients = classifier.coef_[0]

    # Calculate log-odds contribution per feature: coef * transformed_value
    contributions = coefficients * x_trans

    driver_records = []
    max_abs_contrib = max(np.max(np.abs(contributions)), 1e-6)

    for feat_name, val, coef, contrib in zip(all_feature_names, x_trans, coefficients, contributions):
        # Ignore inactive categorical features (value == 0)
        if abs(val) < 1e-5:
            continue

        # Human friendly label lookup
        label = FEATURE_LABEL_MAP.get(feat_name, feat_name.replace("_", " "))

        # Dynamic label formatting for numerical features based on actual input value
        if feat_name == "tenure":
            actual_tenure = input_df["tenure"].values[0]
            if actual_tenure <= 12:
                label = f"Short account tenure ({int(actual_tenure)} mo)"
            else:
                label = f"Long account tenure ({int(actual_tenure)} mo)"
        elif feat_name == "MonthlyCharges":
            actual_mc = input_df["MonthlyCharges"].values[0]
            label = f"Monthly charges level (${actual_mc:.2f}/mo)"

        normalized_strength = round(float(abs(contrib) / max_abs_contrib), 2)

        if contrib > 0:
            direction = "higher_churn_risk"
            explanation = (
                f"Model signal associated with higher churn risk based on {label.lower()}."
            )
        else:
            direction = "lower_churn_risk"
            explanation = (
                f"Model signal associated with lower churn risk (retention anchor) based on {label.lower()}."
            )

        driver_records.append({
            "feature": feat_name,
            "label": label,
            "direction": direction,
            "contribution": float(contrib),
            "strength": normalized_strength,
            "explanation": explanation
        })

    # Sort positive contributions for higher risk drivers
    higher_risk_drivers = sorted(
        [d for d in driver_records if d["direction"] == "higher_churn_risk"],
        key=lambda x: x["contribution"],
        reverse=True
    )[:top_n]

    # Sort negative contributions for lower risk signals
    lower_risk_signals = sorted(
        [d for d in driver_records if d["direction"] == "lower_churn_risk"],
        key=lambda x: x["contribution"]
    )[:top_n]

    return higher_risk_drivers, lower_risk_signals


def assign_customer_persona(input_data, churn_probability):
    """
    Rule-based customer persona classification engine.

    Evaluates customer attributes against defined business rules to categorize
    the subscriber into an actionable segment.
    """
    for config in PERSONA_CONFIG:
        if config["condition"](input_data, churn_probability):
            return {
                "key": config["key"],
                "name": config["name"],
                "description": config["description"],
                "why_matched": config["why_matched"],
                "recommended_action": config["recommended_action"]
            }

    # Fallback to loyal stable persona
    fallback = PERSONA_CONFIG[-1]
    return {
        "key": fallback["key"],
        "name": fallback["name"],
        "description": fallback["description"],
        "why_matched": fallback["why_matched"],
        "recommended_action": fallback["recommended_action"]
    }


def generate_retention_recommendations(input_data, churn_probability, higher_risk_drivers, persona):
    """
    Generates actionable business retention recommendations based on customer attributes
    and identified risk signals.
    """
    recommendations = []

    # Persona recommendation first
    if persona and persona.get("recommended_action"):
        recommendations.append({
            "type": "Primary Persona Strategy",
            "action": persona["recommended_action"]
        })

    # Signal-specific recommendations
    contract = str(input_data.get("Contract"))
    if contract == "Month-to-month":
        recommendations.append({
            "type": "Contract Incentive",
            "action": "Offer a 15% discount on a 1-year annual contract commitment to stabilize customer tenure."
        })

    payment_method = str(input_data.get("PaymentMethod"))
    if payment_method == "Electronic check":
        recommendations.append({
            "type": "Payment Convenience",
            "action": "Propose enrolling in automatic Credit Card or Bank Transfer payments with a $5 monthly bill credit."
        })

    tech_support = str(input_data.get("TechSupport"))
    if tech_support == "No" and str(input_data.get("InternetService")) != "No":
        recommendations.append({
            "type": "Service Protection",
            "action": "Offer a 3-month free trial of Premium Tech Support to assist with setup and connection stability."
        })

    security = str(input_data.get("OnlineSecurity"))
    if security == "No" and str(input_data.get("InternetService")) != "No":
        recommendations.append({
            "type": "Security Add-on",
            "action": "Provide an Online Security bundle option to enhance service value and account protection."
        })

    monthly_charges = float(input_data.get("MonthlyCharges", 0))
    if monthly_charges > 75:
        recommendations.append({
            "type": "Plan Optimization",
            "action": "Perform an account bill review to remove unused features or bundle streaming packages for better value."
        })

    return recommendations[:4]  # Return top 4 distinct recommendations


def generate_customer_profile(input_data, model):
    """
    Main profiler function. Converts single customer input dictionary or DataFrame
    into a comprehensive analysis profile containing prediction, risk level,
    churn drivers, customer persona, and retention recommendations.
    """
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
        dict_data = input_data
    elif isinstance(input_data, pd.DataFrame):
        input_df = input_data
        dict_data = input_data.iloc[0].to_dict()
    else:
        raise ValueError("input_data must be a dictionary or pandas DataFrame")

    # 1. Churn Prediction & Probability
    churn_pred = int(model.predict(input_df)[0])
    churn_proba = float(model.predict_proba(input_df)[0][1] * 100)

    # 2. Risk Level Thresholding
    if churn_proba >= 70:
        risk_level = "High Risk"
    elif churn_proba >= 40:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    churn_result_text = "Customer is likely to churn" if churn_pred == 1 else "Customer is unlikely to churn"

    # 3. Model Churn Drivers (Higher Risk & Lower Risk Signals)
    higher_risk_drivers, lower_risk_signals = calculate_churn_drivers(input_df, model)

    # 4. Customer Persona Assignment
    persona = assign_customer_persona(dict_data, churn_proba)

    # 5. Retention Recommendations
    recommendations = generate_retention_recommendations(
        dict_data, churn_proba, higher_risk_drivers, persona
    )

    return {
        "prediction": churn_result_text,
        "churn_prediction": churn_pred,
        "churn_probability": round(churn_proba, 2),
        "risk_level": risk_level,
        "persona": persona,
        "higher_risk_drivers": higher_risk_drivers,
        "lower_risk_signals": lower_risk_signals,
        "recommendations": recommendations
    }
