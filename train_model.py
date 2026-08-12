import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# ==========================================
# 1. LOAD DATASET
# ==========================================
data = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Dataset loaded successfully.")
print("Shape:", data.shape)

# ==========================================
# 2. CLEAN DATA
# ==========================================
# Convert TotalCharges to numeric (handles spaces/blanks)
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"],
    errors="coerce"
)

# Convert target variable: Yes = 1, No = 0
data["Churn"] = data["Churn"].map({
    "Yes": 1,
    "No": 0
})

# ==========================================
# 3. SELECT FEATURES
# ==========================================
features = [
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

X = data[features]
y = data["Churn"]

# ==========================================
# 4. TRAIN / TEST SPLIT
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training set shape:", X_train.shape)
print("Testing set shape:", X_test.shape)

# ==========================================
# 5. DEFINE PREPROCESSING PIPELINE
# ==========================================
numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

categorical_features = [
    "gender",
    "Partner",
    "Dependents",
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
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# ==========================================
# 6. CREATE MODEL PIPELINES
# ==========================================
# Primary Logistic Regression Pipeline (Exact same architecture as original)
churn_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000, random_state=42))
])

# Comparison Benchmark: Random Forest Classifier Pipeline
rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# ==========================================
# 7. TRAIN MODELS
# ==========================================
print("\n--- Training Models ---")
print("Training Logistic Regression Model...")
churn_model.fit(X_train, y_train)

print("Training Random Forest Benchmark Model...")
rf_model.fit(X_train, y_train)

print("Both models trained successfully!")

# ==========================================
# 8. COMPUTE & PRINT DETAILED EVALUATION METRICS
# ==========================================
def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_test, y_proba))
    cm = confusion_matrix(y_test, y_pred).tolist()

    print(f"\n==========================================")
    print(f" Performance Metrics: {model_name}")
    print(f"==========================================")
    print(f" Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f" Precision: {prec:.4f}")
    print(f" Recall   : {rec:.4f}")
    print(f" F1-Score : {f1:.4f}")
    print(f" ROC-AUC  : {roc_auc:.4f}")
    print(f" Confusion Matrix (TN, FP / FN, TP):")
    print(f"  [{cm[0][0]}, {cm[0][1]}]")
    print(f"  [{cm[1][0]}, {cm[1][1]}]")

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": cm,
    }

metrics = {
    "logistic_regression": evaluate_model(
        churn_model, X_test, y_test, "Logistic Regression"
    ),
    "random_forest": evaluate_model(
        rf_model, X_test, y_test, "Random Forest"
    ),
}

with open("models/model_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nSaved model metrics to: models/model_metrics.json")

# ==========================================
# 9. EXTRACT EXPLAINABILITY METADATA
# ==========================================
fitted_preprocessor = churn_model.named_steps["preprocessor"]
cat_encoder = fitted_preprocessor.named_transformers_["cat"].named_steps["encoder"]
encoded_cat_features = cat_encoder.get_feature_names_out(categorical_features).tolist()

all_feature_names = numeric_features + encoded_cat_features

lr_classifier = churn_model.named_steps["classifier"]
lr_coefficients = lr_classifier.coef_[0].tolist()
lr_intercept = float(lr_classifier.intercept_[0])

rf_classifier = rf_model.named_steps["classifier"]
rf_importances = rf_classifier.feature_importances_.tolist()

explainability_metadata = {
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "transformed_feature_names": all_feature_names,
    "logistic_regression": {
        "intercept": lr_intercept,
        "coefficients": dict(zip(all_feature_names, lr_coefficients)),
    },
    "random_forest": {
        "feature_importances": dict(zip(all_feature_names, rf_importances)),
    },
}

with open("models/feature_metadata.json", "w") as f:
    json.dump(explainability_metadata, f, indent=4)

print("Saved feature explainability metadata to: models/feature_metadata.json")

# ==========================================
# 10. SAVE TRAINED MODEL PIPELINES
# ==========================================
joblib.dump(churn_model, "models/churn_model.pkl")
joblib.dump(churn_model, "models/logistic_model.pkl")
joblib.dump(rf_model, "models/random_forest_model.pkl")

print("\nModel artifacts saved successfully:")
print(" - Primary Model: models/churn_model.pkl")
print(" - Logistic Model: models/logistic_model.pkl")
print(" - Benchmark Model: models/random_forest_model.pkl")
