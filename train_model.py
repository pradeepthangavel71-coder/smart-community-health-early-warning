# ==================================================
# AI EARLY WARNING SYSTEM – MODEL TRAINING PIPELINE
# File: train_model.py
# Purpose: Backend ML training + evaluation + forecasting
# ==================================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report

# ==================================================
# CONFIG
# ==================================================
DATA_PATH = "coimbatore_water_disease.csv"
MANUAL_SURVEY_PATH = "manual_survey_data.csv"   # optional
MODEL_PATH = "final_rf_model.pkl"

RANDOM_STATE = 42

# ==================================================
# LOAD DATA
# ==================================================
df = pd.read_csv(DATA_PATH)

df = df.rename(columns={
    "Rainfall (mm per year)": "rainfall",
    "Temperature (Â°C)": "temperature",
    "pH Level": "ph",
    "Turbidity (NTU)": "turbidity",
    "Diarrheal Cases per 100,000 people": "diarrheal_cases",
    "Cholera Cases per 100,000 people": "cholera_cases",
    "Typhoid Cases per 100,000 people": "typhoid_cases"
})

FEATURES = [
    "rainfall",
    "temperature",
    "ph",
    "turbidity",
    "diarrheal_cases",
    "cholera_cases",
    "typhoid_cases"
]

TARGET = "outbreak"

# ==================================================
# OPTIONAL: MERGE MANUAL SURVEY DATA (🔥 ELITE FEATURE)
# ==================================================
try:
    manual_df = pd.read_csv(MANUAL_SURVEY_PATH)
    manual_df = manual_df[FEATURES + [TARGET]]
    df = pd.concat([df, manual_df], ignore_index=True)
    print("✅ Manual survey data merged successfully")
except FileNotFoundError:
    print("ℹ️ No manual survey data found – continuing with base dataset")

# ==================================================
# FEATURES & TARGET
# ==================================================
X = df[FEATURES]
y = df[TARGET]

# ==================================================
# TRAIN–TEST SPLIT (STRATIFIED)
# ==================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# ==================================================
# HYPERPARAMETER TUNING – RANDOM FOREST
# ==================================================
param_grid = {
    "n_estimators": [150, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

rf_base = RandomForestClassifier(random_state=RANDOM_STATE)

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
final_model = grid_search.best_estimator_

print("\n🏆 Best RandomForest Parameters:")
print(grid_search.best_params_)

# ==================================================
# MODEL COMPARISON (🔥 JUDGES LOVE THIS)
# ==================================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest (Tuned)": final_model
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    results.append({
        "Model": name,
        "Accuracy": round(acc, 4)
    })

comparison_df = pd.DataFrame(results)

print("\n📊 MODEL COMPARISON")
print(comparison_df)

# ==================================================
# FINAL MODEL EVALUATION
# ==================================================
y_pred = final_model.predict(X_test)

print("\n🎯 Final Model Accuracy:",
      round(accuracy_score(y_test, y_pred), 4))

print("\n📄 Classification Report")
print(classification_report(y_test, y_pred))

# ==================================================
# RISK SCORE & SEVERITY INDEX
# ==================================================
probs = final_model.predict_proba(X)
df["Risk_Score"] = probs.max(axis=1) * 100

df["Severity_Index"] = df["Risk_Score"] * (
    df["diarrheal_cases"] +
    df["cholera_cases"] +
    df["typhoid_cases"]
)

# ==================================================
# PRIORITY SCORE (ADVANCED DECISION METRIC)
# ==================================================
scaler = MinMaxScaler()
df[["Risk_Norm", "Severity_Norm"]] = scaler.fit_transform(
    df[["Risk_Score", "Severity_Index"]]
)

df["Priority_Score"] = (
    df["Risk_Norm"] + df["Severity_Norm"]
) / 2

print("\n🔥 Top 5 Critical Wards (Priority Score)")
print(
    df[["District", "Ward_Name", "Risk_Score",
        "Severity_Index", "Priority_Score"]]
    .sort_values(by="Priority_Score", ascending=False)
    .head(5)
)

# ==================================================
# FEATURE IMPORTANCE (EXPLAINABLE AI)
# ==================================================
importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": final_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\n🧠 Feature Importance")
print(importance_df)

# ==================================================
# 7‑DAY FORECAST SIMULATION
# ==================================================
print("\n📅 7‑Day Outbreak Forecast Simulation")

base_sample = X.iloc[0].values
future_data = []

for day in range(1, 8):
    temp = base_sample.copy()
    temp[0] += day * 50      # rainfall trend
    temp[3] += day * 0.2     # turbidity trend
    future_data.append(temp)

future_df = pd.DataFrame(future_data, columns=FEATURES)

future_preds = final_model.predict(future_df)
future_probs = final_model.predict_proba(future_df)

future_df["Predicted_Risk"] = future_preds
future_df["Risk_Score"] = future_probs.max(axis=1) * 100

print(future_df[["Predicted_Risk", "Risk_Score"]])

# ==================================================
# EARLY WARNING LOGIC
# ==================================================
high_streak = 0
for r in future_preds:
    if r == 2:
        high_streak += 1
    else:
        high_streak = 0

    if high_streak >= 3:
        print("\n🚨 EARLY WARNING: High outbreak risk expected within 7 days")
        break
        # ==================================================
# 🚨 EARLY WARNING WHATSAPP ALERT (READ‑ONLY)
# ==================================================
high_priority = df[df["Priority_Score"] > 0.8]

if len(high_priority) > 0:
    msg = "🚨 *EARLY WARNING – COIMBATORE*\n\n"
    msg += f"Critical Wards Detected: {len(high_priority)}\n\n"

    for _, r in high_priority.head(5).iterrows():
        msg += (
            f"🏘 Ward: {r['Ward_Name']}\n"
            f"⚠️ Risk Score: {round(r['Risk_Score'],1)}\n"
            f"🔥 Priority: {round(r['Priority_Score'],2)}\n"
            f"🛠 Action: {r['Recommended_Action']}\n\n"
        )

    send_whatsapp_alert(msg)

# ==================================================
# SAVE FINAL MODEL
# ==================================================
joblib.dump(final_model, MODEL_PATH)
print(f"\n💾 Final model saved as: {MODEL_PATH}")
# ==================================================
# 📲 WHATSAPP ALERT MODULE (APPEND ONLY – SAFE)
# ==================================================
from twilio.rest import Client

# ---------- CONFIG ----------
TWILIO_SID = "ACb48b05ead5f742668c6eaea1e59404d6"
TWILIO_TOKEN = "88be3ae9cb92d5dd5a61b0c631c853bbIO_AUTH_TOKEN"

FROM_WHATSAPP = "whatsapp:+14155238886"   # Twilio sandbox
TO_WHATSAPP = "whatsapp:+916380761250"    # your number

def send_whatsapp_alert(message):
    try:
        client = Client(TWILIO_SID, TWILIO_TOKEN)
        client.messages.create(
            body=message,
            from_=FROM_WHATSAPP,
            to=TO_WHATSAPP
        )
        print("✅ WhatsApp alert sent")
    except Exception as e:
        print("⚠️ WhatsApp alert failed:", e)
