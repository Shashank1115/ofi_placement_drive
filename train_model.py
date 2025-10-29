"""
train_model.py
---------------
This script builds a Predictive Delivery Delay Model for NexGen Logistics.
It merges multiple CSV datasets, engineers features, trains an XGBoost model,
evaluates it, and saves a full pipeline for later use in Streamlit.
"""

# ==============================
# 📦 Import Libraries
# ==============================
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import joblib
import matplotlib.pyplot as plt

# ==============================
# 📂 Define Data Paths
# ==============================
DATA_DIR = "data"
files = {
    "orders": os.path.join(DATA_DIR, "orders.csv"),
    "delivery": os.path.join(DATA_DIR, "delivery_performance.csv"),
    "routes": os.path.join(DATA_DIR, "routes_distance.csv"),
    "fleet": os.path.join(DATA_DIR, "vehicle_fleet.csv"),
    "warehouse": os.path.join(DATA_DIR, "warehouse_inventory.csv"),
    "feedback": os.path.join(DATA_DIR, "customer_feedback.csv"),
    "costs": os.path.join(DATA_DIR, "cost_breakdown.csv"),
}

# ==============================
# 🧾 Step 1 — Load CSV Files
# ==============================
dfs = {}
for name, path in files.items():
    try:
        dfs[name] = pd.read_csv(path)
        print(f"✅ Loaded {name}: {dfs[name].shape}")
    except Exception as e:
        print(f"⚠️ Failed to load {name}: {e}")
        dfs[name] = pd.DataFrame()

# ==============================
# 🔗 Step 2 — Merge Datasets on Order_ID
# ==============================
base = dfs["orders"].copy()
for attach in ["delivery", "routes", "costs"]:
    temp = dfs[attach]
    if temp.empty:
        print(f"[INFO] {attach} is empty; skipping merge.")
        continue
    if "Order_ID" in temp.columns and "Order_ID" in base.columns:
        base = base.merge(temp, on="Order_ID", how="left", suffixes=("", f"_{attach}"))
        print(f"[MERGE] Merged {attach} on Order_ID — New shape: {base.shape}")

# Merge with fleet if possible
if "Vehicle_ID" in base.columns and "Vehicle_ID" in dfs["fleet"].columns:
    base = base.merge(dfs["fleet"], on="Vehicle_ID", how="left")
    print("[MERGE] Added vehicle_fleet info.")
elif "Vehicle_Type" in base.columns and "Vehicle_Type" in dfs["fleet"].columns:
    base = base.merge(dfs["fleet"], on="Vehicle_Type", how="left")
    print("[MERGE] Added fleet via Vehicle_Type.")
else:
    print("[INFO] Skipping fleet merge — No vehicle key found.")

print(f"\n✅ Final merged shape: {base.shape}")

# ==============================
# 🧮 Step 3 — Create Target Label (delayed)
# ==============================
df = base.copy()
if "Promised_Delivery_Days" in df.columns and "Actual_Delivery_Days" in df.columns:
    df["Promised_Delivery_Days"] = pd.to_numeric(df["Promised_Delivery_Days"], errors="coerce")
    df["Actual_Delivery_Days"] = pd.to_numeric(df["Actual_Delivery_Days"], errors="coerce")
    df["delay_days"] = df["Actual_Delivery_Days"] - df["Promised_Delivery_Days"]
    df["delayed"] = (df["delay_days"] > 0).astype(int)
    print("✅ Created 'delayed' label using Promised vs Actual Delivery Days.")
else:
    df["delayed"] = 0
    print("⚠️ No clear delivery delay columns — set all delayed=0 temporarily.")

print("\nLabel distribution:")
print(df["delayed"].value_counts())

# ==============================
# 🧱 Step 4 — Feature Engineering
# ==============================
# Numeric
df["distance_km"] = pd.to_numeric(df.get("Distance_KM", np.nan), errors="coerce")
df["fuel_consumption_l"] = pd.to_numeric(df.get("Fuel_Consumption_L", np.nan), errors="coerce")

# Priority mapping
if "Priority" in df.columns:
    df["priority_level"] = df["Priority"].map({"Express": 3, "Standard": 2, "Economy": 1}).fillna(1)
else:
    df["priority_level"] = 1

# Date features
if "Order_Date" in df.columns:
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    df["order_hour"] = df["Order_Date"].dt.hour.fillna(12).astype(int)
    df["order_weekday"] = df["Order_Date"].dt.weekday.fillna(2).astype(int)

# Fill numeric NaNs
for col in ["distance_km", "fuel_consumption_l", "priority_level"]:
    df[col] = df[col].fillna(df[col].median())

# ==============================
# 🧩 Step 5 — Select Features
# ==============================
target = "delayed"
numeric_features = ["distance_km", "fuel_consumption_l", "priority_level", "order_hour", "order_weekday"]
categorical_features = ["Customer_Segment", "Origin", "Destination", "Carrier", "Product_Category"]

# Filter existing columns
numeric_features = [c for c in numeric_features if c in df.columns]
categorical_features = [c for c in categorical_features if c in df.columns]

data_model = df[numeric_features + categorical_features + [target]].dropna(subset=[target])
print(f"\n✅ Data ready for model — Shape: {data_model.shape}")

# ==============================
# 🤖 Step 6 — Train/Test Split + Model
# ==============================
X = data_model.drop(columns=[target])
y = data_model[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),

    ]
)

# Model
model = XGBClassifier(
    n_estimators=150,
    eval_metric="logloss",
    random_state=42,
    use_label_encoder=False,
)

# Combine into pipeline
pipeline = Pipeline(steps=[("pre", preprocessor), ("clf", model)])

print("\n🚀 Training XGBoost model...")
pipeline.fit(X_train, y_train)

# ==============================
# 📊 Step 7 — Evaluate Model
# ==============================
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

print("\n📈 Classification Report:")
print(classification_report(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_proba))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ==============================
# 💾 Step 8 — Save Trained Model
# ==============================
os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/delay_pipeline.joblib")
print("\n✅ Saved trained pipeline to models/delay_pipeline.joblib")

# ==============================
# 📊 Step 9 — EDA Plots
# ==============================
plt.figure(figsize=(5, 5))
df["delayed"].value_counts().plot.pie(labels=["On-Time", "Delayed"], autopct="%1.1f%%", colors=["#66b3ff", "#ff9999"])
plt.title("Delivery Performance — On-Time vs Delayed")
plt.show()

if "Carrier" in df.columns:
    carrier_delays = df.groupby("Carrier")["delayed"].mean().sort_values(ascending=False).head(10)
    carrier_delays.plot(kind="bar", color="#ffb347", title="Top Carriers by Delay Rate")
    plt.ylabel("Delay Rate")
    plt.show()

print("\n🏁 Phase 1 Complete — Model trained, evaluated, and saved successfully.")