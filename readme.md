🚚 Predictive Delivery Optimizer

A Machine Learning–powered dashboard to predict delivery delays and provide actionable insights.

📘 Overview

The Predictive Delivery Optimizer is a data-driven application built to help logistics and supply chain teams identify potential delivery delays before they happen and take corrective actions.

It combines machine learning (XGBoost) for prediction and an interactive Streamlit dashboard for visualization and exploration.

🧠 Problem Statement

“Build a tool that predicts delivery delays before they happen and suggests corrective actions.”

In logistics, timely delivery is critical. Unexpected delays can cause customer dissatisfaction and operational losses.
This tool leverages multiple datasets (orders, routes, warehouse, vehicle, etc.) to predict which deliveries are likely to be delayed and helps businesses make informed decisions such as route optimization, carrier changes, or schedule adjustments.

🧩 Datasets Used
Dataset	Description
orders.csv	Order-level details such as order date, promised days, value, and priority.
delivery_performance.csv	Actual vs promised delivery performance data.
routes_distance.csv	Origin, destination, and distance between delivery points.
vehicle_fleet.csv	Details of available vehicles and capacities.
warehouse_inventory.csv	Warehouse stock and location details.
customer_feedback.csv	Customer ratings and feedback related to delivery performance.
cost_breakdown.csv	Transportation and operational cost details.
🧮 Model Development
1. Data Preparation

Merged all datasets using Order_ID as a key.

Cleaned and standardized columns.

Engineered new features such as:

distance_km, priority_level, fuel_consumption_l, order_weekday, etc.

Created target label delayed → 1 if Actual Delivery > Promised Delivery.

2. Model Used

Algorithm: XGBoost Classifier

Pipeline: Preprocessing (scaling + one-hot encoding) + XGBoost

Split: 80% train / 20% test

3. Performance Metrics
Metric	Value	Interpretation
Accuracy	65 %	Baseline performance
Precision (Delayed)	50 %	Half of predicted delays were real
Recall (Delayed)	57 %	Model caught 57% of actual delays
ROC-AUC	0.76	Strong discriminative ability

The model already learns meaningful relationships (distance, route, carrier, and priority) and can be improved with more data or tuning.

📊 Visualization Dashboard

An interactive Streamlit dashboard was built to visualize key insights and make predictions on new data.

Available Pages
🏠 1. Dashboard

Provides 4 interactive charts with clear labeling and explanations:

Visualization	Description
🥧 Pie Chart	Percentage of On-time vs Delayed deliveries
📊 Bar Chart	Average delay rate by carrier
🗺️ Heatmap	Route-based delay trends (Origin → Destination)
📈 Line Chart	Average delay rate by weekday

Each chart includes hover interactivity, tooltips, and captions explaining what the viewer is seeing.

🔍 2. Delay Predictor

Allows users to input order details (distance, carrier, priority, etc.) and predict whether a new delivery will be delayed or on time.

Outputs predicted delay probability

Color-coded risk interpretation:

🟩 Low Risk (On-Time)

🟧 Moderate Risk

🟥 High Risk (Likely Delayed)

💡 3. Model Insights

Displays top features that most influence delivery delays (from the trained model’s importance values).

⚙️ Tech Stack
Layer	Technology
Frontend / Dashboard	Streamlit, Plotly Express
Backend / Model	Python, scikit-learn, XGBoost
Data Handling	pandas, numpy
Visualization	Plotly (interactive charts)
Storage	CSV files for datasets, Joblib for model persistence
🧭 Project Structure
📦 Predictive-Delivery-Optimizer
│
├── data/
│   ├── orders.csv
│   ├── delivery_performance.csv
│   ├── routes_distance.csv
│   ├── vehicle_fleet.csv
│   ├── warehouse_inventory.csv
│   ├── customer_feedback.csv
│   └── cost_breakdown.csv
│
├── models/
│   └── delay_pipeline.joblib
│
├── train_model.py
├── app.py
├── requirements.txt
└── README.md

▶️ How to Run the Project
1️⃣ Clone the Repository
git clone https://github.com/<your-username>/predictive-delivery-optimizer.git
cd predictive-delivery-optimizer

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate    # (Windows)

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Train the Model (Optional)

If you haven’t already saved the model:

python train_model.py

5️⃣ Launch the Dashboard
streamlit run app.py


The dashboard will open in your browser (usually at http://localhost:8501
).

📈 Possible Improvements
Feature Engineering

Add weather, traffic, and seasonal factors.

Include driver and vehicle performance data.

Model Tuning

Optimize hyperparameters via GridSearchCV or Optuna.

Handle class imbalance with SMOTE or scale_pos_weight.

Explainability

Add SHAP plots for per-prediction reasoning.

Deployment

Host on Streamlit Cloud or Render.

Integrate with APIs for live delivery tracking.

🧑‍💻 Author

Shashank
📧 shashank@gmail.com

💼 Aspiring Data Engineer / Full Stack Developer
🌐 LinkedIn Profile  https://www.linkedin.com/in/shashank-pandey-48149a249/

📜 License

This project is developed as part of a data science case study.
You may freely use and modify it for academic and learning purposes.