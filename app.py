"""
app.py
------
Streamlit web app for NexGen Predictive Delivery Optimizer
(Clean version without SHAP explainability)
"""

# ==============================
# 📦 Imports
# ==============================
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os
from xgboost import XGBClassifier

# ==============================
# ⚙️ Streamlit Config
# ==============================
st.set_page_config(page_title="Predictive Delivery Optimizer", layout="wide")
DATA_DIR = "data"
MODEL_PATH = "models/delay_pipeline.joblib"

# ==============================
# 🔁 Utility Functions
# ==============================
@st.cache_data
def load_data():
    try:
        df_orders = pd.read_csv(os.path.join(DATA_DIR, "orders.csv"))
        df_delivery = pd.read_csv(os.path.join(DATA_DIR, "delivery_performance.csv"))
        df_routes = pd.read_csv(os.path.join(DATA_DIR, "routes_distance.csv"))
        df = df_orders.merge(df_delivery, on="Order_ID", how="left")
        df = df.merge(df_routes, on="Order_ID", how="left")
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    else:
        st.error("❌ Trained model not found! Run train_model.py first.")
        return None

# ==============================
# 📊 Dashboard Section
# ==============================
def show_summary_metrics(df):
    if df.empty:
        st.warning("No data available to show metrics.")
        return
    col1, col2, col3, col4 = st.columns(4)
    if "Promised_Delivery_Days" in df.columns and "Actual_Delivery_Days" in df.columns:
        df["delay_days"] = df["Actual_Delivery_Days"] - df["Promised_Delivery_Days"]
        delayed_pct = round((df["delay_days"] > 0).mean() * 100, 1)
        col1.metric("Delayed Deliveries", f"{delayed_pct} %")
    else:
        col1.metric("Delayed Deliveries", "N/A")

    if "Order_Value_INR" in df.columns:
        col2.metric("Avg Order Value", f"₹{df['Order_Value_INR'].mean():,.0f}")
    else:
        col2.metric("Avg Order Value", "—")

    if "Distance_KM" in df.columns:
        col3.metric("Avg Distance (KM)", f"{df['Distance_KM'].mean():.1f}")
    else:
        col3.metric("Avg Distance (KM)", "—")

    if "Carrier" in df.columns:
        top_carrier = df["Carrier"].value_counts().idxmax()
        col4.metric("Top Carrier", top_carrier)
    else:
        col4.metric("Top Carrier", "—")

def show_dashboard(df):
    st.header("📊 Delivery Performance Dashboard")
    show_summary_metrics(df)

    # --- Ensure data is valid ---
    if df.empty:
        st.warning("No data available to visualize.")
        return

    # ========== 1️⃣ On-Time vs Delayed Pie Chart ==========
    st.subheader("🚚 Overall Delivery Performance")
    if "Promised_Delivery_Days" in df.columns and "Actual_Delivery_Days" in df.columns:
        df["delayed"] = (df["Actual_Delivery_Days"] > df["Promised_Delivery_Days"]).astype(int)
        counts = df["delayed"].value_counts().rename({0: "On-Time", 1: "Delayed"})
        fig1 = px.pie(
            names=counts.index,
            values=counts.values,
            color=counts.index,
            color_discrete_map={"On-Time": "#00cc96", "Delayed": "#EF553B"},
            title="Percentage of On-Time vs Delayed Deliveries"
        )
        fig1.update_traces(textinfo='percent+label')
        st.plotly_chart(fig1, use_container_width=True)
        st.caption("This chart shows the percentage of deliveries that were completed on time versus those that were delayed.")

    # ========== 2️⃣ Delay Rate by Carrier ==========
    if "Carrier" in df.columns:
        st.subheader("🚛 Carrier-Wise Delay Performance")
        df["delay_flag"] = (df["Actual_Delivery_Days"] > df["Promised_Delivery_Days"]).astype(int)
        carrier_perf = df.groupby("Carrier")["delay_flag"].mean().reset_index().sort_values("delay_flag", ascending=False)
        fig2 = px.bar(
            carrier_perf,
            x="Carrier",
            y="delay_flag",
            title="Average Delay Rate by Carrier",
            color="delay_flag",
            color_continuous_scale="RdYlGn_r",
            labels={"delay_flag": "Delay Rate (0-1)", "Carrier": "Carrier Name"}
        )
        fig2.update_layout(yaxis_tickformat=".0%", xaxis_title="Carrier", yaxis_title="Delay Rate")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("This bar chart shows which carriers tend to have higher delay rates. A redder bar indicates poorer performance.")

        # ========== 3️⃣ NEW: Route Heatmap — Delay Rate by Origin → Destination ==========
    # This heatmap shows which origin→destination pairs have higher average delay rates.
    st.subheader("🗺️ Route Heatmap — Delay Rate by Origin → Destination")

    # Need these columns to build the matrix
    if {"Origin", "Destination", "Actual_Delivery_Days", "Promised_Delivery_Days"}.issubset(df.columns):
        # Create a binary delay flag
        df["delay_flag"] = (df["Actual_Delivery_Days"] > df["Promised_Delivery_Days"]).astype(int)

        # Limit to top N origins and destinations by number of orders to keep matrix legible
        TOP_N = 12
        top_origins = df["Origin"].value_counts().nlargest(TOP_N).index.tolist()
        top_destinations = df["Destination"].value_counts().nlargest(TOP_N).index.tolist()

        # Filter to rows where both origin and dest are in top lists
        df_sub = df[df["Origin"].isin(top_origins) & df["Destination"].isin(top_destinations)].copy()

        if df_sub.empty:
            st.info("Not enough route data (Origin/Destination) to build heatmap for top routes.")
        else:
            # Compute delay rate and counts for each Origin->Destination pair
            delay_rate = df_sub.groupby(["Origin", "Destination"])["delay_flag"].mean().unstack(fill_value=np.nan)
            counts = df_sub.groupby(["Origin", "Destination"]).size().unstack(fill_value=0)

            # Reindex to ensure consistent ordering of axes (origins on y, destinations on x)
            delay_rate = delay_rate.reindex(index=top_origins, columns=top_destinations)
            counts = counts.reindex(index=top_origins, columns=top_destinations).fillna(0).astype(int)

            # Convert to matrix for plotting; keep NaN where count is zero for visual clarity
            delay_matrix = delay_rate.copy()
            delay_matrix[counts == 0] = np.nan

            # Plot using Plotly's imshow for a clean heatmap
            fig3 = px.imshow(
                delay_matrix,
                aspect="auto",
                color_continuous_scale="RdYlGn_r",
                labels={"x": "Destination", "y": "Origin", "color": "Delay Rate"},
                title=f"Average Delay Rate by Route (Top {min(TOP_N, len(top_origins))} Origins × Top {min(TOP_N, len(top_destinations))} Destinations)"
            )

            # Format colorbar and hovertemplate to show percent + sample size
            fig3.update_traces(
                hovertemplate="<b>Origin</b>: %{y}<br><b>Destination</b>: %{x}<br><b>Delay rate</b>: %{z:.0%}<extra></extra>"
            )
            # Add sample counts as annotations in hover by reconstructing the hover data
            # (Plotly imshow hover doesn't accept custom arrays easily - we'll craft hover text manually)
            hover_text = []
            for ori in delay_matrix.index:
                row_text = []
                for dst in delay_matrix.columns:
                    rate = delay_matrix.loc[ori, dst]
                    cnt = counts.loc[ori, dst]
                    if np.isnan(rate):
                        row_text.append(f"Origin: {ori}<br>Destination: {dst}<br>No data")
                    else:
                        row_text.append(f"Origin: {ori}<br>Destination: {dst}<br>Delay rate: {rate:.0%}<br>Samples: {cnt}")
                hover_text.append(row_text)

            fig3.data[0].hovertemplate = None
            fig3.data[0].hoverinfo = "text"
            fig3.data[0].text = hover_text

            # Tidy axis labels and ticks
            fig3.update_xaxes(tickangle=45, title_text="Destination City")
            fig3.update_yaxes(title_text="Origin City", autorange="reversed")

            # Format colorbar as percentages
            fig3.update_coloraxes(colorbar_tickformat=".0%")

            st.plotly_chart(fig3, use_container_width=True)
            st.caption(
                "Heatmap showing average delay rates for origin→destination pairs. "
                "Cells with no samples are blank. Hover to see exact delay rate and sample count."
            )
    else:
        st.info("Route heatmap requires 'Origin', 'Destination', 'Actual_Delivery_Days', and 'Promised_Delivery_Days' columns in the dataset.")

    # ========== 4️⃣ NEW: Delay Trend by Weekday (Line Chart) ==========
    if "Order_Date" in df.columns:
        st.subheader("📅 Delay Trends by Day of the Week")
        # Convert order date if not already datetime
        df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
        df["Weekday"] = df["Order_Date"].dt.day_name()
        df["delay_flag"] = (df["Actual_Delivery_Days"] > df["Promised_Delivery_Days"]).astype(int)

        weekday_delay = df.groupby("Weekday")["delay_flag"].mean().reindex([
            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
        ])
        fig4 = px.line(
            x=weekday_delay.index,
            y=weekday_delay.values,
            markers=True,
            title="Average Delay Rate by Day of Week",
            labels={"x": "Day of the Week", "y": "Average Delay Rate"},
        )
        fig4.update_traces(line_color="#EF553B", marker_color="#EF553B")
        fig4.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig4, use_container_width=True)
        st.caption("This line chart shows which weekdays typically experience more delays. Peaks indicate higher average delay rates.")

# ==============================
# 🔍 Delay Predictor
# ==============================
def show_predictor(model, df):
    st.header("🔍 Predict Delivery Delay for a New Order")

    # Extract dropdown values dynamically
    carriers = sorted(df["Carrier"].dropna().unique().tolist()) if "Carrier" in df.columns else []
    origins = sorted(df["Origin"].dropna().unique().tolist()) if "Origin" in df.columns else []
    destinations = sorted(df["Destination"].dropna().unique().tolist()) if "Destination" in df.columns else []
    priorities = sorted(df["Priority"].dropna().unique().tolist()) if "Priority" in df.columns else ["Express", "Standard", "Economy"]
    product_categories = sorted(df["Product_Category"].dropna().unique().tolist()) if "Product_Category" in df.columns else ["General"]
    vehicle_types = sorted(df["Vehicle_Type"].dropna().unique().tolist()) if "Vehicle_Type" in df.columns else ["Truck", "Van", "Bike"]

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        distance = col1.number_input("Distance (KM)", min_value=0.0, value=300.0)
        fuel = col2.number_input("Fuel Consumption (L)", min_value=0.0, value=40.0)
        priority = col3.selectbox("Priority", priorities)

        col4, col5, col6 = st.columns(3)
        carrier = col4.selectbox("Carrier", carriers if carriers else ["CarrierA"])
        origin = col5.selectbox("Origin City", origins if origins else ["Mumbai"])
        destination = col6.selectbox("Destination City", destinations if destinations else ["Delhi"])

        col7, col8 = st.columns(2)
        product_category = col7.selectbox("Product Category", product_categories)
        vehicle_type = col8.selectbox("Vehicle Type", vehicle_types)

        submitted = st.form_submit_button("Predict Delay")

    if submitted:
        if model is None:
            st.error("Model not loaded.")
            return

        priority_level = {"Express": 3, "Standard": 2, "Economy": 1}.get(priority, 2)
        order_hour, order_weekday = 12, 2

        df_pred = pd.DataFrame([{
            "distance_km": distance,
            "fuel_consumption_l": fuel,
            "priority_level": priority_level,
            "order_hour": order_hour,
            "order_weekday": order_weekday,
            "Customer_Segment": "Retail",
            "Origin": origin,
            "Destination": destination,
            "Carrier": carrier,
            "Product_Category": product_category,
            "Vehicle_Type": vehicle_type
        }])

        prob = model.predict_proba(df_pred)[:, 1][0]
        label = "Delayed" if prob > 0.5 else "On-Time"

        st.subheader("Prediction Result")
        st.metric("Predicted Delay Probability", f"{prob * 100:.1f}%")
        if prob > 0.6:
            st.error(f"🟥 High Risk: Delivery likely delayed ({label})")
        elif prob > 0.3:
            st.warning(f"🟧 Moderate Risk: Monitor closely ({label})")
        else:
            st.success(f"🟩 Low Risk: Delivery likely on-time ({label})")

        st.markdown(
            """
            <div style="background-color:#010a0f;padding:15px;border-radius:10px;">
            💬 <b>Explanation:</b> This prediction is based on the trained model’s understanding of distance, route, carrier, and priority factors.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==============================
# 💡 Global Model Insights
# ==============================
def show_model_insights(model):
    st.header("💡 Model Insights — Global Drivers of Delay")

    try:
        preprocessor = model.named_steps["pre"]
        numeric_features = preprocessor.transformers_[0][2]
        encoder = preprocessor.transformers_[1][1]
        cat_features = preprocessor.transformers_[1][2]
        encoded_cat_features = encoder.get_feature_names_out(cat_features)
        all_features = np.concatenate([numeric_features, encoded_cat_features])

        booster = model.named_steps["clf"].get_booster()
        importance = booster.get_score(importance_type="gain")

        mapped_importance = []
        for k, v in importance.items():
            try:
                idx = int(k.replace("f", ""))
                name = all_features[idx]
            except:
                name = k
            mapped_importance.append((name, v))

        imp_df = pd.DataFrame(mapped_importance, columns=["Feature", "Importance"]).sort_values("Importance", ascending=False)
        fig = px.bar(imp_df.head(10), x="Importance", y="Feature", orientation="h", color="Importance", color_continuous_scale="tealgrn")
        st.plotly_chart(fig, use_container_width=True)

        top_feats = imp_df.head(2)["Feature"].tolist()
        if len(top_feats) >= 2:
            key_factors = f"{top_feats[0].replace('_', ' ').title()} and {top_feats[1].replace('_', ' ').title()}"
        else:
            key_factors = top_feats[0].replace("_", " ").title()

        st.markdown(
            f"""
            <div style="background-color:#010a0f;padding:15px;border-radius:10px;">
            💬 <b>Insight:</b> Across all deliveries, <b>{key_factors}</b> were the most influential features affecting delay predictions.
            </div>
            """,
            unsafe_allow_html=True,
        )

    except Exception as e:
        st.error(f"Error showing global model insights: {e}")

# ==============================
# 🧭 App Layout
# ==============================
tabs = st.tabs(["📊 Dashboard", "🔍 Delay Predictor", "💡 Model Insights"])
model = load_model()
df = load_data()

with tabs[0]:
    show_dashboard(df)

with tabs[1]:
    show_predictor(model, df)

with tabs[2]:
    show_model_insights(model)