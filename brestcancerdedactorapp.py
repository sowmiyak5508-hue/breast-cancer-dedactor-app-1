import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load Dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Streamlit App
st.set_page_config(page_title="Breast Cancer Detection", layout="wide")
st.title("🎗 Breast Cancer Detection App")

# User Input for Prediction
st.subheader("Enter Tumor Features for Prediction")
user_input = []
features_to_use = X.columns[:5]  # Use first 5 features
for feature in features_to_use:
    value = st.number_input(f"{feature}", min_value=0.0, max_value=50.0, value=0.0)
    user_input.append(value)

if st.button("Predict"):
    # Pad remaining features with mean values
    remaining = X.mean()[5:].tolist()
    full_input = user_input + remaining
    prediction = model.predict([full_input])
    outcome = "Benign" if prediction[0] == 1 else "Malignant"
    st.subheader(f"Prediction: *{outcome}*")

    # Interactive Bar Graph with Plotly
    color = 'green' if outcome == "Benign" else 'red'

    fig = go.Figure(data=[go.Bar(
        x=features_to_use,
        y=user_input,
        text=[f'{v:.2f}' for v in user_input],
        textposition='auto',
        marker_color=color
    )])

    fig.update_layout(
        title=f"Patient Features - Prediction: {outcome}",
        xaxis_title="Features",
        yaxis_title="Values",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)