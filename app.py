import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Student Performance Predictor", layout="wide")

st.title("Student Performance & Risk Prediction System")

df = pd.read_csv("student_performance_advanced.csv")

x = df.drop("Pass", axis=1)
y = df["Pass"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

log_model = LogisticRegression(max_iter=1000)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

log_model.fit(x_train, y_train)
rf_model.fit(x_train, y_train)

log_acc = accuracy_score(y_test, log_model.predict(x_test))
rf_acc = accuracy_score(y_test, rf_model.predict(x_test))

st.sidebar.header("Enter Student Details")

study = st.sidebar.slider("Study Hours", 0, 15, 6)
attendance = st.sidebar.slider("Attendance (%)", 40, 100, 70)
prev_score = st.sidebar.slider("Previous Exam Score", 30, 90, 60)
assignments = st.sidebar.slider("Assignments Completed", 0, 10, 6)
internet = st.sidebar.selectbox("Internet Access", [0, 1])

input_data = np.array([[study, attendance, prev_score, assignments, internet]])

prediction = rf_model.predict(input_data)[0]
prob = rf_model.predict_proba(input_data)[0][1]

if prob >= 0.75:
  risk = "🟢 Low Risk"
elif prob >= 0.4:
  risk = "🟡 Medium Risk"
else:
  risk = "🔴 High Risk"

st.subheader("Prediction Result")

col1, col2 = st.columns(2)

with col1:
  if prediction == 1:
    st.success("✅ Student will PASS")
  else:
    st.error("❌ Student may FAIL")
  
  st.write(f"**Pass Probability:** {prob*100:.2f}%")
  st.write(f"**Academic Risk Level:** {risk}")

with col2:
  st.subheader("Model Accuracy Comparison")
  st.write(f"Logistic Regression Accuracy: **{log_acc*100:.2f}%**")
  st.write(f"Random Forest Accuracy: **{rf_acc*100:.2f}%**")

st.subheader("📌 Feature Importance (Random Forest)")

importances = rf_model.feature_importances_
features = x.columns

fig, ax = plt.subplots()
ax.barh(features, importances)
ax.set_xlabel("Importance Score")
ax.set_title("Feature Importance")

st.pyplot(fig)

if st.checkbox("Show Dataset"):
  st.dataframe(df)