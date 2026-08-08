import os
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# 1. Page Configuration (Browser Tab Title)
st.set_page_config(page_title="Placement Predictor", page_icon="🎓")

# 2. Title & Header
st.title("🎓 Student Company Placement Predictor")
st.write("Enter student details below to predict the target company.")

# 3. Load the Dataset Safely
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, "students.csv")

try:
    data = pd.read_csv(csv_path)
except FileNotFoundError:
    st.error(f"Error: `students.csv` not found in the directory:\n{csv_path}")
    st.stop()

# 4. Train Model
skill_encoder = LabelEncoder()
data["Coding_Skills_Encoded"] = skill_encoder.fit_transform(data["Coding_Skills"])

X = data[["Percentage", "Coding_Skills_Encoded", "Backlogs", "Internships"]]
y = data["Company"]

model = DecisionTreeClassifier()
model.fit(X, y)

# 5. User Input Controls on the Web UI
st.subheader("📌 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    percentage = st.slider("Diploma Percentage", min_value=50.0, max_value=100.0, value=75.0, step=0.5)
    coding_skill = st.selectbox("Coding Skill Level", options=["Basic", "Intermediate", "Advanced"])

with col2:
    backlogs = st.number_input("Active Backlogs", min_value=0, max_value=10, value=0)
    internships = st.number_input("Internships Completed", min_value=0, max_value=10, value=1)

# Map coding skill selection to numerical values expected by model
skill_map = {"Basic": 0, "Intermediate": 1, "Advanced": 2}
skill_encoded = skill_map[coding_skill]

# 6. Prediction Button & Web Output
st.markdown("---")
if st.button("🚀 Predict Target Company", use_container_width=True):
    user_data = [[percentage, skill_encoded, backlogs, internships]]
    prediction = model.predict(user_data)
    
    st.balloons()  # Adds a fun celebration effect!
    st.success(f"🎯 **Predicted Company:** {prediction[0]}")