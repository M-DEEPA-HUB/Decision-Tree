import streamlit as st
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Title
st.title("💻 Laptop Purchase Prediction (Decision Tree)")

# Load dataset
df = pd.read_csv("laptop_data.csv")

# Encode categorical data
le = LabelEncoder()

df_encoded = df.copy()

for col in df_encoded.columns:
    df_encoded[col] = le.fit_transform(df_encoded[col])

# Features and target
X = df_encoded.drop("Buys_Laptop", axis=1)
y = df_encoded["Buys_Laptop"]

# Train model
model = DecisionTreeClassifier()
model.fit(X, y)

# User Inputs
st.header("Enter Customer Details")

age = st.number_input("Age", value=30)

income = st.selectbox("Income", ["Low", "Medium", "High"])
student = st.selectbox("Student", ["No", "Yes"])
credit = st.selectbox("Credit Score", ["Fair", "Excellent"])

# Convert input manually
income_map = {"Low": 0, "Medium": 1, "High": 2}
student_map = {"No": 0, "Yes": 1}
credit_map = {"Fair": 0, "Excellent": 1}

input_data = [[
    age,
    income_map[income],
    student_map[student],
    credit_map[credit]
]]

# Predict
if st.button("Predict"):

    result = model.predict(input_data)

    if result[0] == 1:
        st.success("✅ Customer WILL buy a laptop")
    else:
        st.error("❌ Customer will NOT buy a laptop")

# Show dataset
st.subheader("Dataset Preview")
st.dataframe(df)