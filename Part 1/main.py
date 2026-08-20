import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv(r"C:\Users\HP\Downloads\student_cgpa_dataset.csv")

print("First 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

# Select input features and target
X = df[['Student_ID', 'Study_Hours', 'Attendance', 'Assignments']]
y = df['CGPA']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Model evaluation
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print("\nR2 Score:", r2)
print("Mean Squared Error:", mse)

# Save model
with open("model_linear.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully!")