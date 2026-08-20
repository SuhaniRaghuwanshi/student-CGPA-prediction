from flask import Flask, render_template, request
import pickle
import numpy as np

# Load trained model
with open(
    r"C:\Users\HP\OneDrive\Desktop\Project 2\model_linear.pkl",
    "rb"
) as file:
    model = pickle.load(file)

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/home", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        try:
            Student_ID = float(request.form["Student_ID"])
            Study_Hours = float(request.form["Study_Hours"])
            Attendance = float(request.form["Attendance"])
            Assignments = float(request.form["Assignments"])

            # Input features
            features = np.array([[
                Student_ID,
                Study_Hours,
                Attendance,
                Assignments
            ]])

            # Make prediction
            prediction = model.predict(features)[0]

            # Round prediction
            prediction = round(prediction, 2)

            return render_template(
                "index.html",
                prediction_text=f"Predicted CGPA: {prediction}"
            )

        except Exception as e:

            return render_template(
                "index.html",
                prediction_text=f"Error: {str(e)}"
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)