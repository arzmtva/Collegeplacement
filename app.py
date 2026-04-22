from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

with open("metrics.pkl", "rb") as f:
    metrics = pickle.load(f)


df = pd.read_csv("final_dataset.csv")
sample_data = df.head(10).to_dict(orient="records")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            hours = float(request.form["Study_Hours"])

            input_df = pd.DataFrame([{
                "Study_Hours": hours
            }])[feature_names]

            input_scaled = scaler.transform(input_df)
            prediction = model.predict(input_scaled)[0]

        except ValueError:
            error = "Enter valid numbers only"

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        metrics=metrics,
        sample_data=sample_data
    )

if __name__ == "__main__":
    app.run(debug=True)