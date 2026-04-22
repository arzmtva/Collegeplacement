import pandas as pd
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)


def get_float_input(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Enter a valid number")

hours = get_float_input("Enter study hours: ")

user_data = {
    "Study_Hours": hours
}

input_df = pd.DataFrame([user_data])[feature_names]
input_scaled = scaler.transform(input_df)

prediction = model.predict(input_scaled)
print(f"Predicted Score: {prediction[0]:.2f}")