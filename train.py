import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "study_data.csv")

df = pd.read_csv(csv_path)


X = df[["Study_Hours"]]
y = df["Score"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


model = LinearRegression()
model.fit(X_train_scaled, y_train)


y_pred = model.predict(X_test_scaled)


r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"R2 Score: {r2:.4f}")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")


metrics = {
    "r2": r2,
    "mae": mae,
    "mse": mse,
    "rmse": rmse
}


feature_names = ["Study_Hours"]


with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("metrics.pkl", "wb") as f:
    pickle.dump(metrics, f)

with open("feature_names.pkl", "wb") as f:
    pickle.dump(feature_names, f)


os.makedirs("static", exist_ok=True)


plt.figure(figsize=(8,6))
plt.scatter(df["Study_Hours"], df["Score"], label="Actual Data")

hours_range = np.arange(
    df['Study_Hours'].min(),
    df['Study_Hours'].max(),
    0.1
)

hours_df = pd.DataFrame(hours_range, columns=["Study_Hours"])

scores_pred = model.predict(scaler.transform(hours_df))

plt.plot(hours_range, scores_pred, 'r--', linewidth=2, label="Prediction Line")

plt.xlabel("Study Hours")
plt.ylabel("Score")
plt.title("College Placement Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("static/model_graph.png")
plt.close()