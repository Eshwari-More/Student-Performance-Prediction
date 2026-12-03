
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("dataset/student_data.csv")

# Select input features and target
X = df[
    [
        "Attendance",
        "Study_Hours",
        "Previous_Academic_Score",
        "Previous_Semester_Score"
    ]
]

y = df["Final_Performance_Score"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create models
models = {
    "Linear Regression": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Train and evaluate both models
for name, model in models.items():

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

    # Save trained model
    filename = name.lower().replace(" ", "_") + "_model.pkl"
    joblib.dump(model, os.path.join("models", filename))

    print("Model saved:", filename)

print("\nModel training completed successfully!")
