import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

_MODEL_PATH = os.path.join(_SCRIPT_DIR, "regression_model.pkl")
_DATA_PATH = os.path.join(_PROJECT_ROOT, "dummy-data", "vehicles_ml_dataset.csv")
_FEATURES = ["year", "kilometers_driven", "seating_capacity", "estimated_income"]
_TARGET = "selling_price"


def evaluate_regression_model():
    df = pd.read_csv(_DATA_PATH)
    X = df[_FEATURES]
    y = df[_TARGET]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = joblib.load(_MODEL_PATH)
    predictions = model.predict(X_test)
    r2 = round(r2_score(y_test, predictions) * 100, 2)
    comparison_df = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions.round(2),
        "Difference": (y_test.values - predictions).round(2),
    })
    return {
        "r2": r2,
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            float_format="%.2f",
            justify="center",
        )
    }


if __name__ == "__main__":
    df = pd.read_csv(_DATA_PATH)
    X = df[_FEATURES]
    y = df[_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, _MODEL_PATH)
    print("Regression model trained and saved.")