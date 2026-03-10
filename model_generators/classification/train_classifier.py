import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
import joblib

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_SCRIPT_DIR))

_MODEL_PATH = os.path.join(_SCRIPT_DIR, "classification_model.pkl")
_DATA_PATH = os.path.join(_PROJECT_ROOT, "dummy-data", "vehicles_ml_dataset.csv")
_FEATURES = ["year", "kilometers_driven", "seating_capacity", "estimated_income"]
_TARGET = "income_level"


def evaluate_classification_model():
    df = pd.read_csv(_DATA_PATH)
    X = df[_FEATURES]
    y = df[_TARGET]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = joblib.load(_MODEL_PATH)
    predictions = model.predict(X_test)
    accuracy = round(accuracy_score(y_test, predictions) * 100, 2)
    comparison_df = pd.DataFrame({
        "Actual": y_test.values,
        "Predicted": predictions,
        "Match": y_test.values == predictions,
    })
    return {
        "accuracy": accuracy,
        "comparison": comparison_df.head(10).to_html(
            classes="table table-bordered table-striped table-sm",
            justify="center",
        )
    }


if __name__ == "__main__":
    df = pd.read_csv(_DATA_PATH)
    X = df[_FEATURES]
    y = df[_TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, _MODEL_PATH)
    print("Classification model trained and saved.")