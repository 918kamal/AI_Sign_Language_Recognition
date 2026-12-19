
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

DATA_FILE = Path("data/landmarks.csv")
MODEL_FILE = Path("models/sign_language_model.joblib")


def main():

    if not DATA_FILE.exists():
        raise SystemExit("Collect data first.")

    df = pd.read_csv(DATA_FILE)

    if len(df) < 20:
        raise SystemExit("Not enough training samples.")

    counts = df["label"].value_counts()

    if len(counts) < 2:
        raise SystemExit("Collect at least two signs.")

    if counts.min() < 5:
        raise SystemExit("Each sign needs at least 5 samples.")

    X = df.drop(columns=["label"]).fillna(0)
    y = df["label"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    )

    print("Training started...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy * 100, "%")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    MODEL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(X.columns)
        },
        MODEL_FILE
    )

    print("Model trained and saved successfully!")


if __name__ == "__main__":
    main()

