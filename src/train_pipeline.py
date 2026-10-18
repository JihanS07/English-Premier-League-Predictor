import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import joblib

from recent_form import add_h2h_points


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Book1_with_features.xlsx"
MODEL_PATH = BASE_DIR / "model" / "model.pkl"


def load_data(path: Path | None = None) -> pd.DataFrame:
    """Load the engineered Excel file."""
    if path is None:
        path = DATA_PATH

    if not path.exists():
        raise FileNotFoundError(f"Could not find data file at: {path}")

    df = pd.read_excel(path)

    required_cols = ["Team 1", "Team 2", "Date", "FT"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Ensure datetime
    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Date"] = pd.to_datetime(df["Date"])

    return df


def add_result_column(df: pd.DataFrame) -> pd.DataFrame:
    """Parse FT (e.g. '3-1') into goals and derive result H/D/A."""
    def parse_ft(val):
        try:
            s = str(val)
            home_str, away_str = s.split("-")
            return int(home_str), int(away_str)
        except Exception:
            return np.nan, np.nan

    goals = df["FT"].apply(parse_ft)
    df["goals_team1"] = goals.apply(lambda x: x[0])
    df["goals_team2"] = goals.apply(lambda x: x[1])

    # Drop rows where parsing failed
    df = df.dropna(subset=["goals_team1", "goals_team2"])

    df["goals_team1"] = df["goals_team1"].astype(int)
    df["goals_team2"] = df["goals_team2"].astype(int)

    def outcome(row):
        if row["goals_team1"] > row["goals_team2"]:
            return "H"
        elif row["goals_team1"] < row["goals_team2"]:
            return "A"
        else:
            return "D"

    df["result"] = df.apply(outcome, axis=1)
    return df


def create_feature_target(df: pd.DataFrame):
    """Build X (features) and y (encoded result)."""
    df = df.copy()
    df = add_result_column(df)

    labeler = LabelEncoder()
    df["target"] = labeler.fit_transform(df["result"])

    # goals come from the final score, so they can not be features
    meta_cols = ["Team 1", "Team 2", "Date", "FT", "result", "target", "goals_team1", "goals_team2"]
    # Use only numeric columns as features
    feature_cols = [
        c for c in df.columns
        if c not in meta_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    X = df[feature_cols]
    y = df["target"]

    return X, y, df, feature_cols, labeler


def chronological_split(df, X, y, train_ratio: float = 0.8):
    """Chronological train/test split based on Date."""
    df = df.copy()
    df = df.sort_values("Date")

    n = len(df)
    split_index = int(n * train_ratio)

    train_idx = df.index[:split_index]
    test_idx = df.index[split_index:]

    X_train = X.loc[train_idx]
    y_train = y.loc[train_idx]
    X_test = X.loc[test_idx]
    y_test = y.loc[test_idx]

    return X_train, X_test, y_train, y_test


def train_models(X_train, y_train):
    models = {}

    logreg = LogisticRegression(max_iter=500)
    logreg.fit(X_train, y_train)
    models["logreg"] = logreg

    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    models["rf"] = rf

    gb = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )
    gb.fit(X_train, y_train)
    models["gb"] = gb

    return models


def evaluate_models(models, X_test, y_test, labeler):
    best_name = None
    best_acc = -1.0

    for name, model in models.items():
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        print(f"\n=== {name.upper()} ===")
        print("Accuracy:", acc)
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, preds))
        print("\nClassification Report:")
        print(
            classification_report(
                y_test, preds, target_names=labeler.classes_, zero_division=0
            )
        )

        if acc > best_acc:
            best_acc = acc
            best_name = name

    return best_name, best_acc


def main():
    print(f"Loading data from: {DATA_PATH}")
    df = load_data()
    df = add_h2h_points(df, lookback_years=5, decay=0.9)

    X, y, df, feature_cols, labeler = create_feature_target(df)
    print(f"Number of matches: {len(df)}")
    print(f"Number of numeric features: {len(feature_cols)}")

    X_train, X_test, y_train, y_test = chronological_split(df, X, y)
    print(f"Training size: {len(X_train)} | Test size: {len(X_test)}")

    # A team's first match has no previous game to count rest days from.
    # Fill gaps with the training median so nothing leaks from the test set.
    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    models = train_models(X_train, y_train)
    best_name, best_acc = evaluate_models(models, X_test, y_test, labeler)

    print(f"\nBest model: {best_name} with accuracy {best_acc:.4f}")

    best_model = models[best_name]
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": best_model, "label_encoder": labeler, "feature_cols": feature_cols},
        MODEL_PATH,
    )
    print(f"Saved best model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()


