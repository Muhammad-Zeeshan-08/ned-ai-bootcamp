"""Student decisions · the same functions run during training and inference."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

NUMBERS = ["tenure_months", "monthly_pkr", "tickets", "previous_gb", "current_gb"]
NAMES = ["contract", "autopay"]
FIELDS = NUMBERS + NAMES


def engineer(rows):
    # A positive value means use dropped. A new account may have used zero GB.
    data = rows[FIELDS].copy()
    data["drop_gb"] = data.previous_gb - data.current_gb
    return data


def prepare():
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer([
        ("numbers", numbers, NUMBERS + ["drop_gb"]),
        ("names", OneHotEncoder(handle_unknown="ignore"), NAMES),
    ])


def candidates(seed):
    # Each entry contains a classifier and the settings to try inside training folds.
    return {
        "Majority": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic": (LogisticRegression(max_iter=1000), {}),
        "Tree": (DecisionTreeClassifier(random_state=seed, min_samples_leaf=25),
                 {"model__max_depth": [3, 6]}),
        "Forest": (RandomForestClassifier(random_state=seed, n_estimators=60, min_samples_leaf=8),
                   {"model__max_depth": [5, 10]}),
    }


def flag(probability, threshold):
    # Include the boundary. The function works for arrays and individual scores.
    return probability >= threshold


def choose(results):
    # Reward a balance between finding churners and avoiding false alarms.
    # For a tie, prefer higher precision, then the smaller queue.
    return max(results, key=lambda row: (row["f1"], row["precision"], -row["flagged"]))
