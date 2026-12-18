"""Your workspace. The starter runs with a majority baseline and one placeholder input."""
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
    data = rows[FIELDS].copy()
    # TODO 1. Create drop_gb. A fall from 70 to 18 should produce +52.
    return data


def prepare():
    # TODO 2. Replace this single clue with two branches for numbers and names.
    # Include the derived column. Fit all learned rules inside the pipeline.
    return ColumnTransformer([("starter", "passthrough", ["tickets"])])


def candidates(seed):
    # TODO 3. Add logistic regression and a tree. Try more than one tree depth.
    # Optional extension: make a random forest compete on the same validation rows.
    return {"Majority": (DummyClassifier(strategy="most_frequent"), {})}


def flag(probability, threshold):
    # Keep the same boundary for the dashboard, batch scorer and API.
    return probability >= threshold


def choose(results):
    # TODO 4. This placeholder always chooses the majority rule at 50%.
    # Return a single row using your documented validation objective.
    return next(row for row in results if row["name"] == "Majority" and row["threshold"] == .5)
