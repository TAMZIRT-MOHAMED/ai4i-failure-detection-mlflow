from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.validation import FEATURES, RANDOM_STATE

VARIANTS = ("standard", "balanced")


def build_model(family, variant="standard"):
    if family == "baseline":
        return DummyClassifier(strategy="prior")
    if family not in ("logreg", "rf") or variant not in VARIANTS:
        raise ValueError(f"Configuration inconnue {family}/{variant}.")

    class_weight = {"standard": None, "balanced": "balanced"}[variant]
    if family == "logreg":
        numeric_transformer = StandardScaler()
        classifier = LogisticRegression(
            C=1.0, class_weight=class_weight, max_iter=2000, random_state=RANDOM_STATE
        )
    else:
        numeric_transformer = "passthrough"
        classifier = RandomForestClassifier(
            n_estimators=200,
            class_weight=class_weight,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    preprocessing = ColumnTransformer(
        [
            ("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Type"]),
            ("numeric", numeric_transformer, FEATURES[1:]),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessing", preprocessing), ("classifier", classifier)])
