import argparse
import json
from pathlib import Path

import mlflow.sklearn
import numpy as np
import pandas as pd

from src.tracking import configure_tracking, read_artifact_json
from src.validation import FEATURES, POSITIVE_LABEL


def main():
    parser = argparse.ArgumentParser(description="Recharger le pipeline final et prédire.")
    parser.add_argument("--report", type=Path, default=Path("reports/final_evaluation.json"))
    parser.add_argument("--input", type=Path, help="CSV avec les six colonnes d’entrée.")
    parser.add_argument("--output", type=Path, help="Chemin du CSV des prédictions.")
    args = parser.parse_args()
    configure_tracking()
    report = json.loads(args.report.read_text())
    model = mlflow.sklearn.load_model(report["model_uri"])
    if args.input:
        data = pd.read_csv(args.input)
    else:
        data = pd.DataFrame(read_artifact_json(report["run_id"], "demo_input.json"))
    features = data[FEATURES].copy()
    features[FEATURES[1:]] = features[FEATURES[1:]].apply(pd.to_numeric, errors="raise")
    if (
        features.empty
        or features.isna().any().any()
        or not np.isfinite(features[FEATURES[1:]]).all().all()
    ):
        raise ValueError("Les six entrées doivent être renseignées et les mesures doivent être finies.")
    positive_column = list(model.classes_).index(POSITIVE_LABEL)
    probabilities = model.predict_proba(features)[:, positive_column]
    predictions = (probabilities >= report["decision_threshold"]).astype(int)
    if args.input is None:
        expected = read_artifact_json(report["run_id"], "demo_expected.json")
        np.testing.assert_allclose(probabilities, expected["probabilities"], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(predictions, expected["predictions"])
        print("Rechargement vérifié sur cinq observations de développement.")
    output = pd.DataFrame({"failure_probability": probabilities, "prediction": predictions})
    if args.output:
        output.to_csv(args.output, index=False)
    else:
        print(output.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
