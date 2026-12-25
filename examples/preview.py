"""Run a small synthetic calibration example from the repository root."""
import json
from pathlib import Path
import tempfile
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

import analysis_pipeline as analysis


def main():
    source = Path(__file__).resolve().with_name("synthetic.csv")
    data, _ = analysis.load_and_clean(source)
    data["spatial_fold"] = analysis.assign_spatial_folds(data)
    for name, (fit, evaluate) in analysis.split_definitions(data).items():
        print(f"{name} | train {len(fit)} | test {len(evaluate)}")
    train, test = analysis.split_definitions(data)["Combined spatiotemporal holdout"]
    validation = data.loc[(data.year == 2021) & (data.spatial_fold == 1)]
    blocks = np.array(sorted(validation.spatial_block.unique()))
    np.random.default_rng(42).shuffle(blocks)
    mask = validation.spatial_block.isin(blocks[:len(blocks) // 2])
    calibrate, tune = validation.index[mask], validation.index[~mask]
    features = analysis.FULL_FEATURES
    model = analysis.build_models()["Balanced logistic regression"]
    model.fit(data.loc[train, features], data.loc[train, "y"])

    def raw(idx):
        return analysis.probability(model, data.loc[idx, features])

    platt = analysis.PlattCalibrator().fit(raw(calibrate), data.loc[calibrate, "y"].to_numpy())
    threshold, _ = analysis.optimal_f1_threshold(
        data.loc[tune, "y"].to_numpy(), platt.predict(raw(tune))
    )
    scores = raw(test)
    truth = data.loc[test, "y"].to_numpy()
    tables = []
    for label, values in [("uncalibrated", scores), ("Platt calibrated", platt.predict(scores))]:
        tables.append(analysis.calibration_points(truth, values).assign(probability_type=label))

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        joblib.dump(model, path / "selected_model.joblib")
        joblib.dump(platt.model, path / "platt_logit_model.joblib")
        metadata = {"features": features, "probability_clip": [1e-6, 1 - 1e-6],
                    "selected_probability_threshold": float(threshold)}
        (path / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        data.loc[test].drop(columns=["Wildfire", "y"]).to_csv(path / "new.csv", index=False)
        subprocess.run([sys.executable, str(source.parents[1] / "score_new_data.py"),
                        "--model-dir", str(path), "--input", str(path / "new.csv"),
                        "--output", str(path / "scored.csv")], check=True)
        batch = pd.read_csv(path / "scored.csv")
        np.testing.assert_allclose(batch.wildfire_probability, platt.predict(scores))
        np.testing.assert_array_equal(batch.wildfire_predicted, platt.predict(scores) >= threshold)
    print(f"Verified {len(batch)} scores on synthetic held-out rows.", file=sys.stderr)
    print(pd.concat(tables, ignore_index=True).to_csv(index=False), end="")


if __name__ == "__main__":
    main()
