import os
from pathlib import Path

import numpy as np


def predict_values(frame, parameters):
    names = parameters["features"].tolist()
    values = frame.select(names).to_numpy().astype("float64", copy=True)
    values = np.where(np.isfinite(values), values, parameters["medians"])
    scaled = (values - parameters["means"]) / parameters["scales"]
    return scaled @ parameters["coefficients"] + float(parameters["intercept"])


def main():
    import kaggle_evaluation.jane_street_inference_server
    import polars as pl

    input_dir = Path("/kaggle/input")
    matches = list(input_dir.rglob("group1_ridge.npz"))
    if len(matches) != 1:
        raise FileNotFoundError("Attach exactly one private model file named group1_ridge.npz.")
    with np.load(matches[0], allow_pickle=False) as archive:
        parameters = {key: archive[key] for key in archive.files}

    def predict(test, lags):
        return pl.DataFrame({"row_id": test.get_column("row_id"), "responder_6": predict_values(test, parameters)})

    server = kaggle_evaluation.jane_street_inference_server.JSInferenceServer(predict)
    if os.getenv("KAGGLE_IS_COMPETITION_RERUN"):
        server.serve()
    else:
        candidates = [input_dir / "jane-street-real-time-market-data-forecasting",
                      input_dir / "competitions" / "jane-street-real-time-market-data-forecasting"]
        root = next((p for p in candidates if (p / "test.parquet").exists()), None)
        if root is None:
            raise FileNotFoundError("Attach the Jane Street competition data to the Kaggle entry.")
        server.run_local_gateway((str(root / "test.parquet"), str(root / "lags.parquet")))


if __name__ == "__main__":
    main()
