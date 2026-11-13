from pathlib import Path

import matplotlib.pyplot as plt


def style_plots():
    plt.rcParams.update({"figure.figsize": (8, 4), "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.2, "font.size": 11})


def locate_training_input():
    for root in [Path("data"), Path("/kaggle/input/jane-street-real-time-market-data-forecasting"),
                 Path("/kaggle/input/competitions/jane-street-real-time-market-data-forecasting")]:
        if (root / "train.parquet").exists() or (root / "train.csv").is_file():
            return root
    return Path("data")
