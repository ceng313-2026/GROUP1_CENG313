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


def plot_date_blocks(blocks, title):
    """Compare the models on the same date ranges, with zero as the reference."""
    colors = {"Weighted Ridge": "#276865", "Weighted boosting": "#ad491f"}
    names = [name for name in colors if name in blocks]
    dates = [f"{a}–{b}" for a, b in zip(blocks["First date"], blocks["Last date"])]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    height = 0.68 / len(names)
    for k, name in enumerate(names):
        positions = [i + (k - (len(names) - 1) / 2) * height for i in range(len(blocks))]
        bars = ax.barh(positions, blocks[name], height=height * 0.9, color=colors[name], label=name)
        ax.bar_label(bars, fmt="%.6f", padding=5, fontsize=10)
    ax.set_yticks(range(len(dates)), dates)
    ax.invert_yaxis()
    ax.grid(False, axis="y")
    ax.axvline(0, color="#374452", linewidth=1)
    ax.margins(x=0.2)
    ax.set(title=title, xlabel="Weighted zero-mean R²", ylabel="Validation dates")
    if len(names) > 1:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    return fig
